"""Image-specific region prototypes and local color evidence."""

import torch
from torch import nn
from torch.nn import functional as F


def expand(x, scale):
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


def neighborhood(x):
    return F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)


class RegionContrast(nn.Module):
    """Match fine features to foreground and adjacent background prototypes."""

    def __init__(self, channels):
        super().__init__()
        self.embed = nn.Conv2d(channels, channels, 1, bias=False)
        self.mix = nn.Sequential(
            nn.Conv2d(3 * channels + 4, channels, 1, bias=False),
            nn.GroupNorm(1, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        nn.init.zeros_(self.mix[-1].weight)

    @staticmethod
    def match(features, unit, logits):
        probability = logits.float().sigmoid()
        positive = probability.square()
        negative = neighborhood(positive) * (-logits.float()).sigmoid().square()
        weights = torch.cat([positive, negative], dim=1).flatten(2)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)

        pooled = F.adaptive_avg_pool2d(features, logits.shape[-2:]).flatten(2)
        centers = F.normalize(weights @ pooled.transpose(1, 2), dim=-1, eps=1e-6)
        size = features.shape[-2:]
        similarity = (centers @ unit.flatten(2)).reshape(features.size(0), 2, *size)
        margin = similarity[:, :1] - similarity[:, 1:]
        support = F.interpolate(probability, size=size, mode="bilinear", align_corners=False)
        return margin, support

    def forward(self, fine, medium, coarse):
        projected = self.embed(fine)
        # Small foreground masses and cosine similarities require FP32 under AMP.
        with torch.autocast(device_type=fine.device.type, enabled=False):
            z = projected.float()
            z = z - z.mean((2, 3), keepdim=True)
            unit = F.normalize(z, dim=1, eps=1e-6)
            mid, pm = self.match(z, unit, medium)
            low, pc = self.match(z, unit, coarse)
            detail = z - neighborhood(z)
            cues = torch.cat([detail, mid * z, low * z, mid, low, pm, pc], dim=1)
        return fine + self.mix(cues.to(fine.dtype))


def color_evidence(x, logits):
    """Compute a local log-likelihood ratio with shared spherical RGB variance."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        rgb = x.float()
        valid = (x != 0).any(dim=1, keepdim=True).float()
        z = logits.float()[:, None]
        weights = torch.cat((z.sigmoid(), (-z).sigmoid()), dim=1) * valid

        # Each class accumulates mass, RGB sums and squared norm over 3x3 cells.
        moments = torch.cat((torch.ones_like(valid), rgb, rgb.square().sum(1, keepdim=True)), 1)
        weighted = (weights[:, :, None] * moments[:, None]).flatten(1, 2)
        cells = F.avg_pool2d(weighted, 4, stride=4, divisor_override=1)
        sums = F.avg_pool2d(cells, 3, stride=1, padding=1, divisor_override=1)
        stats = sums.unflatten(1, (2, 5))
        mass = stats[:, :, :1]
        means = stats[:, :, 1:4] / mass.clamp_min(1e-6)
        explained = (stats[:, :, 1:4] * means).sum(2, keepdim=True)
        residual = (stats[:, :, 4:] - explained).clamp_min(0)
        variance = residual.sum(1) / (3 * mass.sum(1).clamp_min(1.0))

        # Degenerate neighborhoods contribute no color evidence.
        direction = (means[:, 0] - means[:, 1]) / variance.clamp_min(1e-6)
        usable = (mass.min(1).values > 1e-6) & (variance > 1e-6)
        direction = expand(torch.where(usable, direction, 0.0), 4)
        midpoint = expand(means.mean(1), 4)
        return (((rgb - midpoint) * direction).sum(1, keepdim=True) * valid)[:, 0]
