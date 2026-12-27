"""LiftNet for binary image segmentation."""

from os import PathLike
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from .pvt import PVTv2B4
from .regions import RegionContrast, color_evidence, expand, neighborhood


Pretrained = str | PathLike[str] | Literal[False]


def _block(in_channels, out_channels, kernel=3):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


def _separate(x):
    """Split each 2x2 cell into its mean and zero-sum detail."""
    low = F.avg_pool2d(x, 2)
    detail = x - F.interpolate(low, scale_factor=2, mode="nearest")
    return low, detail


def _exchange(x, permeability):
    """Exchange features symmetrically across a 3x3 neighborhood."""
    # Both averages include zero padding so exterior pairs carry zero flux.
    weighted = F.avg_pool2d(permeability * x, 3, stride=1, padding=1)
    mass = F.avg_pool2d(permeability, 3, stride=1, padding=1)
    return x + permeability * (weighted - x * mass)


class Synthesis(nn.Module):
    """Reconstruct one finer scale with a learned boundary permeability."""

    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        self.joint = _block(2 * channels, channels, 1)
        self.boundary = nn.Sequential(_block(channels + half, half), _block(half, half))
        self.edge = nn.Conv2d(half, 1, 1)
        self.compose = nn.Sequential(_block(2 * channels, channels), _block(channels, channels))
        self.score = nn.Conv2d(channels, 1, 1)

    def forward(self, region, contour, low, detail):
        local = self.joint(torch.cat((region, low), 1))
        base = expand(local, 2)
        discrepancy = detail - (base - neighborhood(base))
        contour = self.boundary(torch.cat((expand(contour, 2), discrepancy.abs()), 1))
        edge = self.edge(contour)
        propagated = _exchange(base, (-edge).sigmoid())
        region = propagated + self.compose(torch.cat((propagated, detail), 1))
        return region, torch.cat((edge, contour[:, 1:]), 1), edge


class LiftNet(nn.Module):
    """Segment ImageNet-normalized RGB images with zero-valued padding.

    Both spatial dimensions must be multiples of 32. The reference input
    size is 352 by 352. All output logits have shape (batch, height, width).
    """

    def __init__(self, pretrained: Pretrained = False):
        super().__init__()
        if pretrained is not False and not isinstance(pretrained, (str, PathLike)):
            raise TypeError("pretrained must be False or a local PVTv2-B4 checkpoint path")
        self.pvt = PVTv2B4()
        if pretrained is not False:
            state = torch.load(pretrained, map_location="cpu", weights_only=True)
            state.pop("head.weight", None)
            state.pop("head.bias", None)
            self.pvt.load_state_dict(state, strict=True)

        channels = 64
        self.project = nn.ModuleList(_block(d, channels, 1) for d in self.pvt.channels)
        self.update = nn.ModuleList(_block(2 * channels, channels) for _ in range(3))
        self.start = _block(channels, channels // 2)
        self.synthesis = nn.ModuleList(Synthesis(channels) for _ in range(3))
        self.context = RegionContrast(channels)

    def supervision(self, x):
        """Return ([main, medium, coarse], [edge]) logits at input resolution."""
        levels = [project(f) for project, f in zip(self.project, self.pvt(x))]
        state, cache = levels[0], []
        for deep, update in zip(levels[1:], self.update):
            low, detail = _separate(state)
            cache.append((low, detail))
            state = deep + update(torch.cat((deep, low), 1))

        contour = self.start(state)
        scores = []
        for index, (stage, (low, detail)) in enumerate(zip(self.synthesis, reversed(cache))):
            state, contour, edge = stage(state, contour, low, detail)
            if index == 2:
                state = self.context(state, scores[1], scores[0])
            scores.append(stage.score(state))

        fine, medium, coarse = [
            expand(score, scale)[:, 0] for score, scale in zip(reversed(scores), (4, 8, 16))
        ]
        fine = fine.float()
        main = fine + color_evidence(x, fine)
        # Interpolate the edge probability before converting it back to logits.
        edge_logit = torch.logit(expand(edge.sigmoid(), 4)[:, 0].float(), eps=1e-6)
        return [main, medium, coarse], [edge_logit]

    def forward(self, x):
        """Return the main segmentation logits."""
        return self.supervision(x)[0][0]


def build(*, pretrained: Pretrained = False) -> LiftNet:
    """Build LiftNet, optionally initializing the encoder from a local PVTv2-B4 file."""
    return LiftNet(pretrained)
