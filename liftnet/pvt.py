"""PVTv2-B4 feature encoder.

Adapted from PVT v2 by Wenhai Wang et al., https://github.com/whai362/PVT/tree/v2
Apache-2.0, see PVT-LICENSE. This version exposes four feature maps and
specializes the transformer and initialization schedule to the B4 backbone.
"""

import math

import torch
from timm.layers import DropPath, trunc_normal_
from torch import nn


def _initialize(layer):
    if isinstance(layer, nn.Linear):
        trunc_normal_(layer.weight, std=0.02)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.LayerNorm):
        nn.init.zeros_(layer.bias)
        nn.init.ones_(layer.weight)
    elif isinstance(layer, nn.Conv2d):
        fan_out = math.prod(layer.kernel_size) * layer.out_channels // layer.groups
        nn.init.normal_(layer.weight, std=math.sqrt(2.0 / fan_out))
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class PatchEmbedding(nn.Module):
    """Overlapping patches with token-wise layer normalization."""

    def __init__(self, in_channels, channels, kernel, stride):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, channels, kernel, stride, kernel // 2)
        self.norm = nn.LayerNorm(channels)
        self.apply(_initialize)

    def forward(self, x):
        x = self.proj(x)
        height, width = x.shape[-2:]
        return self.norm(x.flatten(2).transpose(1, 2)), height, width


class DepthwiseConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)

    def forward(self, x, height, width):
        grid = x.transpose(1, 2).view(x.shape[0], x.shape[2], height, width)
        return self.dwconv(grid).flatten(2).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, channels, expansion):
        super().__init__()
        hidden = channels * expansion
        self.fc1 = nn.Linear(channels, hidden)
        self.dwconv = DepthwiseConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, channels)
        self.apply(_initialize)

    def forward(self, x, height, width):
        x = self.dwconv(self.fc1(x), height, width)
        return self.fc2(self.act(x))


class SpatialAttention(nn.Module):
    """Full-resolution queries attend to spatially reduced keys and values."""

    def __init__(self, channels, heads, reduction):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(channels, channels * 2)
        self.proj = nn.Linear(channels, channels)
        self.reduction = reduction
        if reduction > 1:
            self.sr = nn.Conv2d(channels, channels, reduction, stride=reduction)
            self.norm = nn.LayerNorm(channels)
        self.apply(_initialize)

    def forward(self, x, height, width):
        batch, tokens, channels = x.shape
        q = self.q(x).reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        if self.reduction > 1:
            grid = x.transpose(1, 2).reshape(batch, channels, height, width)
            x = self.norm(self.sr(grid).flatten(2).transpose(1, 2))
        kv = self.kv(x).reshape(batch, -1, 2, self.heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        x = (attention @ v).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, channels, heads, expansion, reduction, drop_path):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attn = SpatialAttention(channels, heads, reduction)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = FeedForward(channels, expansion)
        self.apply(_initialize)

    def forward(self, x, height, width):
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        return x + self.drop_path(self.mlp(self.norm2(x), height, width))


class PVTv2B4(nn.Module):
    """Return a feature pyramid at strides 4, 8, 16 and 32."""

    channels = (64, 128, 320, 512)

    def __init__(self):
        super().__init__()
        self.patch_embed1 = PatchEmbedding(3, 64, 7, 4)
        self.patch_embed2 = PatchEmbedding(64, 128, 3, 2)
        self.patch_embed3 = PatchEmbedding(128, 320, 3, 2)
        self.patch_embed4 = PatchEmbedding(320, 512, 3, 2)

        depths = (3, 8, 27, 3)
        rates = iter(torch.linspace(0, 0.1, sum(depths)).tolist())
        stages = zip(self.channels, depths, (1, 2, 5, 8), (8, 8, 4, 4), (8, 4, 2, 1))
        for index, (channels, depth, heads, expansion, reduction) in enumerate(stages, 1):
            blocks = nn.ModuleList(
                TransformerBlock(channels, heads, expansion, reduction, next(rates))
                for _ in range(depth)
            )
            self.add_module(f"block{index}", blocks)
            self.add_module(f"norm{index}", nn.LayerNorm(channels, eps=1e-6))

        # PVT initializes the full pyramid again after initializing each block.
        self.apply(_initialize)

    def forward(self, x):
        features = []
        for index in range(1, 5):
            x, height, width = getattr(self, f"patch_embed{index}")(x)
            for block in getattr(self, f"block{index}"):
                x = block(x, height, width)
            x = getattr(self, f"norm{index}")(x)
            x = x.reshape(x.shape[0], height, width, -1).permute(0, 3, 1, 2)
            x = x.contiguous()
            features.append(x)
        return features
