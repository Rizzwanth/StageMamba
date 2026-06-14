"""
Stage Enhancer, Lateral Reduce, Fuse Mix, and Unify Channel modules.

These form the core building blocks of the Multi-Level Feature Fusion (MLFF)
pipeline in StageMamba.

Reference:
    StageMamba: Stage-Aware Multi-Level Feature Fusion with Mamba Blocks
    for Multi-Class Eye Disease Diagnosis — IHCI 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Channel Attention
# ─────────────────────────────────────────────
class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel attention."""

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid = max(in_channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.fc(self.avg_pool(x))
        mx  = self.fc(self.max_pool(x))
        scale = self.sigmoid(avg + mx).unsqueeze(-1).unsqueeze(-1)
        return x * scale


# ─────────────────────────────────────────────
# Spatial Attention
# ─────────────────────────────────────────────
class SpatialAttention(nn.Module):
    """CBAM-style spatial attention."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        spatial = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * spatial


# ─────────────────────────────────────────────
# Stage Enhancer (block b in the paper)
# ─────────────────────────────────────────────
class StageEnhancer(nn.Module):
    """
    Refines a single EfficientNet-B4 stage feature map using:
      - Depthwise convolution
      - Dilated convolution for wider context
      - Channel attention
      - Spatial attention
      - Residual skip connection

    Args:
        in_channels:  Number of input channels from the backbone stage.
        out_channels: Number of output channels (kept equal for skip connection).
        dilation:     Dilation rate for the dilated conv (default=2).
    """

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 2):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1,
                      groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        self.dilated = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3,
                      padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        # Projection for skip connection when channel dims change
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )
        self.channel_attn = ChannelAttention(out_channels)
        self.spatial_attn = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.depthwise(x)
        out = self.dilated(out)
        out = self.channel_attn(out)
        out = self.spatial_attn(out)
        return out + identity


# ─────────────────────────────────────────────
# Lateral Reduce (block c in the paper)
# ─────────────────────────────────────────────
class LateralReduce(nn.Module):
    """
    1×1 Conv + BN + SiLU to compress channels while preserving spatial info.

    Args:
        in_channels:  Input channels.
        out_channels: Reduced output channels.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reduce(x)


# ─────────────────────────────────────────────
# Fuse Mix (block d in the paper)
# ─────────────────────────────────────────────
class FuseMix(nn.Module):
    """
    Cross-stage aggregation: concatenate two feature maps (after spatial
    alignment) and fuse them with a depthwise-separable convolution.

    Args:
        in_channels:  Total channels after concatenation (2 × branch_channels).
        out_channels: Output channels.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, in_channels, 3, padding=1,
                      groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            # Pointwise
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Align spatial size of b to a
        if a.shape[2:] != b.shape[2:]:
            b = F.interpolate(b, size=a.shape[2:],
                              mode='bilinear', align_corners=False)
        return self.fuse(torch.cat([a, b], dim=1))


# ─────────────────────────────────────────────
# Unify Channel (block e in the paper)
# ─────────────────────────────────────────────
class UnifyChannel(nn.Module):
    """
    1×1 Conv to align all pyramid levels to a common channel dimension
    before feeding into the Mamba encoder.

    Args:
        in_channels:  Input channels (may differ per pyramid level).
        out_channels: Unified channel dimension.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)
