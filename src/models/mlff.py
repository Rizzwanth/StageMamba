"""
Multi-Level Feature Fusion (MLFF) Module.

Combines multi-scale EfficientNet-B4 stage features (C2–C5) using:
  1. Stage Enhancers — context refinement per stage
  2. Lateral Reduce — channel compression
  3. Fuse Mix — cross-stage aggregation
  4. Unify Channel — common channel alignment

Reference:
    StageMamba: Stage-Aware Multi-Level Feature Fusion with Mamba Blocks
    for Multi-Class Eye Disease Diagnosis — IHCI 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage_enhancer import StageEnhancer, LateralReduce, FuseMix, UnifyChannel


class MLFF(nn.Module):
    """
    Multi-Level Feature Fusion module.

    Takes four stage feature maps from EfficientNet-B4 (C2, C3, C4, C5)
    and fuses them into three pyramid outputs (P2, P3, P4), then
    unifies their channels before the VSS encoder.

    EfficientNet-B4 intermediate channel sizes (timm defaults):
        Stage 2 (C2): 24 channels
        Stage 3 (C3): 32 channels
        Stage 4 (C4): 56 channels
        Stage 5 (C5): 160 channels

    Args:
        stage_channels: List of [C2, C3, C4, C5] channel counts.
        mid_channels:   Unified reduced channel count for lateral layers.
        out_channels:   Output channels after Unify Channel.
    """

    def __init__(
        self,
        stage_channels: list = [24, 32, 56, 160],
        mid_channels: int = 64,
        out_channels: int = 256,
    ):
        super().__init__()
        c2, c3, c4, c5 = stage_channels

        # ── Stage Enhancers ──
        self.enh_c2 = StageEnhancer(c2, c2)
        self.enh_c3 = StageEnhancer(c3, c3)
        self.enh_c4 = StageEnhancer(c4, c4)
        self.enh_c5 = StageEnhancer(c5, c5)

        # ── Lateral Reduce ──
        self.lat_c2 = LateralReduce(c2, mid_channels)
        self.lat_c3 = LateralReduce(c3, mid_channels)
        self.lat_c4 = LateralReduce(c4, mid_channels)
        self.lat_c5 = LateralReduce(c5, mid_channels)

        # ── Fuse Mix (bottom-up) ──
        # P2 = FuseMix(lat_c2, lat_c3)
        self.fuse_p2 = FuseMix(mid_channels * 2, mid_channels)
        # P3 = FuseMix(lat_c3, lat_c4)  fed with lateral + P2-enhanced
        self.fuse_p3 = FuseMix(mid_channels * 2, mid_channels)
        # P4 = FuseMix(lat_c4, lat_c5)
        self.fuse_p4 = FuseMix(mid_channels * 2, mid_channels)

        # ── Second Stage Enhancers on fused pyramid levels ──
        self.enh_p2 = StageEnhancer(mid_channels, mid_channels)
        self.enh_p3 = StageEnhancer(mid_channels, mid_channels)
        self.enh_p4 = StageEnhancer(mid_channels, mid_channels)

        # ── Unify Channel: (P2 + P3 + P4) → single representation ──
        # We concatenate all three after spatial alignment, then project
        self.unify = UnifyChannel(mid_channels * 3, out_channels)

    def forward(
        self,
        c2: torch.Tensor,
        c3: torch.Tensor,
        c4: torch.Tensor,
        c5: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            c2: (B, C2, H2, W2)  — largest spatial size
            c3: (B, C3, H3, W3)
            c4: (B, C4, H4, W4)
            c5: (B, C5, H5, W5)  — smallest spatial size

        Returns:
            unified: (B, out_channels, H2, W2)
        """

        # Stage Enhancers
        c2 = self.enh_c2(c2)
        c3 = self.enh_c3(c3)
        c4 = self.enh_c4(c4)
        c5 = self.enh_c5(c5)

        # Lateral Reduce
        l2 = self.lat_c2(c2)
        l3 = self.lat_c3(c3)
        l4 = self.lat_c4(c4)
        l5 = self.lat_c5(c5)

        # Fuse Mix — P2 = merge(l2, l3)
        p2 = self.fuse_p2(l2, l3)
        # P3 = merge(l3, l4) → upsample l4 to l3 size inside FuseMix
        p3 = self.fuse_p3(l3, l4)
        # P4 = merge(l4, l5)
        p4 = self.fuse_p4(l4, l5)

        # Second round of Stage Enhancers on pyramid
        p2 = self.enh_p2(p2)
        p3 = self.enh_p3(p3)
        p4 = self.enh_p4(p4)

        # Unify Channel — align P3, P4 to P2 spatial size, then cat
        H, W = p2.shape[2], p2.shape[3]
        p3_up = F.interpolate(p3, size=(H, W), mode='bilinear', align_corners=False)
        p4_up = F.interpolate(p4, size=(H, W), mode='bilinear', align_corners=False)

        concat = torch.cat([p2, p3_up, p4_up], dim=1)   # (B, 3*mid, H, W)
        return self.unify(concat)                        # (B, out_channels, H, W)
