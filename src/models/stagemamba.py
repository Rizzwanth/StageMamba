"""
StageMamba: Stage-Aware Multi-Level Feature Fusion with Mamba Blocks
for Multi-Class Eye Disease Diagnosis.

Full model definition integrating:
  1. EfficientNet-B4 backbone (timm, pretrained)
  2. MLFF — Multi-Level Feature Fusion
  3. VSS Encoder — Vision State-Space Mamba blocks
  4. MLP Classifier head

Achieves 90.03% accuracy / F1=0.9015 / MCC=0.8897 on augmented dataset.

Reference:
    IHCI 2025 (Paper ID: 308), LNCS Springer
"""

from __future__ import annotations
from typing import List, Optional

import torch
import torch.nn as nn
import timm

from .mlff import MLFF
from .mamba_block import VSSEncoder, MLPClassifier


# ─────────────────────────────────────────────────────────────────────────────
# EfficientNet-B4 Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────
class EfficientNetB4Backbone(nn.Module):
    """
    Extracts multi-stage features from EfficientNet-B4.

    Returns intermediate feature maps at stages 2–5 (following the paper's
    notation C2, C3, C4, C5), which correspond to timm's feature_info blocks.

    Default channel sizes for EfficientNet-B4 (timm):
        C2  — 24 ch,  stride 4
        C3  — 32 ch,  stride 8
        C4  — 56 ch,  stride 16
        C5  — 160 ch, stride 32
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),   # stages 2–5
        )
        self.backbone = backbone
        # Expose channel info for downstream modules
        self.stage_channels: List[int] = backbone.feature_info.channels()

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)
        c2, c3, c4, c5 = feats
        return c2, c3, c4, c5


# ─────────────────────────────────────────────────────────────────────────────
# StageMamba
# ─────────────────────────────────────────────────────────────────────────────
class StageMamba(nn.Module):
    """
    Full StageMamba architecture.

    Pipeline:
        Input (3, H, W)
          → EfficientNet-B4 Backbone  → (C2, C3, C4, C5)
          → MLFF                       → Fused (out_channels, H', W')
          → VSS Encoder                → Contextualised (out_channels, H', W')
          → MLP Classifier             → (num_classes,)

    Args:
        num_classes:    Number of output disease categories.  Default: 10.
        mid_channels:   Intermediate channel count inside MLFF. Default: 64.
        out_channels:   Unified channel dim fed to the VSS encoder. Default: 256.
        d_state:        SSM state dimension for Mamba blocks. Default: 16.
        num_mamba:      Number of stacked SSM blocks in VSSEncoder. Default: 2.
        mamba_expand:   Inner expansion factor for SSM blocks. Default: 2.
        dropout:        Dropout rate in MLP head. Default: 0.3.
        pretrained:     Load ImageNet pretrained EfficientNet-B4. Default: True.
    """

    def __init__(
        self,
        num_classes: int = 10,
        mid_channels: int = 64,
        out_channels: int = 256,
        d_state: int = 16,
        num_mamba: int = 2,
        mamba_expand: int = 2,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()

        # ── Backbone ──
        self.backbone = EfficientNetB4Backbone(pretrained=pretrained)
        stage_channels = self.backbone.stage_channels  # [C2, C3, C4, C5]

        # ── MLFF ──
        self.mlff = MLFF(
            stage_channels=stage_channels,
            mid_channels=mid_channels,
            out_channels=out_channels,
        )

        # ── VSS Encoder ──
        self.vss = VSSEncoder(
            d_model=out_channels,
            d_state=d_state,
            num_blocks=num_mamba,
            expand=mamba_expand,
        )

        # ── Classifier ──
        self.classifier = MLPClassifier(
            in_features=out_channels,
            num_classes=num_classes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) — Normalised RGB fundus image.
        Returns:
            logits: (B, num_classes)
        """
        c2, c3, c4, c5 = self.backbone(x)
        fused = self.mlff(c2, c3, c4, c5)   # (B, out_channels, H', W')
        encoded = self.vss(fused)            # (B, out_channels, H', W')
        logits = self.classifier(encoded)    # (B, num_classes)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Factory helpers
# ─────────────────────────────────────────────────────────────────────────────
def build_stagemamba(num_classes: int = 10, pretrained: bool = True) -> StageMamba:
    """Return default StageMamba (paper configuration)."""
    return StageMamba(
        num_classes=num_classes,
        mid_channels=64,
        out_channels=256,
        d_state=16,
        num_mamba=2,
        mamba_expand=2,
        dropout=0.3,
        pretrained=pretrained,
    )


def build_baseline(model_name: str, num_classes: int = 10, pretrained: bool = True):
    """Return a timm baseline CNN model."""
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    model = build_stagemamba(num_classes=10, pretrained=False)
    x = torch.randn(2, 3, 380, 380)
    out = model(x)
    print(f"Input  : {x.shape}")
    print(f"Output : {out.shape}")
    print(f"Params : {model.count_parameters():,}")
