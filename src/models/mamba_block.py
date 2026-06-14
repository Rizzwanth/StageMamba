"""
Vision State-Space (VSS) Module with Mamba-style Selective Scan.

Implements a simplified but faithful Mamba-inspired visual encoder for
2D feature maps. Uses selective state-space modeling (SSM) to capture
long-range spatial dependencies with linear-time complexity.

Reference:
    StageMamba: Stage-Aware Multi-Level Feature Fusion with Mamba Blocks
    for Multi-Class Eye Disease Diagnosis — IHCI 2025
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ─────────────────────────────────────────────
# Selective Scan (core SSM operation)
# ─────────────────────────────────────────────
class SelectiveScan(nn.Module):
    """
    Simplified selective state-space scan.
    Projects input to (B, Δ, A, C) parameters then performs a 1-D
    recurrence in a vectorised (parallel) form along the sequence.
    """

    def __init__(self, d_model: int, d_state: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Input projection to B, C, Δ
        self.x_proj = nn.Linear(d_model, d_state * 2 + d_model, bias=False)
        # Δ (step-size) projection
        self.dt_proj = nn.Linear(d_model, d_model, bias=True)

        # Log-init for A
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0)  # (1, d_state)
        self.A_log = nn.Parameter(torch.log(A.repeat(d_model, 1)))           # (d_model, d_state)
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
        Returns:
            y: (B, L, d_model)
        """
        B, L, d = x.shape
        xz = self.x_proj(x)                                    # (B, L, 2*d_state + d)
        x_proj_b = xz[..., :self.d_state]                      # (B, L, d_state)
        x_proj_c = xz[..., self.d_state: 2 * self.d_state]     # (B, L, d_state)
        delta = F.softplus(self.dt_proj(x))                     # (B, L, d_model)

        A = -torch.exp(self.A_log)                              # (d_model, d_state)

        # Discrete-time: Ā = exp(Δ·A), B̄ = Δ·B
        delta_A = torch.exp(
            delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0)
        )  # (B, L, d_model, d_state)
        delta_B_u = (
            delta.unsqueeze(-1)
            * x_proj_b.unsqueeze(2)
            * x.unsqueeze(-1)
        )  # (B, L, d_model, d_state)

        # Parallel scan (cumulative product approximation)
        h = torch.zeros(B, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for i in range(L):
            h = delta_A[:, i] * h + delta_B_u[:, i]
            y_i = (h * x_proj_c[:, i].unsqueeze(1)).sum(dim=-1)  # (B, d_model)
            ys.append(y_i)

        y = torch.stack(ys, dim=1)          # (B, L, d_model)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        return y


# ─────────────────────────────────────────────
# SSM Block (single Mamba-style block)
# ─────────────────────────────────────────────
class SSMBlock(nn.Module):
    """
    One Mamba block:
      LayerNorm → Linear in → Activation → SSM → Linear out
      + residual
    """

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2):
        super().__init__()
        d_inner = d_model * expand
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, 3, padding=1,
                                groups=d_inner, bias=True)
        self.act = nn.SiLU()
        self.ssm = SelectiveScan(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)

        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)          # (B, L, d_inner) each

        # Conv1d along sequence
        x_branch = x_branch.transpose(1, 2)        # (B, d_inner, L)
        x_branch = self.conv1d(x_branch)
        x_branch = x_branch.transpose(1, 2)        # (B, L, d_inner)

        x_branch = self.act(x_branch)
        x_branch = self.ssm(x_branch)
        x_branch = x_branch * self.act(z)

        out = self.out_proj(x_branch)
        return out + residual


# ─────────────────────────────────────────────
# VSS Encoder (2-D feature map → VSS → 2-D map)
# ─────────────────────────────────────────────
class VSSEncoder(nn.Module):
    """
    Vision State-Space Encoder.

    Flattens 2-D feature maps to sequences, applies a stack of SSM blocks,
    then reshapes back to 2-D. Four scan directions (row-forward,
    row-backward, col-forward, col-backward) are averaged for robustness.

    Args:
        d_model:     Channel dimension of the input feature map.
        d_state:     SSM state dimension.
        num_blocks:  Number of stacked SSM blocks.
        expand:      Inner expansion ratio.
    """

    def __init__(self,
                 d_model: int,
                 d_state: int = 16,
                 num_blocks: int = 2,
                 expand: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList([
            SSMBlock(d_model, d_state, expand) for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(d_model)

    def _scan(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Apply all SSM blocks to a flattened sequence."""
        for blk in self.blocks:
            x_flat = blk(x_flat)
        return x_flat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        B, C, H, W = x.shape

        # ── row-wise (forward) ──
        r_fwd = rearrange(x, 'b c h w -> b (h w) c')
        # ── row-wise (backward) ──
        r_bwd = rearrange(x.flip(dims=[3]), 'b c h w -> b (h w) c')
        # ── col-wise (forward) ──
        c_fwd = rearrange(x.permute(0, 1, 3, 2), 'b c h w -> b (h w) c')
        # ── col-wise (backward) ──
        c_bwd = rearrange(x.flip(dims=[2]).permute(0, 1, 3, 2),
                          'b c h w -> b (h w) c')

        outs = []
        for seq in [r_fwd, r_bwd, c_fwd, c_bwd]:
            outs.append(self._scan(seq))

        # Average over four directions
        fused = (outs[0] + outs[1] + outs[2] + outs[3]) / 4.0
        fused = self.norm(fused)
        return rearrange(fused, 'b (h w) c -> b c h w', h=H, w=W)


# ─────────────────────────────────────────────
# MLP Classification Head
# ─────────────────────────────────────────────
class MLPClassifier(nn.Module):
    """
    Global average pool → FC → Dropout → GELU → FC → Softmax output.

    Args:
        in_features:  Input feature dimension.
        num_classes:  Number of target classes.
        dropout:      Dropout probability.
    """

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        hidden = in_features * 2
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)
