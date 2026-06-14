"""
Generic training loop for both baseline CNNs and StageMamba.

Features:
  - Checkpoint save/resume support
  - Best-model saving (by val accuracy)
  - Cosine LR scheduler (used for StageMamba)
  - Per-epoch metrics logging
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import compute_metrics


# ─────────────────────────────────────────────
# Epoch helpers
# ─────────────────────────────────────────────
def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)
        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = logits.max(1)
        correct += preds.eq(labels).sum().item()
        total   += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict]:
    """Run validation. Returns (avg_loss, metrics_dict)."""
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images, labels = images.to(device, non_blocking=True), \
                         labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        _, preds = logits.max(1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

    metrics = compute_metrics(y_true, y_pred)
    return total_loss / len(loader.dataset), metrics


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────
def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int = 30,
    save_dir: str = "./results",
    model_name: str = "model",
    use_scheduler: bool = True,
    use_amp: bool = True,
    resume: bool = True,
) -> List[Dict]:
    """
    Full training loop with checkpointing.

    Args:
        model:         PyTorch model to train.
        train_loader:  Training DataLoader.
        val_loader:    Validation DataLoader.
        optimizer:     Optimiser instance.
        criterion:     Loss function.
        device:        torch.device.
        epochs:        Total number of epochs.
        save_dir:      Directory to save checkpoints and best model.
        model_name:    Prefix for saved files.
        use_scheduler: Enable cosine LR schedule.
        use_amp:       Enable automatic mixed precision (CUDA only).
        resume:        Resume from checkpoint if available.

    Returns:
        history: List of per-epoch metric dicts.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = save_dir / f"{model_name}_checkpoint.pth"
    best_path       = save_dir / f"{model_name}_best.pth"
    history_path    = save_dir / f"{model_name}_history.csv"

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs) if use_scheduler else None
    scaler    = torch.cuda.amp.GradScaler() if (use_amp and device.type == 'cuda') else None

    start_epoch = 0
    best_acc    = 0.0
    history: List[Dict] = []

    # ── Resume ──
    if resume and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_acc    = ckpt.get('best_acc', 0.0)
        history     = ckpt.get('history', [])
        if scheduler and 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        print(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.4f}")

    print(f"\n{'─'*65}")
    print(f"  Training: {model_name} | {epochs} epochs | device={device}")
    print(f"{'─'*65}")

    for epoch in range(start_epoch, epochs):
        t0 = time.time()

        train_loss, train_acc = _train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler)

        val_loss, metrics = _validate(model, val_loader, criterion, device)

        if scheduler:
            scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        epoch_info = {
            "epoch":      epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_acc":  round(train_acc,  4),
            "val_loss":   round(val_loss,   4),
            **metrics,
            "lr":         round(current_lr, 7),
            "time_s":     round(time.time() - t0, 1),
        }
        history.append(epoch_info)

        print(
            f"  Epoch {epoch+1:3d}/{epochs} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {metrics['accuracy']:.4f} "
            f"F1 {metrics['f1']:.4f} MCC {metrics['mcc']:.4f} | "
            f"LR {current_lr:.6f} | {epoch_info['time_s']}s"
        )

        # Save best model
        if metrics['accuracy'] > best_acc:
            best_acc = metrics['accuracy']
            torch.save(model.state_dict(), best_path)
            print(f"    ✅ New best model saved ({best_acc:.4f}) → {best_path}")

        # Save checkpoint every epoch
        ckpt_data = {
            'epoch':                epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc':             best_acc,
            'history':              history,
        }
        if scheduler:
            ckpt_data['scheduler_state_dict'] = scheduler.state_dict()
        torch.save(ckpt_data, checkpoint_path)

    # Save history CSV
    import pandas as pd
    pd.DataFrame(history).to_csv(history_path, index=False)
    print(f"\n  Training complete. Best val accuracy: {best_acc:.4f}")
    print(f"  History saved → {history_path}")

    return history
