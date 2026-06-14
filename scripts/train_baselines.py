"""
Train all baseline CNN models and save results.

Reproduces the baseline comparison table from the StageMamba paper:
  - Accuracy, Precision, Recall, F1, MCC on both original + augmented datasets
  - Results saved to CSV for analysis

Usage:
    python scripts/train_baselines.py \
        --data_dir /path/to/augmented_dataset \
        --save_dir ./results/baselines \
        --epochs 10 \
        --batch_size 32 \
        --lr 1e-4

    # Or with config file:
    python scripts/train_baselines.py --config configs/baseline_config.yaml
"""

import os
import sys
import argparse

# ── Allow running from repo root ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import yaml
from tqdm import tqdm

from src.data.dataset import build_dataloaders
from src.models.stagemamba import build_baseline
from src.utils.metrics import compute_metrics
from src.utils.visualization import plot_model_comparison


# ─────────────────────────────────────────────
# Baseline model list (paper Table 2 & 3)
# ─────────────────────────────────────────────
BASELINE_MODELS = [
    "resnet34",
    "resnet50",
    "vgg19",
    "inception_v3",
    "densenet121",
    "mobilenetv2_100",
    "convnext_tiny",
    "efficientnet_b4",
]


# ─────────────────────────────────────────────
# Single model train + eval
# ─────────────────────────────────────────────
def train_and_evaluate(
    model_name: str,
    train_loader,
    val_loader,
    num_classes: int,
    epochs: int,
    lr: float,
    device: torch.device,
    save_dir: str,
) -> dict:
    """Train one model and return its best val metrics."""
    print(f"\n{'═'*60}")
    print(f"  Model: {model_name}")
    print(f"{'═'*60}")

    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, f"{model_name}_checkpoint.pth")
    best_path       = os.path.join(save_dir, f"{model_name}_best.pth")

    model = build_baseline(model_name, num_classes=num_classes, pretrained=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    start_epoch = 0
    best_acc    = 0.0
    best_metrics = {}

    # Resume if checkpoint exists
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch  = ckpt['epoch'] + 1
        best_acc     = ckpt.get('best_acc', 0.0)
        best_metrics = ckpt.get('best_metrics', {})
        print(f"  Resumed from epoch {start_epoch}, best_acc={best_acc:.4f}")

    for epoch in range(start_epoch, epochs):
        # ── Train ──
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for images, labels in tqdm(train_loader,
                                   desc=f"  Epoch {epoch+1}/{epochs} [train]",
                                   leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out  = model(images)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds    = out.max(1)
            correct    += preds.eq(labels).sum().item()
            total      += labels.size(0)
        train_acc = correct / total

        # ── Validate ──
        model.eval()
        y_true, y_pred = [], []
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in tqdm(val_loader,
                                       desc=f"  Epoch {epoch+1}/{epochs} [val]  ",
                                       leave=False):
                images, labels = images.to(device), labels.to(device)
                out  = model(images)
                loss = criterion(out, labels)
                val_loss += loss.item() * images.size(0)
                _, preds = out.max(1)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())

        metrics  = compute_metrics(y_true, y_pred)
        val_acc  = metrics['accuracy']
        val_loss /= len(val_loader.dataset)

        print(
            f"  Epoch {epoch+1:2d}/{epochs} | "
            f"Train Acc {train_acc:.4f} Loss {train_loss/len(train_loader.dataset):.4f} | "
            f"Val Acc {val_acc:.4f} F1 {metrics['f1']:.4f} MCC {metrics['mcc']:.4f}"
        )

        # Save best model
        if val_acc > best_acc:
            best_acc     = val_acc
            best_metrics = metrics
            torch.save(model.state_dict(), best_path)
            print(f"    ✅ Best saved ({best_acc:.4f})")

        # Save checkpoint
        torch.save({
            'epoch':                epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc':             best_acc,
            'best_metrics':         best_metrics,
        }, checkpoint_path)

    return {"Model": model_name, **best_metrics}


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train baseline CNN models")
    parser.add_argument("--config",     type=str, default=None)
    parser.add_argument("--data_dir",   type=str, default=None)
    parser.add_argument("--save_dir",   type=str, default="./results/baselines")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--img_size",   type=int, default=224)
    parser.add_argument("--models",     nargs="+", default=None,
                        help="Subset of models to train (default: all baselines)")
    args = parser.parse_args()

    # Load YAML config if provided
    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        data_dir   = cfg['data']['data_dir']
        save_dir   = cfg['save']['save_dir']
        epochs     = cfg['training']['epochs']
        batch_size = cfg['data']['batch_size']
        lr         = cfg['training']['lr']
        img_size   = cfg['data']['img_size']
        model_list = cfg.get('models', BASELINE_MODELS)
    else:
        data_dir   = args.data_dir
        save_dir   = args.save_dir
        epochs     = args.epochs
        batch_size = args.batch_size
        lr         = args.lr
        img_size   = args.img_size
        model_list = args.models or BASELINE_MODELS

    if data_dir is None:
        raise ValueError("--data_dir is required (or set in config YAML)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, class_names = build_dataloaders(
        data_dir=data_dir,
        img_size=img_size,
        batch_size=batch_size,
    )
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    results = []
    for model_name in model_list:
        res = train_and_evaluate(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            epochs=epochs,
            lr=lr,
            device=device,
            save_dir=save_dir,
        )
        results.append(res)
        # Save running CSV after each model
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(save_dir, "baseline_results.csv"), index=False)

    # Final summary
    df = pd.DataFrame(results)
    print("\n" + "═"*70)
    print("  FINAL BASELINE RESULTS")
    print("═"*70)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(save_dir, "baseline_results.csv"), index=False)
    print(f"\nSaved → {os.path.join(save_dir, 'baseline_results.csv')}")

    # Plot comparison
    try:
        plot_model_comparison(
            df, metric="accuracy",
            save_path=os.path.join(save_dir, "accuracy_comparison.png"),
        )
    except Exception as e:
        print(f"[Warning] Could not generate plot: {e}")


if __name__ == "__main__":
    main()
