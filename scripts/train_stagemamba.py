"""
Train the full StageMamba model.

Reproduces paper results:
  Accuracy 90.03% | F1 0.9015 | MCC 0.8897 (augmented dataset)

Usage:
    python scripts/train_stagemamba.py \
        --data_dir /path/to/augmented_dataset \
        --save_dir ./results/stagemamba \
        --epochs 30 \
        --batch_size 16 \
        --lr 1e-4

    # Or with config:
    python scripts/train_stagemamba.py --config configs/stagemamba_config.yaml
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from src.data.dataset import build_dataloaders
from src.models.stagemamba import build_stagemamba
from src.utils.trainer import train
from src.utils.metrics import (
    compute_metrics,
    compute_confusion_matrix,
    print_classification_report,
)
from src.utils.visualization import (
    plot_training_curves,
    plot_confusion_matrix,
    plot_model_comparison,
)


def main():
    parser = argparse.ArgumentParser(description="Train StageMamba")
    parser.add_argument("--config",       type=str,   default=None)
    parser.add_argument("--data_dir",     type=str,   default=None)
    parser.add_argument("--save_dir",     type=str,   default="./results/stagemamba")
    parser.add_argument("--epochs",       type=int,   default=30)
    parser.add_argument("--batch_size",   type=int,   default=16)
    parser.add_argument("--lr",           type=float, default=1e-4)
    parser.add_argument("--img_size",     type=int,   default=380)
    parser.add_argument("--num_classes",  type=int,   default=10)
    parser.add_argument("--mid_channels", type=int,   default=64)
    parser.add_argument("--out_channels", type=int,   default=256)
    parser.add_argument("--d_state",      type=int,   default=16)
    parser.add_argument("--num_mamba",    type=int,   default=2)
    parser.add_argument("--dropout",      type=float, default=0.3)
    parser.add_argument("--no_pretrain",  action="store_true")
    parser.add_argument("--no_resume",    action="store_true")
    args = parser.parse_args()

    # Load YAML config if provided
    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        data_dir     = cfg['data']['data_dir']
        save_dir     = cfg['save']['save_dir']
        epochs       = cfg['training']['epochs']
        batch_size   = cfg['data']['batch_size']
        lr           = cfg['training']['lr']
        img_size     = cfg['data']['img_size']
        num_classes  = cfg['model']['num_classes']
        mid_channels = cfg['model']['mid_channels']
        out_channels = cfg['model']['out_channels']
        d_state      = cfg['model']['d_state']
        num_mamba    = cfg['model']['num_mamba']
        dropout      = cfg['model']['dropout']
        pretrained   = cfg['model']['pretrained']
        use_weighted = cfg['data'].get('use_weighted_sampler', True)
        use_scheduler= cfg['training'].get('use_scheduler', True)
        use_amp      = cfg['training'].get('use_amp', True)
        resume       = cfg['training'].get('resume', True)
    else:
        data_dir     = args.data_dir
        save_dir     = args.save_dir
        epochs       = args.epochs
        batch_size   = args.batch_size
        lr           = args.lr
        img_size     = args.img_size
        num_classes  = args.num_classes
        mid_channels = args.mid_channels
        out_channels = args.out_channels
        d_state      = args.d_state
        num_mamba    = args.num_mamba
        dropout      = args.dropout
        pretrained   = not args.no_pretrain
        use_weighted = True
        use_scheduler= True
        use_amp      = True
        resume       = not args.no_resume

    if data_dir is None:
        raise ValueError("--data_dir is required (or set in config YAML)")

    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device  : {device}")
    print(f"Data    : {data_dir}")
    print(f"Save    : {save_dir}")
    print(f"Epochs  : {epochs} | Batch: {batch_size} | LR: {lr} | ImgSize: {img_size}")

    # ── Data ──
    train_loader, val_loader, class_names = build_dataloaders(
        data_dir=data_dir,
        img_size=img_size,
        batch_size=batch_size,
        use_weighted_sampler=use_weighted,
    )
    print(f"Classes : {len(class_names)} → {class_names}")

    # ── Model ──
    model = build_stagemamba(num_classes=num_classes, pretrained=pretrained)
    model = model.to(device)
    print(f"Params  : {model.count_parameters():,}")

    # ── Optimizer + Loss ──
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── Train ──
    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=epochs,
        save_dir=save_dir,
        model_name="stagemamba",
        use_scheduler=use_scheduler,
        use_amp=use_amp,
        resume=resume,
    )

    # ── Final evaluation on best model ──
    print("\nLoading best model for final evaluation …")
    best_path = os.path.join(save_dir, "stagemamba_best.pth")
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            out    = model(images)
            _, preds = out.max(1)
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    final_metrics = compute_metrics(y_true, y_pred)
    print("\n" + "═"*55)
    print("  FINAL EVALUATION — StageMamba (Best Checkpoint)")
    print("═"*55)
    for k, v in final_metrics.items():
        print(f"  {k.upper():12s}: {v:.4f}")

    print_classification_report(y_true, y_pred, class_names)

    # ── Plots ──
    try:
        import pandas as pd
        plot_training_curves(
            history,
            save_path=os.path.join(save_dir, "training_curves.png"),
            title="StageMamba Training Curves",
        )

        cm = compute_confusion_matrix(y_true, y_pred, normalize="true")
        plot_confusion_matrix(
            cm, class_names,
            save_path=os.path.join(save_dir, "confusion_matrix.png"),
            title="StageMamba — Normalised Confusion Matrix",
        )

        # Compare with baseline results if CSV exists
        baseline_csv = "./results/baselines/baseline_results.csv"
        if os.path.exists(baseline_csv):
            df_base = pd.read_csv(baseline_csv)
            df_stage = pd.DataFrame([{"Model": "StageMamba", **final_metrics}])
            df_all  = pd.concat([df_base, df_stage], ignore_index=True)
            plot_model_comparison(
                df_all, metric="accuracy",
                save_path=os.path.join(save_dir, "full_comparison.png"),
                highlight_model="StageMamba",
            )
    except Exception as e:
        print(f"[Warning] Plotting failed: {e}")


if __name__ == "__main__":
    main()
