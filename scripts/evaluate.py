"""
Evaluate a trained model on a test / validation set.

Usage:
    # Evaluate StageMamba best checkpoint
    python scripts/evaluate.py \
        --model_path ./results/stagemamba/stagemamba_best.pth \
        --data_dir   /path/to/test_data \
        --model_type stagemamba \
        --img_size   380

    # Evaluate a baseline
    python scripts/evaluate.py \
        --model_path ./results/baselines/efficientnet_b4_best.pth \
        --data_dir   /path/to/test_data \
        --model_type efficientnet_b4 \
        --img_size   224
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from src.data.dataset import get_val_transforms
from src.models.stagemamba import build_stagemamba, build_baseline
from src.utils.metrics import (
    compute_metrics,
    compute_confusion_matrix,
    print_classification_report,
)
from src.utils.visualization import plot_confusion_matrix


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained StageMamba or baseline model")
    parser.add_argument("--model_path",  type=str, required=True, help="Path to .pth weights")
    parser.add_argument("--data_dir",    type=str, required=True, help="Test data directory")
    parser.add_argument("--model_type",  type=str, default="stagemamba",
                        help="'stagemamba' or a timm model name like 'efficientnet_b4'")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--img_size",    type=int, default=224)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir",    type=str, default=None,
                        help="Where to save confusion matrix (optional)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"Model type : {args.model_type}")
    print(f"Weights    : {args.model_path}")
    print(f"Data       : {args.data_dir}")

    # ── Dataset ──
    transform  = get_val_transforms(args.img_size)
    dataset    = datasets.ImageFolder(args.data_dir, transform=transform)
    class_names = dataset.classes
    loader     = DataLoader(dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)
    print(f"Classes    : {len(class_names)} → {class_names}")
    print(f"Samples    : {len(dataset):,}")

    # ── Model ──
    if args.model_type.lower() == "stagemamba":
        model = build_stagemamba(num_classes=args.num_classes, pretrained=False)
    else:
        model = build_baseline(args.model_type, num_classes=args.num_classes, pretrained=False)

    state_dict = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    # ── Inference ──
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            out    = model(images)
            _, preds = out.max(1)
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    # ── Metrics ──
    metrics = compute_metrics(y_true, y_pred)
    print("\n" + "═"*55)
    print(f"  EVALUATION RESULTS — {args.model_type}")
    print("═"*55)
    for k, v in metrics.items():
        print(f"  {k.upper():12s}: {v:.4f}")
    print()
    print_classification_report(y_true, y_pred, class_names)

    # ── Confusion matrix ──
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        cm = compute_confusion_matrix(y_true, y_pred)
        plot_confusion_matrix(
            cm, class_names,
            save_path=os.path.join(args.save_dir, f"cm_{args.model_type}.png"),
            title=f"Confusion Matrix — {args.model_type}",
        )


if __name__ == "__main__":
    main()
