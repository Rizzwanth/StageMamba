"""
Dataset augmentation script.

Expands the original Eye Disease dataset from 5,335 to ~16,492 images.

Usage:
    python scripts/augment_dataset.py \
        --input_dir  /path/to/original_dataset \
        --output_dir /path/to/augmented_dataset \
        --target_per_class 1700   # uniform across all classes
        
    # Or use paper-exact per-class targets (default):
    python scripts/augment_dataset.py \
        --input_dir  /path/to/original_dataset \
        --output_dir /path/to/augmented_dataset
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.augmentation import augment_dataset


def main():
    parser = argparse.ArgumentParser(description="Augment Eye Disease Dataset")
    parser.add_argument("--input_dir",        type=str, required=True,
                        help="Root of original dataset (ImageFolder structure)")
    parser.add_argument("--output_dir",       type=str, required=True,
                        help="Root of augmented output dataset")
    parser.add_argument("--target_per_class", type=int, default=None,
                        help="Uniform count per class. If omitted, uses paper defaults.")
    parser.add_argument("--no_copy_originals", action="store_true",
                        help="Do not copy original images into the output directory")
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════╗")
    print("║   Eye Disease Dataset — Augmentation Pipeline        ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"  Input  : {args.input_dir}")
    print(f"  Output : {args.output_dir}")
    if args.target_per_class:
        print(f"  Target : {args.target_per_class} images/class (uniform)")
    else:
        print(f"  Target : per-class defaults from paper")
    print()

    augment_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        target_per_class=args.target_per_class,
        copy_originals=not args.no_copy_originals,
    )


if __name__ == "__main__":
    main()
