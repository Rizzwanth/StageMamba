"""
Visualization utilities for StageMamba results.

Generates:
  - Training curves (loss / accuracy)
  - Confusion matrix heatmaps
  - Model comparison bar charts
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


# ─────────────────────────────────────────────
# Training curves
# ─────────────────────────────────────────────
def plot_training_curves(
    history: List[Dict],
    save_path: Optional[str] = None,
    title: str = "Training Curves",
) -> None:
    """Plot loss and accuracy curves from training history."""
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle(title, fontsize=13, fontweight='bold')

    # Loss
    axes[0].plot(df['epoch'], df['train_loss'], label='Train', color='#2563EB')
    axes[0].plot(df['epoch'], df['val_loss'],   label='Val',   color='#DC2626', linestyle='--')
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(df['epoch'], df['train_acc'], label='Train', color='#2563EB')
    axes[1].plot(df['epoch'], df['accuracy'],  label='Val',   color='#DC2626', linestyle='--')
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

    # F1 / MCC
    axes[2].plot(df['epoch'], df['f1'],  label='F1',  color='#059669')
    axes[2].plot(df['epoch'], df['mcc'], label='MCC', color='#7C3AED', linestyle='--')
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Score")
    axes[2].set_title("F1 & MCC"); axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────────
def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> None:
    """Plot a seaborn heatmap confusion matrix."""
    fmt = ".2f" if normalize else "d"
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True, fmt=fmt, cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar=True, linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True",      fontsize=11)
    ax.set_title(title,        fontsize=13, fontweight='bold', pad=12)
    plt.xticks(rotation=35, ha='right', fontsize=8)
    plt.yticks(rotation=0,  fontsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Model comparison bar chart
# ─────────────────────────────────────────────
def plot_model_comparison(
    results_df: pd.DataFrame,
    metric: str = "accuracy",
    save_path: Optional[str] = None,
    highlight_model: str = "StageMamba",
) -> None:
    """
    Horizontal bar chart comparing model accuracies.

    Args:
        results_df:      DataFrame with columns [Model, accuracy, f1, mcc, ...].
        metric:          Column to plot on x-axis.
        save_path:       Optional save path.
        highlight_model: Name of model to highlight in a different colour.
    """
    df = results_df.sort_values(metric, ascending=True).copy()
    colors = [
        '#2563EB' if m != highlight_model else '#DC2626'
        for m in df['Model']
    ]

    fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.55)))
    bars = ax.barh(df['Model'], df[metric], color=colors, edgecolor='white')
    ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
    ax.set_xlabel(metric.replace('_', ' ').title(), fontsize=11)
    ax.set_title(f"Model Comparison — {metric.replace('_', ' ').title()}",
                 fontsize=12, fontweight='bold')
    ax.set_xlim(df[metric].min() - 0.02, df[metric].max() + 0.03)
    ax.grid(axis='x', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Full results table
# ─────────────────────────────────────────────
def results_to_latex(results_df: pd.DataFrame) -> str:
    """Convert results DataFrame to a LaTeX table string."""
    return results_df.to_latex(index=False, float_format="%.4f")


def generate_all_plots(
    results_csv: str,
    output_dir: str,
    history_csv: Optional[str] = None,
) -> None:
    """
    Generate all paper figures from saved CSVs.

    Args:
        results_csv:  Path to model_results.csv.
        output_dir:   Directory to save figures.
        history_csv:  Optional path to training history CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_csv)

    for metric in ['accuracy', 'f1', 'mcc']:
        if metric in df.columns:
            plot_model_comparison(
                df, metric=metric,
                save_path=str(output_dir / f"comparison_{metric}.png"),
            )

    if history_csv and Path(history_csv).exists():
        history = pd.read_csv(history_csv).to_dict('records')
        plot_training_curves(
            history,
            save_path=str(output_dir / "training_curves.png"),
        )
