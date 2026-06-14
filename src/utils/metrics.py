"""
Evaluation metrics for multi-class classification.

Computes: Accuracy, Precision, Recall, F1-Score (weighted), MCC.
"""

from __future__ import annotations
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str] | None = None,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics reported in the paper.

    Args:
        y_true:       Ground-truth class indices.
        y_pred:       Predicted class indices.
        class_names:  Optional list of class name strings.

    Returns:
        dict with keys: accuracy, precision, recall, f1, mcc
    """
    acc       = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    mcc = matthews_corrcoef(y_true, y_pred)

    return {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1":        round(f1,   4),
        "mcc":       round(mcc,  4),
    }


def compute_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    normalize: str | None = "true",
) -> np.ndarray:
    """Return a (num_classes × num_classes) confusion matrix."""
    return confusion_matrix(y_true, y_pred, normalize=normalize)


def print_classification_report(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str] | None = None,
) -> None:
    print(classification_report(y_true, y_pred, target_names=class_names,
                                zero_division=0))


def top_k_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    k: int = 5,
) -> float:
    """Compute top-k accuracy."""
    with torch.no_grad():
        _, top_k_preds = logits.topk(k, dim=1)
        correct = top_k_preds.eq(targets.view(-1, 1).expand_as(top_k_preds))
        return correct.any(dim=1).float().mean().item()
