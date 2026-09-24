"""Evaluation metrics and the composite early-stopping score."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(labels, logits, threshold: float = 0.5) -> dict:
    """Binary classification metrics from raw logits; `threshold` applies to probabilities."""
    labels = np.asarray(labels).astype(int)
    probs = expit(np.asarray(logits, dtype=np.float64))
    preds = (probs >= threshold).astype(int)

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    per_class = cm.diagonal() / np.clip(cm.sum(axis=1), 1, None)

    return {
        "pr_auc": average_precision_score(labels, probs),
        "roc_auc": roc_auc_score(labels, probs),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "mcc": matthews_corrcoef(labels, preds),
        "class0_acc": per_class[0],
        "class1_acc": per_class[1],
    }


def composite_score(metrics: dict, metric_type: str = "HM", lambda_param: float = 0.5) -> float:
    """lambda * ROC-AUC + (1 - lambda) * balance term over per-class accuracies.

    HM: harmonic mean of the two per-class accuracies; G-Mean: geometric mean.
    Rewards models that separate classes well *and* do not ignore the minority class.
    """
    a0, a1 = metrics["class0_acc"], metrics["class1_acc"]
    if metric_type == "HM":
        balance = 2 * a0 * a1 / (a0 + a1 + 1e-8)
    elif metric_type == "G-Mean":
        balance = (a0 * a1) ** 0.5
    else:
        raise ValueError("metric_type must be 'HM' or 'G-Mean'.")
    return lambda_param * metrics["roc_auc"] + (1 - lambda_param) * balance


def format_metrics(metrics: dict) -> str:
    return " | ".join(f"{k} {v:.4f}" for k, v in metrics.items())
