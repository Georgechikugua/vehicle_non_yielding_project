"""Clip-level metrics with official class zero treated as the positive event."""

import numpy as np


def classification_metrics(labels, violation_scores, threshold=0.5) -> dict:
    from sklearn.metrics import accuracy_score, auc, average_precision_score, confusion_matrix
    from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(violation_scores, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape or set(labels.tolist()) != {0, 1}:
        raise ValueError("Metrics require aligned one-dimensional labels with both classes")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Violation scores must be finite probabilities")
    positive = (labels == 0).astype(int)
    predictions = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        positive, predictions, average="binary", zero_division=0
    )
    curve_precision, curve_recall, _ = precision_recall_curve(positive, scores)
    return {
        "accuracy": float(accuracy_score(positive, predictions)),
        "violation_precision": float(precision), "violation_recall": float(recall),
        "violation_f1": float(f1), "average_precision": float(average_precision_score(positive, scores)),
        "pr_auc_trapezoidal": float(auc(curve_recall, curve_precision)),
        "violation_prevalence": float(positive.mean()), "threshold": threshold,
        "confusion_matrix_label_order": ["non_violation", "violation"],
        "confusion_matrix": confusion_matrix(positive, predictions, labels=[0, 1]).tolist(),
    }
