from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def _validate_inputs(y_true, scores):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    if y_true.ndim != 1 or scores.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(y_true) != len(scores) or len(y_true) == 0:
        raise ValueError("Inputs must have equal, non-zero lengths.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")

    if len(np.unique(y_true)) != 2:
        raise ValueError("Both classes must be present.")

    return y_true.astype(int), scores


def auc(y_true, scores):
    y_true, scores = _validate_inputs(y_true, scores)
    return float(roc_auc_score(y_true, scores))


def partial_auc(y_true, scores, max_fpr=0.1):
    y_true, scores = _validate_inputs(y_true, scores)

    if not 0 < max_fpr <= 1:
        raise ValueError("max_fpr must be in the interval (0, 1].")

    return float(roc_auc_score(y_true, scores, max_fpr=max_fpr))


def tpr_at_fpr(y_true, scores, target_fpr):
    y_true, scores = _validate_inputs(y_true, scores)

    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be between 0 and 1.")

    fpr, tpr, _ = roc_curve(y_true, scores)

    eligible = tpr[fpr <= target_fpr]

    return float(np.max(eligible)) if len(eligible) else 0.0


def false_alarms_per_hour(
    scores_normal,
    threshold,
    clip_seconds=10,
):
    scores_normal = np.asarray(scores_normal, dtype=float)

    if scores_normal.ndim != 1 or len(scores_normal) == 0:
        raise ValueError("scores_normal must be a non-empty 1D array.")

    if not np.isfinite(scores_normal).all():
        raise ValueError("Scores must be finite.")

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    if clip_seconds <= 0:
        raise ValueError("clip_seconds must be positive.")

    false_alarms = np.sum(scores_normal >= threshold)
    total_hours = (len(scores_normal) * clip_seconds) / 3600

    return float(false_alarms / total_hours)


def bootstrap_ci(
    metric_fn: Callable,
    y_true,
    scores,
    n=1000,
    seed=42,
):
    y_true, scores = _validate_inputs(y_true, scores)

    if n <= 0:
        raise ValueError("n must be positive.")

    rng = np.random.default_rng(seed)

    negative_indices = np.flatnonzero(y_true == 0)
    positive_indices = np.flatnonzero(y_true == 1)

    results = []

    for _ in range(n):
        sampled_negative = rng.choice(
            negative_indices,
            size=len(negative_indices),
            replace=True,
        )

        sampled_positive = rng.choice(
            positive_indices,
            size=len(positive_indices),
            replace=True,
        )

        indices = np.concatenate([sampled_negative, sampled_positive])

        results.append(metric_fn(y_true[indices], scores[indices]))

    lower, upper = np.percentile(results, [2.5, 97.5])

    return float(lower), float(upper)


def report(df):
    required_columns = {"machine", "domain", "y_true", "score"}

    if not required_columns.issubset(df.columns):
        raise ValueError(f"DataFrame must contain: {required_columns}")

    results = []

    for (machine, domain), group in df.groupby(["machine", "domain"]):
        y_true = group["y_true"].to_numpy()
        scores = group["score"].to_numpy()

        result = {
            "machine": machine,
            "domain": domain,
            "auc": auc(y_true, scores),
            "partial_auc": partial_auc(y_true, scores, max_fpr=0.1),
            "tpr_at_fpr_001": tpr_at_fpr(y_true, scores, 0.001),
            "tpr_at_fpr_01": tpr_at_fpr(y_true, scores, 0.01),
        }

        result["auc_ci"] = bootstrap_ci(auc, y_true, scores)

        results.append(result)

    return pd.DataFrame(results)
