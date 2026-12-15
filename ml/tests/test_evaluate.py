import numpy as np
import pytest

from acoustic.evaluate import (
    auc,
    partial_auc,
    tpr_at_fpr,
    false_alarms_per_hour,
    bootstrap_ci,
)


def test_perfect_auc():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    assert auc(y_true, scores) == 1.0


def test_inverted_auc():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])

    assert auc(y_true, scores) == 0.0


def test_random_scorer_auc():
    rng = np.random.default_rng(42)

    y_true = np.array([0] * 500 + [1] * 500)
    scores = rng.random(1000)

    assert 0.45 < auc(y_true, scores) < 0.55


def test_partial_auc():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    assert partial_auc(y_true, scores) == 1.0


def test_tpr_at_fpr():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.5])

    result = tpr_at_fpr(y_true, scores, 0.25)

    assert result == 1.0


def test_false_alarms_per_hour():
    scores = np.array([0.1, 0.8, 0.9, 0.2])
    threshold = 0.7

    result = false_alarms_per_hour(scores, threshold)

    assert result == pytest.approx(180.0)


def test_bootstrap_reproducibility():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    ci1 = bootstrap_ci(auc, y_true, scores, n=100, seed=42)
    ci2 = bootstrap_ci(auc, y_true, scores, n=100, seed=42)

    assert ci1 == ci2


def test_invalid_labels():
    with pytest.raises(ValueError):
        auc(np.array([0, 2]), np.array([0.1, 0.9]))


def test_invalid_max_fpr():
    with pytest.raises(ValueError):
        partial_auc(
            np.array([0, 1]),
            np.array([0.1, 0.9]),
            max_fpr=0,
        )
