import numpy as np
import pytest

from acoustic.reference import build_clip_vector


def test_output_shape():
    log_mel = np.random.default_rng(42).normal(size=(128, 313))
    vector = build_clip_vector(log_mel)

    assert vector.shape == (640,)


def test_output_dtype():
    log_mel = np.random.default_rng(42).normal(size=(128, 313))
    vector = build_clip_vector(log_mel)

    assert vector.dtype == np.float32


def test_output_is_finite():
    log_mel = np.random.default_rng(42).normal(size=(128, 313))
    vector = build_clip_vector(log_mel)

    assert np.isfinite(vector).all()


def test_statistics():
    log_mel = np.ones((128, 313), dtype=np.float32) * 5
    vector = build_clip_vector(log_mel)

    np.testing.assert_allclose(vector[:128], 5.0)
    np.testing.assert_allclose(vector[128:256], 0.0)
    np.testing.assert_allclose(vector[256:], 5.0)


def test_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        build_clip_vector(np.ones(128))


def test_rejects_empty_input():
    with pytest.raises(ValueError):
        build_clip_vector(np.empty((128, 0)))


def test_rejects_non_finite_values():
    log_mel = np.ones((128, 313))
    log_mel[0, 0] = np.nan

    with pytest.raises(ValueError):
        build_clip_vector(log_mel)


from acoustic.reference import KNNReferenceDetector


def test_detector_can_fit():
    X = np.random.default_rng(42).normal(size=(50, 640))
    detector = KNNReferenceDetector(k=5)

    result = detector.fit(X)

    assert result is detector
    assert detector.is_fitted


def test_detector_returns_one_score_per_sample():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(50, 640))
    X_test = rng.normal(size=(10, 640))

    detector = KNNReferenceDetector(k=5)
    detector.fit(X_train)

    scores = detector.score_samples(X_test)

    assert scores.shape == (10,)
    assert np.isfinite(scores).all()


def test_anomalies_receive_higher_scores():
    rng = np.random.default_rng(42)

    X_train = rng.normal(loc=0, scale=1, size=(100, 20))
    X_normal = rng.normal(loc=0, scale=1, size=(10, 20))
    X_anomaly = rng.normal(loc=8, scale=1, size=(10, 20))

    detector = KNNReferenceDetector(k=5)
    detector.fit(X_train)

    normal_scores = detector.score_samples(X_normal)
    anomaly_scores = detector.score_samples(X_anomaly)

    assert anomaly_scores.mean() > normal_scores.mean()


def test_detector_rejects_invalid_k():
    with pytest.raises(ValueError):
        KNNReferenceDetector(k=0)


def test_detector_rejects_scoring_before_fit():
    detector = KNNReferenceDetector(k=5)

    with pytest.raises(RuntimeError):
        detector.score_samples(np.ones((5, 640)))


def test_detector_rejects_too_large_k():
    detector = KNNReferenceDetector(k=20)

    with pytest.raises(ValueError):
        detector.fit(np.ones((10, 640)))


def test_scaler_is_fitted_on_training_data_only():
    rng = np.random.default_rng(42)

    X_train = rng.normal(size=(50, 20))
    X_test = rng.normal(loc=100, size=(10, 20))

    detector = KNNReferenceDetector(k=5)
    detector.fit(X_train)

    np.testing.assert_allclose(
        detector.scaler.mean_,
        X_train.mean(axis=0),
    )
