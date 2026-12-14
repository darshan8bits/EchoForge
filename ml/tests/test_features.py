import numpy as np
import pytest

from acoustic.features import extract_log_mel


@pytest.fixture
def sample_audio():
    """Generate a two-second synthetic audio signal."""
    sr = 16000
    t = np.linspace(0, 2, sr * 2, endpoint=False)

    audio = 0.5 * np.sin(2 * np.pi * 440 * t)

    return audio.astype(np.float32), sr


def test_output_shape(sample_audio):
    audio, sr = sample_audio

    features = extract_log_mel(audio, sr)

    assert features.shape[0] == 128
    assert features.shape[1] > 0


def test_output_dtype(sample_audio):
    audio, sr = sample_audio

    features = extract_log_mel(audio, sr)

    assert features.dtype == np.float32


def test_output_contains_only_finite_values(sample_audio):
    audio, sr = sample_audio

    features = extract_log_mel(audio, sr)

    assert np.isfinite(features).all()


def test_extraction_is_deterministic(sample_audio):
    audio, sr = sample_audio

    first = extract_log_mel(audio, sr)
    second = extract_log_mel(audio, sr)

    np.testing.assert_array_equal(first, second)


def test_rejects_stereo_audio():
    stereo_audio = np.zeros((16000, 2), dtype=np.float32)

    with pytest.raises(ValueError):
        extract_log_mel(stereo_audio, 16000)


def test_rejects_empty_audio():
    empty_audio = np.array([], dtype=np.float32)

    with pytest.raises(ValueError):
        extract_log_mel(empty_audio, 16000)
