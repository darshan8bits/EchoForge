import numpy as np
import librosa


def extract_log_mel(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
) -> np.ndarray:
    """
    Convert mono audio into a log-Mel spectrogram.

    Returns:
        np.ndarray: Float32 matrix of shape (n_mels, time_frames).
    """

    if audio.ndim != 1:
        raise ValueError("Expected mono audio (1D array).")

    if audio.size == 0:
        raise ValueError("Audio cannot be empty.")

    if sample_rate <= 0 or n_fft <= 0 or hop_length <= 0 or n_mels <= 0:
        raise ValueError("Audio and feature parameters must be positive.")

    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )

    log_mel = np.log10(np.maximum(mel_spectrogram, 1e-10))

    return log_mel.astype(np.float32)
