import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def build_clip_vector(log_mel: np.ndarray) -> np.ndarray:
    """
    Convert a log-Mel spectrogram into a fixed-length per-clip vector.

    Input shape:  (n_mels, frames)
    Output shape: (n_mels * 5,)
    """
    if log_mel.ndim != 2:
        raise ValueError("Expected a 2D log-Mel spectrogram.")

    if log_mel.shape[0] == 0 or log_mel.shape[1] == 0:
        raise ValueError("Log-Mel spectrogram cannot be empty.")

    if not np.isfinite(log_mel).all():
        raise ValueError("Log-Mel spectrogram contains non-finite values.")

    mean = np.mean(log_mel, axis=1)
    std = np.std(log_mel, axis=1)

    percentiles = np.percentile(
        log_mel,
        [10, 50, 90],
        axis=1,
    )

    return np.concatenate(
        [
            mean,
            std,
            percentiles[0],
            percentiles[1],
            percentiles[2],
        ]
    ).astype(np.float32)


class KNNReferenceDetector:
    """
    kNN-based reference anomaly detector.

    The reference bank consists exclusively of normal training vectors.
    Anomaly score = distance to the k-th nearest training neighbour.
    """

    def __init__(self, k: int = 5):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")

        self.k = k
        self.scaler = StandardScaler()
        self.neighbors = NearestNeighbors(
            n_neighbors=k,
            metric="euclidean",
        )
        self.is_fitted = False

    def fit(self, X_train: np.ndarray):
        """
        Fit scaler and nearest-neighbour reference bank.

        X_train must contain training recordings only.
        """
        X_train = np.asarray(X_train)

        if X_train.ndim != 2:
            raise ValueError("Training data must be a 2D array.")

        if X_train.shape[0] == 0 or X_train.shape[1] == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.isfinite(X_train).all():
            raise ValueError("Training data contains non-finite values.")

        if self.k > X_train.shape[0]:
            raise ValueError("k cannot exceed the number of training samples.")

        X_scaled = self.scaler.fit_transform(X_train)
        self.neighbors.fit(X_scaled)

        self.is_fitted = True
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Return one anomaly score per input recording.

        Higher scores indicate greater anomaly likelihood.
        """
        if not self.is_fitted:
            raise RuntimeError("Detector must be fitted before scoring.")

        X = np.asarray(X)

        if X.ndim != 2:
            raise ValueError("Input data must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Input data cannot be empty.")

        if X.shape[1] != self.scaler.n_features_in_:
            raise ValueError("Input feature count does not match training data.")

        if not np.isfinite(X).all():
            raise ValueError("Input data contains non-finite values.")

        X_scaled = self.scaler.transform(X)

        distances, _ = self.neighbors.kneighbors(X_scaled)

        # Distance to the k-th nearest neighbour.
        return distances[:, -1]
