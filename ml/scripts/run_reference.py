from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

# Ensure the ml/src directory is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from acoustic.reference import build_clip_vector, KNNReferenceDetector
from acoustic.splits import split_normal_train
from acoustic import evaluate


def load_feature_vector(feature_path: Path) -> np.ndarray:
    """Load a log-Mel feature file and convert it to a clip vector."""
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")

    log_mel = np.load(feature_path)

    return build_clip_vector(log_mel)


def get_feature_path(row: pd.Series) -> Path:
    """
    Map a metadata row to its corresponding feature file.

    Uses the filename and split rather than relying on the raw audio path.
    """
    filename = Path(row["path"]).stem + ".npy"

    return PROJECT_ROOT / "data" / "features" / "fan" / str(row["split"]) / filename


def load_vectors(
    metadata: pd.DataFrame,
    row_indices: list[int],
) -> np.ndarray:
    """Load feature vectors for the requested metadata rows."""
    vectors = []

    for idx in row_indices:
        row = metadata.loc[idx]
        feature_path = get_feature_path(row)
        vectors.append(load_feature_vector(feature_path))

    return np.stack(vectors)


def main():
    parser = argparse.ArgumentParser(
        description="Run the Fan kNN reference anomaly detector."
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of nearest neighbours (default: 5).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the training split (default: 42).",
    )

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    metadata_path = PROJECT_ROOT / "data" / "metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    print("Loading metadata...")
    metadata = pd.read_csv(metadata_path)

    # Restrict this experiment to Fan only.
    fan_metadata = metadata[metadata["machine"] == "fan"].copy()

    if fan_metadata.empty:
        raise ValueError("No Fan recordings found in metadata.")

    # Preserve original DataFrame indices for split mapping.
    fan_metadata = fan_metadata.reset_index(drop=True)

    # Build the normal training split.
    train_indices, val_indices, calib_indices = split_normal_train(
        fan_metadata,
        seed=args.seed,
    )

    train_indices = sorted(train_indices)
    val_indices = sorted(val_indices)
    calib_indices = sorted(calib_indices)

    print("\nNormal training split:")
    print(f"Training:    {len(train_indices)}")
    print(f"Validation:  {len(val_indices)}")
    print(f"Calibration: {len(calib_indices)}")

    # Load only the training reference vectors.
    print("\nLoading training feature vectors...")
    X_train = load_vectors(fan_metadata, train_indices)

    print(f"Training matrix shape: {X_train.shape}")

    # Load the test vectors separately.
    test_metadata = fan_metadata[fan_metadata["split"] == "test"].copy()

    test_indices = test_metadata.index.tolist()

    if not test_indices:
        raise ValueError("No Fan test recordings found.")

    print("\nLoading test feature vectors...")
    X_test = load_vectors(fan_metadata, test_indices)

    print(f"Test matrix shape: {X_test.shape}")

    # Test labels are accessed only for final evaluation.
    labels = (
        test_metadata["label"].astype(str).str.lower().map({"normal": 0, "anomaly": 1})
    )

    if labels.isna().any():
        raise ValueError("Unexpected or missing test labels.")

    y_test = labels.to_numpy(dtype=int)

    # Fit and score.
    print(f"\nFitting kNN detector (k={args.k})...")
    detector = KNNReferenceDetector(k=args.k)
    detector.fit(X_train)

    print("Scoring test recordings...")
    scores = detector.score_samples(X_test)

    # Evaluation.
    print("\nEvaluation results:")

    roc_auc = evaluate.auc(y_test, scores)
    p_auc = evaluate.partial_auc(y_test, scores, max_fpr=0.1)

    tpr_1 = evaluate.tpr_at_fpr(y_test, scores, 0.01)
    tpr_5 = evaluate.tpr_at_fpr(y_test, scores, 0.05)
    tpr_10 = evaluate.tpr_at_fpr(y_test, scores, 0.10)

    print(f"ROC-AUC:       {roc_auc:.4f}")
    print(f"Partial AUC:   {p_auc:.4f}")
    print(f"TPR @ 1% FPR:  {tpr_1:.4f}")
    print(f"TPR @ 5% FPR:  {tpr_5:.4f}")
    print(f"TPR @ 10% FPR: {tpr_10:.4f}")

    # Bootstrap confidence interval for ROC-AUC.
    print("\nCalculating ROC-AUC bootstrap confidence interval...")
    auc_ci = evaluate.bootstrap_ci(
        evaluate.auc,
        y_test,
        scores,
        n=1000,
        seed=args.seed,
    )

    print(f"ROC-AUC 95% CI: {auc_ci}")

    # Save per-recording scores.
    results = test_metadata[
        [
            "path",
            "machine",
            "split",
            "label",
            "domain",
            "section",
            "d1p",
            "d1v",
            "index",
        ]
    ].copy()

    results["anomaly_score"] = scores

    output_dir = PROJECT_ROOT / "reports" / "scores"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "fan_reference.csv"
    results.to_csv(output_path, index=False)

    print(f"\nSaved per-recording scores to: {output_path}")


if __name__ == "__main__":
    main()
