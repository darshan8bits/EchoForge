import numpy as np
import pandas as pd


def split_normal_train(df: pd.DataFrame, seed: int = 42):
    """
    Split Fan's normal training recordings into contiguous
    train, validation and calibration sets.

    Splitting is performed independently for each recording
    sequence, preserving chronological order.

    Returns:
        train_indices, val_indices, calib_indices
        (sets of original DataFrame indices)
    """
    required = {
        "machine",
        "split",
        "label",
        "domain",
        "section",
        "index",
        "d1p",
        "d1v",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    # Only Fan training recordings are permitted.
    data = df[(df["machine"] == "fan") & (df["split"] == "train")].copy()

    if data.empty:
        raise ValueError("No Fan training recordings found.")

    # Training recordings must be normal.
    labels = data["label"].dropna().astype(str).str.lower()

    if not labels.isin(["normal"]).all():
        raise ValueError("Training data contains non-normal labels.")

    if data["index"].isna().any():
        raise ValueError("Recording indices cannot be missing.")

    # Each attribute combination represents a separate sequence.
    group_columns = ["domain", "section", "d1p", "d1v"]

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []
    calib_indices = []

    for _, group in data.groupby(
        group_columns,
        dropna=False,
        sort=True,
    ):
        group = group.sort_values("index", kind="stable")

        indices = group.index.to_numpy()
        n = len(indices)

        # Initial allocation using floor.
        raw_counts = np.array([0.70, 0.15, 0.15]) * n
        counts = np.floor(raw_counts).astype(int)

        # Distribute remaining recordings according to
        # largest fractional remainder.
        remaining = n - counts.sum()
        fractions = raw_counts - counts

        # Seed controls deterministic tie-breaking.
        tie_break = rng.random(3)
        priority = np.lexsort((tie_break, -fractions))

        for position in priority[:remaining]:
            counts[position] += 1

        train_end = counts[0]
        val_end = train_end + counts[1]

        train_indices.extend(indices[:train_end])
        val_indices.extend(indices[train_end:val_end])
        calib_indices.extend(indices[val_end:])

    return (
        set(train_indices),
        set(val_indices),
        set(calib_indices),
    )
