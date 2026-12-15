import numpy as np
import pandas as pd
import pytest

from acoustic.splits import split_normal_train


def make_metadata():
    rows = []

    sequences = [
        ("source", "B", 330),
        ("source", "A", 330),
        ("source", "C", 330),
        ("target", "D", 5),
        ("target", "E", 5),
    ]

    for domain, d1v, count in sequences:
        for i in range(count):
            rows.append(
                {
                    "machine": "fan",
                    "split": "train",
                    "label": np.nan,
                    "domain": domain,
                    "section": 0,
                    "index": i,
                    "d1p": "n",
                    "d1v": d1v,
                }
            )

    return pd.DataFrame(rows)


def test_split_sizes():
    df = make_metadata()

    train, val, calib = split_normal_train(df, seed=42)

    assert len(train) + len(val) + len(calib) == len(df)

    assert len(train) == 699
    assert len(val) + len(calib) == 301


def test_no_overlap():
    df = make_metadata()

    train, val, calib = split_normal_train(df)

    assert train.isdisjoint(val)
    assert train.isdisjoint(calib)
    assert val.isdisjoint(calib)


def test_all_indices_accounted_for():
    df = make_metadata()

    train, val, calib = split_normal_train(df)

    combined = train | val | calib

    assert combined == set(df.index)


def test_deterministic_split():
    df = make_metadata()

    result1 = split_normal_train(df, seed=42)
    result2 = split_normal_train(df, seed=42)

    assert result1 == result2


def test_contiguous_blocks():
    df = make_metadata()

    train, val, calib = split_normal_train(df)

    for _, group in df.groupby(
        ["domain", "section", "d1p", "d1v"],
        dropna=False,
    ):
        indices = sorted(group.index)

        split_membership = [
            ("train" if i in train else "val" if i in val else "calib") for i in indices
        ]

        # A sequence must not switch back to an earlier split.
        transitions = sum(
            split_membership[i] != split_membership[i - 1]
            for i in range(1, len(split_membership))
        )

        assert transitions <= 2


def test_excludes_test_and_supplemental():
    df = make_metadata()

    extra = df.iloc[[0]].copy()
    extra["split"] = "test"

    supplemental = df.iloc[[1]].copy()
    supplemental["split"] = "supplemental"

    df = pd.concat(
        [df, extra, supplemental],
        ignore_index=True,
    )

    train, val, calib = split_normal_train(df)

    selected = train | val | calib

    assert len(selected) == 1000


def test_rejects_missing_columns():
    df = make_metadata().drop(columns=["d1v"])

    with pytest.raises(ValueError):
        split_normal_train(df)


def test_rejects_anomalous_training_labels():
    df = make_metadata()
    df["label"] = df["label"].astype("object")
    df.loc[0, "label"] = "anomaly"

    with pytest.raises(ValueError):
        split_normal_train(df)
