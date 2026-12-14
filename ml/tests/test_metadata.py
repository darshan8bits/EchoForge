import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "scripts"),
)

from build_metadata import parse_filename


def test_parse_source_training_file():
    result = parse_filename("section_00_source_train_normal_0000_n_B.wav")

    assert result["split"] == "train"
    assert result["label"] == ""
    assert result["domain"] == "source"
    assert result["d1p"] == "n"
    assert result["d1v"] == "B"


def test_parse_target_test_anomaly_file():
    result = parse_filename("section_00_target_test_anomaly_0044_n_E.wav")

    assert result["split"] == "test"
    assert result["label"] == "anomaly"
    assert result["domain"] == "target"
    assert result["d1v"] == "E"


def test_parse_source_test_normal_file():
    result = parse_filename("section_00_source_test_normal_0001_n_A.wav")

    assert result["split"] == "test"
    assert result["label"] == "normal"
    assert result["domain"] == "source"


def test_parse_supplemental_file():
    result = parse_filename("section_00_noise_0000_n_A.wav")

    assert result["split"] == "supplemental"
    assert result["label"] == ""
    assert result["domain"] == ""
    assert result["d1p"] == "n"
    assert result["d1v"] == "A"


def test_reject_invalid_filename():
    with pytest.raises(ValueError):
        parse_filename("this_is_not_a_valid_audio_file.wav")
