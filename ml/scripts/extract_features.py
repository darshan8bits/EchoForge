from pathlib import Path
import argparse

import librosa
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from acoustic.features import extract_log_mel


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config():
    config_path = PROJECT_ROOT / "ml" / "configs" / "features.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def extract_machine(machine: str):
    metadata_path = PROJECT_ROOT / "ml" / "data" / "metadata.csv"
    metadata = pd.read_csv(metadata_path)

    metadata = metadata[metadata["machine"] == machine]

    if metadata.empty:
        raise ValueError(f"No recordings found for machine: {machine}")

    config = load_config()

    output_root = PROJECT_ROOT / "ml" / "data" / "features" / machine

    processed = 0
    skipped = 0

    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc=f"Extracting {machine}",
    ):
        audio_path = PROJECT_ROOT / row["path"]

        relative_path = Path(row["path"]).relative_to(
            Path("ml/data/raw/dev_fan") / machine
        )

        output_path = output_root / relative_path.with_suffix(".npy")

        if output_path.exists():
            skipped += 1
            continue

        output_path.parent.mkdir(parents=True, exist_ok=True)

        audio, sr = librosa.load(
            audio_path,
            sr=config["sample_rate"],
            mono=True,
        )

        features = extract_log_mel(
            audio,
            sr,
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            n_mels=config["n_mels"],
        )

        np.save(output_path, features)

        processed += 1

    print(f"\nMachine: {machine}")
    print(f"Extracted: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Total: {processed + skipped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--machine", required=True)

    args = parser.parse_args()

    extract_machine(args.machine)
