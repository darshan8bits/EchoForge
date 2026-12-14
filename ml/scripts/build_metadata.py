from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


SOURCE_TARGET_PATTERN = re.compile(
    r"^section_(?P<section>\d+)_"
    r"(?P<domain>source|target)_"
    r"(?P<split>train|test)_"
    r"(?P<filename_label>normal|anomaly)_"
    r"(?P<index>\d+)_"
    r"(?P<d1p>[a-z]+)_"
    r"(?P<d1v>[A-Z])\.wav$"
)

SUPPLEMENTAL_PATTERN = re.compile(
    r"^section_(?P<section>\d+)_noise_"
    r"(?P<index>\d+)_"
    r"(?P<d1p>[a-z]+)_"
    r"(?P<d1v>[A-Z])\.wav$"
)


def parse_filename(filename: str) -> dict:
    match = SOURCE_TARGET_PATTERN.match(filename)

    if match:
        data = match.groupdict()

        return {
            "split": data["split"],
            "label": data["filename_label"] if data["split"] == "test" else "",
            "domain": data["domain"],
            "section": data["section"],
            "index": data["index"],
            "d1p": data["d1p"],
            "d1v": data["d1v"],
        }

    match = SUPPLEMENTAL_PATTERN.match(filename)

    if match:
        data = match.groupdict()

        return {
            "split": "supplemental",
            "label": "",
            "domain": "",
            "section": data["section"],
            "index": data["index"],
            "d1p": data["d1p"],
            "d1v": data["d1v"],
        }

    raise ValueError(f"Unrecognized filename format: {filename}")


def build_metadata(machine_root: Path, machine: str, project_root: Path) -> pd.DataFrame:
    attributes_path = machine_root / "attributes_00.csv"

    if not attributes_path.exists():
        raise FileNotFoundError(f"Missing attributes file: {attributes_path}")

    attributes = pd.read_csv(attributes_path)

    required_columns = {"file_name", "d1p", "d1v"}
    if not required_columns.issubset(attributes.columns):
        raise ValueError(
            f"Attributes CSV must contain columns: {sorted(required_columns)}"
        )

    attribute_lookup = {
        row["file_name"].replace("\\", "/"): {
            "d1p": row["d1p"],
            "d1v": row["d1v"],
        }
        for _, row in attributes.iterrows()
    }

    records = []

    for wav_path in sorted(machine_root.rglob("*.wav")):
        parsed = parse_filename(wav_path.name)

        # CSV paths are relative to the dataset root's parent.
        csv_relative_path = wav_path.relative_to(machine_root.parent).as_posix()
        csv_attributes = attribute_lookup.get(csv_relative_path, {})

        # Prefer CSV attributes when available; otherwise use filename values.
        parsed["d1p"] = csv_attributes.get("d1p", parsed["d1p"])
        parsed["d1v"] = csv_attributes.get("d1v", parsed["d1v"])

        records.append({
            "path": wav_path.relative_to(project_root).as_posix(),
            "machine": machine,
            **parsed,
        })

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--machine-root", type=Path, required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/data/metadata.csv"))
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    machine_root = args.machine_root.resolve()
    output_path = args.output.resolve()

    metadata = build_metadata(machine_root, args.machine, project_root)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output_path, index=False)

    print(f"Machine: {args.machine}")
    print(f"Total recordings: {len(metadata)}")
    print(metadata["split"].value_counts().to_string())
    print(f"Saved metadata to: {output_path}")


if __name__ == "__main__":
    main()
