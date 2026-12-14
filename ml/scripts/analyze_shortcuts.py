import matplotlib.pyplot as plt
from pathlib import Path

import librosa
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def calculate_audio_statistics(audio_path: Path) -> tuple[float, float]:
    audio, sr = librosa.load(
        audio_path,
        sr=None,
        mono=True,
    )

    rms = librosa.feature.rms(y=audio).mean()

    spectral_centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr,
    ).mean()

    return float(rms), float(spectral_centroid)


def main():
    metadata_path = PROJECT_ROOT / "ml" / "data" / "metadata.csv"
    metadata = pd.read_csv(metadata_path)

    # Only fan test recordings: never use training data here.
    test_data = metadata[
        (metadata["machine"] == "fan") & (metadata["split"] == "test")
    ].copy()

    results = []

    for _, row in tqdm(
        test_data.iterrows(),
        total=len(test_data),
        desc="Analyzing fan test recordings",
    ):
        audio_path = PROJECT_ROOT / row["path"]

        rms, centroid = calculate_audio_statistics(audio_path)

        results.append(
            {
                "path": row["path"],
                "domain": row["domain"],
                "label": row["label"],
                "rms": rms,
                "spectral_centroid": centroid,
            }
        )

    results_df = pd.DataFrame(results)

    output_dir = PROJECT_ROOT / "reports" / "shortcut_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "fan_test_statistics.csv"
    results_df.to_csv(output_path, index=False)

    # Plot RMS distributions
    output_dir.mkdir(parents=True, exist_ok=True)

    for feature in ["rms", "spectral_centroid"]:
        plt.figure(figsize=(10, 6))

        groups = [
            results_df[
                (results_df["domain"] == domain) & (results_df["label"] == label)
            ][feature].values
            for domain in ["source", "target"]
            for label in ["normal", "anomaly"]
        ]

        labels = [
            "Source Normal",
            "Source Anomaly",
            "Target Normal",
            "Target Anomaly",
        ]

        plt.boxplot(groups, tick_labels=labels)
        plt.title(f"{feature.replace('_', ' ').title()} Distribution")
        plt.ylabel(feature)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plot_path = output_dir / f"fan_{feature}_distribution.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()

        print(f"Plot saved: {plot_path}")

    print("\nAnalysis complete!")
    print(f"Recordings analyzed: {len(results_df)}")
    print(f"Results saved to: {output_path}")

    print("\nSummary:")
    print(
        results_df.groupby(["domain", "label"])[["rms", "spectral_centroid"]]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
