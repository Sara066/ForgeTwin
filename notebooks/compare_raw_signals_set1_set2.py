
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SET1_DIR = PROJECT_ROOT / "data/raw/IMS/IMS/1st_test"
SET2_DIR = PROJECT_ROOT / "data/raw/IMS/IMS/2nd_test"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/ml_sensor_agnostic/set2_predictions"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# SENSOR-TO-CHANNEL MAPPING
# --------------------------------------------------

# Set 1: two channels per bearing
SET1_MAPPING = {
    "B1_S1": 0,
    "B2_S1": 2,
    "B3_S1": 4,
    "B4_S1": 6,
}

# Set 2: one channel per bearing
SET2_MAPPING = {
    "B1_S1": 0,
    "B2_S1": 1,
    "B3_S1": 2,
    "B4_S1": 3,
}

# --------------------------------------------------
# RAW SIGNAL STATISTICS
# --------------------------------------------------

def calculate_raw_statistics(signal):

    signal = np.asarray(signal, dtype=np.float64)

    return {
        "mean": np.mean(signal),
        "rms": np.sqrt(np.mean(signal ** 2)),
        "std": np.std(signal),
        "min": np.min(signal),
        "max": np.max(signal),
        "peak_to_peak": np.ptp(signal),
        "absolute_peak": np.max(np.abs(signal)),
    }


def load_recording(file_path):

    data = pd.read_csv(
        file_path,
        header=None,
        sep=r"\s+"
    )

    return data.to_numpy(dtype=np.float64)


def inspect_dataset(dataset_name, folder, mapping):

    files = sorted([
        file for file in folder.iterdir()
        if file.is_file()
    ])

    if not files:
        raise FileNotFoundError(
            f"No recording files found in {folder}"
        )

    results = []

    print(f"\nInspecting {dataset_name}")
    print(f"Number of recordings: {len(files)}")

    # Inspect every recording
    for file_path in files:

        data = load_recording(file_path)

        if data.ndim != 2:
            raise ValueError(f"Invalid data shape: {file_path}")

        if data.shape[1] <= max(mapping.values()):
            raise ValueError(
                f"Unexpected channel count in {file_path}: "
                f"{data.shape}"
            )

        for sensor_id, channel in mapping.items():

            signal = data[:, channel]

            stats = calculate_raw_statistics(signal)

            results.append({
                "dataset": dataset_name,
                "filename": file_path.name,
                "sensor_id": sensor_id,
                **stats
            })

    return pd.DataFrame(results)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    set1_stats = inspect_dataset(
        "Set1",
        SET1_DIR,
        SET1_MAPPING
    )

    set2_stats = inspect_dataset(
        "Set2",
        SET2_DIR,
        SET2_MAPPING
    )

    combined = pd.concat(
        [set1_stats, set2_stats],
        ignore_index=True
    )

    output_file = OUTPUT_DIR / "raw_signal_statistics.csv"

    combined.to_csv(output_file, index=False)

    # Compare distributions across recordings
    comparison = (
        combined
        .groupby(["dataset", "sensor_id"])
        [
            [
                "mean",
                "rms",
                "std",
                "min",
                "max",
                "peak_to_peak",
                "absolute_peak",
            ]
        ]
        .agg(["mean", "std", "median", "min", "max"])
    )

    print("\n" + "=" * 75)
    print("RAW SIGNAL DISTRIBUTION COMPARISON")
    print("=" * 75)

    print(comparison.to_string())

    comparison_file = (
        OUTPUT_DIR / "raw_signal_distribution_comparison.csv"
    )

    comparison.to_csv(comparison_file)

    print("\nSaved individual recording statistics:")
    print(output_file)

    print("\nSaved distribution comparison:")
    print(comparison_file)

    print("\nRaw signal comparison completed!")


if __name__ == "__main__":
    main()
