
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SET1_DIR = ROOT / "data/raw/IMS/IMS/1st_test"
SET2_DIR = ROOT / "data/raw/IMS/IMS/2nd_test"

OUTPUT_DIR = (
    ROOT / "data/processed/ml_sensor_agnostic/diagnostics"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SET1_MAPPING = {
    "B1_S1": 0,
    "B2_S1": 2,
    "B3_S1": 4,
    "B4_S1": 6,
}

SET2_MAPPING = {
    "B1_S1": 0,
    "B2_S1": 1,
    "B3_S1": 2,
    "B4_S1": 3,
}


def inspect_folder(folder, mapping, dataset_name):

    results = []

    files = sorted([
        f for f in folder.iterdir()
        if f.is_file()
    ])

    for file_path in files:

        data = pd.read_csv(
            file_path,
            header=None,
            sep=r"\s+"
        ).to_numpy(dtype=np.float64)

        for sensor_id, channel in mapping.items():

            signal = data[:, channel]

            results.append({
                "dataset": dataset_name,
                "filename": file_path.name,
                "sensor_id": sensor_id,
                "mean": np.mean(signal),
                "rms": np.sqrt(np.mean(signal ** 2)),
                "std": np.std(signal),
                "minimum": np.min(signal),
                "maximum": np.max(signal),
                "peak_to_peak": np.ptp(signal),
                "absolute_peak": np.max(np.abs(signal)),
                "zero_fraction": np.mean(signal == 0),
                "unique_values": len(np.unique(signal)),
            })

    return pd.DataFrame(results)


def main():

    set1 = inspect_folder(
        SET1_DIR, SET1_MAPPING, "Set1"
    )

    set2 = inspect_folder(
        SET2_DIR, SET2_MAPPING, "Set2"
    )

    combined = pd.concat(
        [set1, set2],
        ignore_index=True
    )

    # Show the 10 highest RMS recordings per sensor/dataset
    for dataset in ["Set1", "Set2"]:

        for sensor in SET2_MAPPING:

            subset = combined[
                (combined["dataset"] == dataset)
                & (combined["sensor_id"] == sensor)
            ]

            print("\n" + "=" * 65)
            print(f"{dataset} | {sensor} | Highest RMS")
            print("=" * 65)

            print(
                subset.nlargest(10, "rms")[
                    [
                        "filename",
                        "rms",
                        "std",
                        "minimum",
                        "maximum",
                        "peak_to_peak",
                        "absolute_peak",
                        "zero_fraction",
                        "unique_values",
                    ]
                ].to_string(index=False)
            )

            print("\nLowest RMS recordings:")

            print(
                subset.nsmallest(5, "rms")[
                    [
                        "filename",
                        "rms",
                        "std",
                        "minimum",
                        "maximum",
                        "peak_to_peak",
                        "absolute_peak",
                        "zero_fraction",
                        "unique_values",
                    ]
                ].to_string(index=False)
            )

    output = OUTPUT_DIR / "extreme_recording_statistics.csv"

    combined.to_csv(output, index=False)

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
