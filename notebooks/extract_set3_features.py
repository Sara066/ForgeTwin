
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "IMS"
    / "IMS"
    / "3rd_test"
    / "4th_test"
    / "txt"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ims_set3_sensor_features.csv"
)

# Import the existing sensor feature extraction module
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_extraction.sensor_features import (
    extract_recording_sensor_features
)


# --------------------------------------------------
# Set 3 channel mapping
# --------------------------------------------------

SENSOR_CHANNEL_MAP = {
    "B1": {"B1_S1": 0},
    "B2": {"B2_S1": 1},
    "B3": {"B3_S1": 2},
    "B4": {"B4_S1": 3}
}


# --------------------------------------------------
# Feature extraction
# --------------------------------------------------

def main():

    print("=" * 60)
    print("SET 3 SENSOR-WISE FEATURE EXTRACTION")
    print("=" * 60)

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}"
        )

    files = sorted(
        file for file in DATA_DIR.iterdir()
        if file.is_file()
    )

    if len(files) != 6324:
        raise ValueError(
            f"Expected 6324 recordings, found {len(files)}"
        )

    print(f"\nTotal recordings: {len(files)}")

    all_records = []

    for index, file_path in enumerate(files, start=1):

        try:
            # Read the vibration recording
            data = pd.read_csv(
                file_path,
                sep=r"\s+",
                header=None
            )

            data = data.astype(np.float64)

            # Validate recording dimensions
            if data.shape != (20480, 4):
                raise ValueError(
                    f"Unexpected shape {data.shape}"
                )

            if not np.isfinite(data.to_numpy()).all():
                raise ValueError(
                    "Recording contains non-finite values"
                )

            # Extract features independently for each sensor
            sensor_records = extract_recording_sensor_features(
                data,
                SENSOR_CHANNEL_MAP
            )

            # Add recording metadata
            timestamp = pd.to_datetime(
                file_path.name,
                format="%Y.%m.%d.%H.%M.%S"
            )

            for record in sensor_records:
                record["timestamp"] = timestamp
                record["filename"] = file_path.name

                all_records.append(record)

        except Exception as error:
            raise RuntimeError(
                f"Failed processing {file_path.name}: {error}"
            ) from error

        if index % 500 == 0 or index == len(files):
            print(
                f"Processed {index}/{len(files)} recordings"
            )

    # --------------------------------------------------
    # Create final dataframe
    # --------------------------------------------------

    features_df = pd.DataFrame(all_records)

    column_order = [
        "timestamp",
        "filename",
        "bearing_id",
        "sensor_id",
        "source_channel",
        "rms",
        "std",
        "kurtosis",
        "crest_factor",
        "peak_to_peak"
    ]

    features_df = features_df[column_order]

    # Sort chronologically
    features_df = features_df.sort_values(
        ["timestamp", "sensor_id"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Save output
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 60)

    print(f"\nOutput file: {OUTPUT_FILE}")
    print(f"Total rows: {len(features_df)}")
    print(f"Total columns: {len(features_df.columns)}")

    print("\nRows per sensor:")
    print(
        features_df["sensor_id"]
        .value_counts()
        .sort_index()
    )

    print("\nMissing values:")
    print(features_df.isnull().sum())

    print("\nFirst timestamp:")
    print(features_df["timestamp"].min())

    print("\nLast timestamp:")
    print(features_df["timestamp"].max())

    print("\nFirst five rows:")
    print(features_df.head())

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
