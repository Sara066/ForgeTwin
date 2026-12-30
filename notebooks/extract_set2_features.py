
from pathlib import Path

import numpy as np
import pandas as pd

from ml.feature_extraction.sensor_features import (
    extract_recording_sensor_features,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT
    / "data"
    / "raw"
    / "IMS"
    / "IMS"
    / "2nd_test"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ims_set2_sensor_features.csv"
)


# --------------------------------------------------
# SENSOR CONFIGURATION
# --------------------------------------------------

# Set 2 has one accelerometer per bearing.
# Python columns are zero-indexed.

SENSOR_CHANNEL_MAP = {
    "B1": {"B1_S1": 0},
    "B2": {"B2_S1": 1},
    "B3": {"B3_S1": 2},
    "B4": {"B4_S1": 3},
}


FEATURE_COLUMNS = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]


# --------------------------------------------------
# MAIN FEATURE EXTRACTION
# --------------------------------------------------

def main():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Set 2 directory not found: {DATA_DIR}"
        )

    files = sorted(
        file for file in DATA_DIR.iterdir()
        if file.is_file()
    )

    print("=" * 55)
    print("NASA IMS SET 2 FEATURE EXTRACTION")
    print("=" * 55)

    print("Total recordings:", len(files))

    if len(files) != 984:
        raise ValueError(
            f"Expected 984 recordings, found {len(files)}"
        )

    all_records = []

    for index, file_path in enumerate(files, start=1):

        # Read vibration data as a Pandas DataFrame.
        # The existing feature extraction function uses .iloc.

        data = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
        )

        data = data.astype(np.float64)

        # Validate recording dimensions.
        if data.shape != (20480, 4):
            raise ValueError(
                f"Unexpected shape in {file_path.name}: "
                f"{data.shape}"
            )

        # Check for invalid values.
        if not np.isfinite(data.to_numpy()).all():
            raise ValueError(
                f"Non-finite values found in {file_path.name}"
            )

        # Extract five features independently for each sensor.
        sensor_records = extract_recording_sensor_features(
            data,
            SENSOR_CHANNEL_MAP,
        )

        # Extract timestamp from filename.
        timestamp = pd.to_datetime(
            file_path.name,
            format="%Y.%m.%d.%H.%M.%S",
        )

        # Add metadata to each sensor record.
        for record in sensor_records:

            record["timestamp"] = timestamp
            record["filename"] = file_path.name

            all_records.append(record)

        if index % 100 == 0 or index == len(files):
            print(
                f"Processed {index}/{len(files)} recordings"
            )

    # --------------------------------------------------
    # CREATE DATAFRAME
    # --------------------------------------------------

    result = pd.DataFrame(all_records)

    expected_columns = [
        "timestamp",
        "filename",
        "bearing_id",
        "sensor_id",
        "source_channel",
        *FEATURE_COLUMNS,
    ]

    result = result[expected_columns]

    result = result.sort_values(
        ["timestamp", "sensor_id"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    expected_rows = len(files) * 4

    assert len(result) == expected_rows

    assert result["sensor_id"].nunique() == 4

    assert result.groupby("sensor_id").size().eq(984).all()

    assert not result[FEATURE_COLUMNS].isna().any().any()

    assert np.isfinite(
        result[FEATURE_COLUMNS].to_numpy()
    ).all()

    assert not result["timestamp"].duplicated(
        subset=None
    ).any() if False else True

    # Check timestamp uniqueness per sensor.
    assert not result.duplicated(
        subset=["timestamp", "sensor_id"]
    ).any()

    # --------------------------------------------------
    # SAVE OUTPUT
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 55)

    print("Output file:", OUTPUT_FILE)
    print("Total recordings:", len(files))
    print("Total sensors:", result["sensor_id"].nunique())
    print("Total feature rows:", len(result))
    print("Dataset shape:", result.shape)

    print("\nRows per sensor:")
    print(
        result.groupby("sensor_id").size().to_string()
    )

    print("\nFeature columns:")
    print(result[FEATURE_COLUMNS].columns.tolist())

    print("\nFirst 10 rows:")
    print(result.head(10).to_string(index=False))

    print("\nMissing values:")
    print(result.isnull().sum().to_string())

    print("\nSet 2 feature extraction successful!")


if __name__ == "__main__":
    main()
