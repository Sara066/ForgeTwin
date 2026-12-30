
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ims_set3_sensor_features.csv"
)

EXPECTED_RECORDINGS = 6324
EXPECTED_SENSORS = {
    "B1_S1": {"bearing_id": "B1", "source_channel": 0},
    "B2_S1": {"bearing_id": "B2", "source_channel": 1},
    "B3_S1": {"bearing_id": "B3", "source_channel": 2},
    "B4_S1": {"bearing_id": "B4", "source_channel": 3},
}

FEATURE_COLUMNS = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]

REQUIRED_COLUMNS = [
    "timestamp",
    "filename",
    "bearing_id",
    "sensor_id",
    "source_channel",
    *FEATURE_COLUMNS
]


# --------------------------------------------------
# Validation
# --------------------------------------------------

def main():

    print("=" * 65)
    print("SET 3 FEATURE DATASET VALIDATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Feature file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    # 1. Column validation
    print("\n1. COLUMN VALIDATION")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    assert not missing_columns, (
        f"Missing columns: {missing_columns}"
    )

    print("PASS: All required columns exist.")

    # 2. Total row count
    print("\n2. ROW COUNT VALIDATION")

    expected_rows = (
        EXPECTED_RECORDINGS * len(EXPECTED_SENSORS)
    )

    assert len(df) == expected_rows, (
        f"Expected {expected_rows} rows, found {len(df)}"
    )

    print(f"PASS: {len(df)} rows found.")

    # 3. Sensor validation
    print("\n3. SENSOR VALIDATION")

    actual_sensors = set(df["sensor_id"].unique())
    expected_sensor_ids = set(EXPECTED_SENSORS.keys())

    assert actual_sensors == expected_sensor_ids, (
        f"Unexpected sensors: {actual_sensors}"
    )

    for sensor_id, expected in EXPECTED_SENSORS.items():

        sensor_df = df[df["sensor_id"] == sensor_id]

        assert len(sensor_df) == EXPECTED_RECORDINGS, (
            f"{sensor_id}: incorrect row count"
        )

        assert (
            sensor_df["bearing_id"].nunique() == 1
            and sensor_df["bearing_id"].iloc[0]
            == expected["bearing_id"]
        ), f"{sensor_id}: incorrect bearing mapping"

        assert (
            sensor_df["source_channel"].nunique() == 1
            and sensor_df["source_channel"].iloc[0]
            == expected["source_channel"]
        ), f"{sensor_id}: incorrect channel mapping"

        print(
            f"PASS: {sensor_id} - "
            f"{len(sensor_df)} rows, "
            f"bearing {expected['bearing_id']}, "
            f"channel {expected['source_channel']}"
        )

    # 4. Missing values
    print("\n4. MISSING VALUE VALIDATION")

    missing_values = df[REQUIRED_COLUMNS].isnull().sum()

    assert missing_values.sum() == 0, (
        f"Missing values found:\n{missing_values}"
    )

    print("PASS: No missing values.")

    # 5. Finite numeric features
    print("\n5. NUMERIC FEATURE VALIDATION")

    numeric_values = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(numeric_values).all(), (
        "Non-finite feature values found."
    )

    print("PASS: All feature values are finite.")

    # 6. Duplicate timestamps per sensor
    print("\n6. DUPLICATE TIMESTAMP VALIDATION")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise"
    )

    duplicates = df.duplicated(
        subset=["sensor_id", "timestamp"]
    ).sum()

    assert duplicates == 0, (
        f"Found {duplicates} duplicate sensor timestamps."
    )

    print("PASS: No duplicate timestamps per sensor.")

    # 7. Chronological ordering
    print("\n7. CHRONOLOGICAL ORDER VALIDATION")

    for sensor_id in EXPECTED_SENSORS:

        sensor_df = df[
            df["sensor_id"] == sensor_id
        ]

        timestamps = sensor_df["timestamp"]

        assert timestamps.is_monotonic_increasing, (
            f"{sensor_id}: timestamps are not chronological."
        )

        print(f"PASS: {sensor_id} is chronological.")

    # 8. Expected timestamp range
    print("\n8. TIMESTAMP RANGE VALIDATION")

    expected_start = pd.Timestamp("2004-03-04 09:27:46")
    expected_end = pd.Timestamp("2004-04-18 02:42:55")

    actual_start = df["timestamp"].min()
    actual_end = df["timestamp"].max()

    assert actual_start == expected_start, (
        f"Unexpected start timestamp: {actual_start}"
    )

    assert actual_end == expected_end, (
        f"Unexpected end timestamp: {actual_end}"
    )

    print(f"First timestamp: {actual_start}")
    print(f"Last timestamp:  {actual_end}")
    print("PASS: Timestamp range matches the audit.")

    # 9. Feature summary
    print("\n9. FEATURE SUMMARY")

    print(
        df.groupby("sensor_id")[FEATURE_COLUMNS]
        .agg(["mean", "std", "min", "max"])
        .round(5)
    )

    print("\n" + "=" * 65)
    print("ALL SET 3 VALIDATION TESTS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
