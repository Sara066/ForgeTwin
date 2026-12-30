
from pathlib import Path
import pandas as pd
import numpy as np


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/ims_set1_sensor_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data/processed/ml_sensor_agnostic"
)

DATASET_DIR = OUTPUT_DIR / "datasets"
BASELINE_DIR = OUTPUT_DIR / "baseline"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"

for directory in [
    DATASET_DIR,
    BASELINE_DIR,
    EVALUATION_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]

BASELINE_SIZE = 431
EXPECTED_TOTAL = 2156
EXPECTED_EVALUATION = EXPECTED_TOTAL - BASELINE_SIZE

REQUIRED_COLUMNS = [
    "timestamp",
    "filename",
    "bearing_id",
    "sensor_id",
    "source_channel",
    *FEATURES
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading sensor-wise feature dataset...")

df = pd.read_csv(INPUT_FILE)

missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="raise"
)

print("Total rows:", len(df))


# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

if df[REQUIRED_COLUMNS].isnull().any().any():
    raise ValueError(
        "Dataset contains missing values."
    )

if not np.isfinite(
    df[FEATURES].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Feature dataset contains non-finite values."
    )

sensor_counts = df.groupby("sensor_id").size()

if len(sensor_counts) != 8:
    raise ValueError(
        f"Expected 8 sensors, found {len(sensor_counts)}."
    )

print("\nSensor counts:")
print(sensor_counts)


# --------------------------------------------------
# PREPARE EACH SENSOR DATASET
# --------------------------------------------------

summary_records = []

for sensor_id, sensor_df in df.groupby("sensor_id"):

    print(f"\nProcessing {sensor_id}...")

    # Sort chronologically
    sensor_df = sensor_df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # Validate recording count
    if len(sensor_df) != EXPECTED_TOTAL:
        raise ValueError(
            f"{sensor_id}: Expected {EXPECTED_TOTAL} "
            f"rows, found {len(sensor_df)}."
        )

    # Validate timestamp uniqueness
    if sensor_df["timestamp"].duplicated().any():
        raise ValueError(
            f"{sensor_id}: Duplicate timestamps found."
        )

    # Keep only required columns
    sensor_df = sensor_df[REQUIRED_COLUMNS].copy()

    # ----------------------------------------------
    # Save complete sensor dataset
    # ----------------------------------------------

    dataset_path = DATASET_DIR / f"{sensor_id}.csv"

    sensor_df.to_csv(
        dataset_path,
        index=False
    )

    # ----------------------------------------------
    # Chronological split
    # ----------------------------------------------

    baseline_df = sensor_df.iloc[
        :BASELINE_SIZE
    ].copy()

    evaluation_df = sensor_df.iloc[
        BASELINE_SIZE:
    ].copy()

    # Validate split
    if len(baseline_df) != BASELINE_SIZE:
        raise ValueError(
            f"{sensor_id}: Incorrect baseline size."
        )

    if len(evaluation_df) != EXPECTED_EVALUATION:
        raise ValueError(
            f"{sensor_id}: Incorrect evaluation size."
        )

    if baseline_df["timestamp"].max() >= (
        evaluation_df["timestamp"].min()
    ):
        raise ValueError(
            f"{sensor_id}: Chronological split invalid."
        )

    # ----------------------------------------------
    # Save baseline and evaluation datasets
    # ----------------------------------------------

    baseline_path = BASELINE_DIR / f"{sensor_id}_baseline.csv"

    evaluation_path = (
        EVALUATION_DIR / f"{sensor_id}_evaluation.csv"
    )

    baseline_df.to_csv(
        baseline_path,
        index=False
    )

    evaluation_df.to_csv(
        evaluation_path,
        index=False
    )

    # ----------------------------------------------
    # Record summary
    # ----------------------------------------------

    summary_records.append({
        "sensor_id": sensor_id,
        "bearing_id": sensor_df["bearing_id"].iloc[0],
        "total_recordings": len(sensor_df),
        "baseline_recordings": len(baseline_df),
        "evaluation_recordings": len(evaluation_df),
        "baseline_start": baseline_df["timestamp"].min(),
        "baseline_end": baseline_df["timestamp"].max(),
        "evaluation_start": evaluation_df["timestamp"].min(),
        "evaluation_end": evaluation_df["timestamp"].max()
    })

    print("Total:", len(sensor_df))
    print("Baseline:", len(baseline_df))
    print("Evaluation:", len(evaluation_df))
    print("Saved successfully.")


# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

summary_df = pd.DataFrame(summary_records)

summary_path = OUTPUT_DIR / "dataset_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 55)
print("SENSOR-WISE ML DATASET PREPARATION COMPLETED")
print("=" * 55)

print("\nDataset summary:")
print(summary_df.to_string(index=False))

print("\nTotal sensors:", len(summary_df))
print(
    "Total baseline rows:",
    summary_df["baseline_recordings"].sum()
)
print(
    "Total evaluation rows:",
    summary_df["evaluation_recordings"].sum()
)

print("\nOutput directory:", OUTPUT_DIR)
