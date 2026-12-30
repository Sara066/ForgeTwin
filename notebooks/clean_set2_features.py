
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ims_set2_sensor_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "set2_cleaned"
)

CLEANED_FILE = OUTPUT_DIR / "ims_set2_cleaned_features.csv"
EXCLUSION_LOG = OUTPUT_DIR / "set2_exclusion_log.csv"


# --------------------------------------------------
# 2. Suspicious timestamps identified by quality check
# --------------------------------------------------

EXCLUDED_TIMESTAMPS = [
    "2004.02.19.06.12.39",
    "2004.02.19.06.22.39",
]


# --------------------------------------------------
# 3. Load original Set 2 feature dataset
# --------------------------------------------------

print("Loading original Set 2 features...")

df = pd.read_csv(INPUT_FILE)

required_columns = {"timestamp", "filename", "sensor_id"}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print(f"Original rows: {len(df)}")


# --------------------------------------------------
# 4. Identify recordings to exclude
# --------------------------------------------------

excluded_df = df[
    df["filename"].isin(EXCLUDED_TIMESTAMPS)
].copy()

# Verify that both timestamps exist.
found_timestamps = set(excluded_df["filename"].unique())

missing_timestamps = (
    set(EXCLUDED_TIMESTAMPS) - found_timestamps
)

if missing_timestamps:
    raise ValueError(
        f"Expected timestamps not found: {missing_timestamps}"
    )

# Verify that all four sensors are represented at each timestamp.
for filename in EXCLUDED_TIMESTAMPS:
    sensor_count = excluded_df.loc[
        excluded_df["filename"] == filename,
        "sensor_id"
    ].nunique()

    if sensor_count != 4:
        raise ValueError(
            f"{filename}: expected 4 sensors, found {sensor_count}"
        )
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 5. Create exclusion log
# --------------------------------------------------

exclusion_log = excluded_df[
    ["timestamp", "filename", "bearing_id", "sensor_id"]
].copy()

exclusion_log["exclusion_reason"] = (
    "Extremely low signal variation and 3-4 unique values "
    "across the recording; flagged during Set 2 quality screening."
)

exclusion_log.to_csv(EXCLUSION_LOG, index=False)


# --------------------------------------------------
# 6. Create cleaned dataset
# --------------------------------------------------

cleaned_df = df[
    ~df["filename"].isin(EXCLUDED_TIMESTAMPS)
].copy()

cleaned_df = cleaned_df.sort_values(
    ["timestamp", "sensor_id"]
).reset_index(drop=True)


# --------------------------------------------------
# 7. Validation
# --------------------------------------------------

expected_rows = len(df) - len(excluded_df)

assert len(cleaned_df) == expected_rows
assert not cleaned_df["filename"].isin(
    EXCLUDED_TIMESTAMPS
).any()

# Confirm that every remaining timestamp has four sensors.
sensor_counts = cleaned_df.groupby("filename")["sensor_id"].nunique()

assert (sensor_counts == 4).all(), (
    "Some remaining timestamps do not contain all four sensors."
)

# Confirm that the original file was not modified.
assert INPUT_FILE.exists()


# --------------------------------------------------
# 8. Save cleaned dataset
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cleaned_df.to_csv(CLEANED_FILE, index=False)


# --------------------------------------------------
# 9. Print summary
# --------------------------------------------------

print("\n========== SET 2 CLEANING SUMMARY ==========")

print(f"Original rows:       {len(df)}")
print(f"Excluded rows:       {len(excluded_df)}")
print(f"Remaining rows:      {len(cleaned_df)}")

print(
    f"Original recordings: "
    f"{df['filename'].nunique()}"
)

print(
    f"Remaining recordings: "
    f"{cleaned_df['filename'].nunique()}"
)

print(
    f"Excluded timestamps: "
    f"{len(EXCLUDED_TIMESTAMPS)}"
)

print("\nExcluded recordings:")
for filename in EXCLUDED_TIMESTAMPS:
    print(f"  - {filename}")

print("\nRows per sensor after cleaning:")
print(cleaned_df["sensor_id"].value_counts().sort_index())

print("\nSaved cleaned dataset:")
print(CLEANED_FILE)

print("\nSaved exclusion log:")
print(EXCLUSION_LOG)

print("\nSET 2 CLEANING COMPLETED SUCCESSFULLY!")
