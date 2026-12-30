
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT / "data/processed/ims_set1_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data/processed/ml"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. FEATURE CONFIGURATION
# ==================================================

# Five candidate features selected for the first
# Isolation Forest experiment.

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]


# Set 1 channel mapping:
# Each bearing has two vibration sensor channels.

BEARINGS = {
    "Bearing_1": [0, 1],
    "Bearing_2": [2, 3],
    "Bearing_3": [4, 5],
    "Bearing_4": [6, 7]
}


# ==================================================
# 3. LOAD DATASET
# ==================================================

print("\nLoading NASA IMS feature dataset...")

df = pd.read_csv(INPUT_PATH)

print("Original dataset shape:", df.shape)


# ==================================================
# 4. VALIDATE REQUIRED COLUMNS
# ==================================================

print("\nChecking required columns...")

required_columns = ["timestamp"]

for channel in range(8):

    for feature in FEATURES:

        required_columns.append(
            f"channel_{channel}_{feature}"
        )


missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("All required feature columns are present.")


# ==================================================
# 5. TIMESTAMP VALIDATION
# ==================================================

print("\nValidating timestamps...")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

invalid_timestamps = df["timestamp"].isna().sum()

print("Invalid timestamps:", invalid_timestamps)

if invalid_timestamps > 0:

    raise ValueError(
        "Invalid timestamps found. Inspect the source CSV "
        "before proceeding."
    )


# Sort chronologically.

df = df.sort_values("timestamp").reset_index(drop=True)


# Check duplicate timestamps.

duplicate_timestamps = df["timestamp"].duplicated().sum()

print("Duplicate timestamps:", duplicate_timestamps)

if duplicate_timestamps > 0:

    raise ValueError(
        "Duplicate timestamps found. Do not remove them "
        "automatically; inspect the original recordings."
    )


# ==================================================
# 6. NUMERICAL DATA VALIDATION
# ==================================================

print("\nChecking numerical feature values...")

feature_columns = [
    f"channel_{channel}_{feature}"
    for channel in range(8)
    for feature in FEATURES
]

# Convert selected features to numeric.

df[feature_columns] = df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

# Check missing values.

missing_values = df[feature_columns].isna().sum().sum()

# Check infinite values.

infinite_values = np.isinf(
    df[feature_columns].to_numpy()
).sum()

print("Missing numerical values:", missing_values)
print("Infinite numerical values:", infinite_values)


if missing_values > 0:

    raise ValueError(
        "Missing numerical values found. "
        "Inspect before training."
    )


if infinite_values > 0:

    raise ValueError(
        "Infinite numerical values found. "
        "Inspect before training."
    )


# ==================================================
# 7. BASIC DATA QUALITY CHECKS
# ==================================================

print("\nChecking feature ranges...")

for column in feature_columns:

    if (df[column] < 0).any():

        print(
            f"WARNING: Negative values found in {column}"
        )


# Note:
# Negative mean and skewness are physically possible.
# Our selected features are expected to be non-negative.
# We flag unusual values instead of deleting observations.


# ==================================================
# 8. GENERATE BEARING-WISE FEATURE MATRICES
# ==================================================

print("\nPreparing individual bearing datasets...")

all_bearing_data = {}

for bearing, channels in BEARINGS.items():

    print(f"\nPreparing {bearing}...")

    selected_columns = []

    for channel_index, channel in enumerate(channels):

        sensor_axis = "X" if channel_index == 0 else "Y"

        for feature in FEATURES:

            original_column = (
                f"channel_{channel}_{feature}"
            )

            new_column = (
                f"{feature}_{sensor_axis}"
            )

            selected_columns.append(
                (original_column, new_column)
            )


    # Create bearing-specific dataframe.

    bearing_df = pd.DataFrame()

    bearing_df["timestamp"] = df["timestamp"]

    for original_column, new_column in selected_columns:

        bearing_df[new_column] = df[original_column]


    # Final feature columns.

    model_features = [
        f"{feature}_{axis}"
        for axis in ["X", "Y"]
        for feature in FEATURES
    ]

    # Arrange columns consistently.

    bearing_df = bearing_df[
        ["timestamp"] + model_features
    ]


    # Save individual bearing dataset.

    output_path = (
        OUTPUT_DIR / f"{bearing.lower()}_features.csv"
    )

    bearing_df.to_csv(
        output_path,
        index=False
    )

    all_bearing_data[bearing] = bearing_df


    print("Shape:", bearing_df.shape)
    print("Saved:", output_path)


# ==================================================
# 9. CREATE COMBINED DATASET WITH BEARING ID
# ==================================================

print("\nCreating combined bearing dataset...")

combined_data = []

for bearing, bearing_df in all_bearing_data.items():

    temp_df = bearing_df.copy()

    temp_df.insert(
        1,
        "bearing_id",
        bearing
    )

    combined_data.append(temp_df)


combined_df = pd.concat(
    combined_data,
    ignore_index=True
)


combined_path = (
    OUTPUT_DIR / "all_bearings_features.csv"
)

combined_df.to_csv(
    combined_path,
    index=False
)


print("Combined dataset shape:", combined_df.shape)
print("Saved:", combined_path)


# ==================================================
# 10. GENERATE DATASET SUMMARY
# ==================================================

print("\nGenerating dataset summary...")

summary = []

for bearing, bearing_df in all_bearing_data.items():

    model_features = [
        col for col in bearing_df.columns
        if col != "timestamp"
    ]

    summary.append({
        "Bearing": bearing,
        "Recordings": len(bearing_df),
        "Features": len(model_features),
        "Missing_Values": (
            bearing_df[model_features].isna().sum().sum()
        ),
        "Duplicate_Timestamps": (
            bearing_df["timestamp"].duplicated().sum()
        )
    })


summary_df = pd.DataFrame(summary)

summary_path = (
    OUTPUT_DIR / "dataset_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


print(summary_df.to_string(index=False))


# ==================================================
# 11. FINAL REPORT
# ==================================================

print("\n" + "=" * 55)

print("ML DATASET PREPARATION COMPLETED")

print("=" * 55)

print("\nOriginal recordings:", len(df))

print("Number of bearings:", len(BEARINGS))

print("Features per bearing:", len(FEATURES) * 2)

print("Total bearing observations:", len(combined_df))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nFiles generated:")

for path in sorted(OUTPUT_DIR.glob("*.csv")):

    print("-", path.name)

print("\nOriginal feature dataset was not modified.")
