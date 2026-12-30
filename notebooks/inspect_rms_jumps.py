
from pathlib import Path

import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

df = pd.read_csv(INPUT_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 2. CALCULATE RECORD-TO-RECORD RMS CHANGES
# --------------------------------------------------

change_columns = []

for channel in range(8):

    column = f"channel_{channel}_rms"

    # Percentage change compared with previous recording
    change_column = f"channel_{channel}_change_pct"

    df[change_column] = (
        df[column].pct_change() * 100
    )

    change_columns.append(change_column)


# --------------------------------------------------
# 3. DISPLAY LARGEST CHANGES PER CHANNEL
# --------------------------------------------------

print("\nLARGEST RMS CHANGES PER CHANNEL")
print("=" * 75)

for channel in range(8):

    change_column = f"channel_{channel}_change_pct"

    largest_changes = (
        df[["timestamp", change_column]]
        .dropna()
        .assign(
            absolute_change=lambda x: x[change_column].abs()
        )
        .nlargest(5, "absolute_change")
    )

    print(f"\nChannel {channel}")

    for _, row in largest_changes.iterrows():

        print(
            f"Timestamp: {row['timestamp']} | "
            f"Change: {row[change_column]:+.2f}%"
        )


# --------------------------------------------------
# 4. IDENTIFY SIMULTANEOUS CHANGES
# --------------------------------------------------

# A change greater than 5% is flagged for investigation.
# This is an exploratory threshold, not a failure threshold.

CHANGE_THRESHOLD = 5

for column in change_columns:

    df[column + "_flag"] = (
        df[column].abs() >= CHANGE_THRESHOLD
    )

flag_columns = [
    column + "_flag"
    for column in change_columns
]

df["channels_with_large_change"] = (
    df[flag_columns].sum(axis=1)
)

simultaneous_changes = df[
    df["channels_with_large_change"] >= 4
].copy()

simultaneous_changes = simultaneous_changes[
    [
        "timestamp",
        "channels_with_large_change"
    ]
]

print("\nSIMULTANEOUS RMS CHANGES")
print("=" * 75)

print(
    "Number of recordings with at least 4 channels "
    f"changing by more than {CHANGE_THRESHOLD}%: "
    f"{len(simultaneous_changes)}"
)

print("\nFirst 30 detected recordings:")

print(simultaneous_changes.head(30).to_string(index=False))


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

OUTPUT_PATH = (
    PROJECT_ROOT / "data/processed/ims_rms_jump_analysis.csv"
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nFull analysis saved to:", OUTPUT_PATH)
