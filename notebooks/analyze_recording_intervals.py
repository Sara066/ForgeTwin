
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "isolation_forest"
)

BEARINGS = [
    "bearing_1",
    "bearing_2",
    "bearing_3",
    "bearing_4"
]

GAP_THRESHOLD_MINUTES = 30


for bearing in BEARINGS:

    print("\n" + "=" * 65)
    print(f"RECORDING INTERVAL ANALYSIS: {bearing.upper()}")
    print("=" * 65)

    file_path = DATA_DIR / f"{bearing}_baseline.csv"

    df = pd.read_csv(file_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Calculate time difference between consecutive recordings
    df["gap_minutes"] = (
        df["timestamp"].diff().dt.total_seconds() / 60
    )

    print("\nFirst 15 recording intervals:")
    print(
        df[["timestamp", "gap_minutes"]]
        .head(15)
        .to_string(index=False)
    )

    # Identify gaps greater than threshold
    large_gaps = df[
        df["gap_minutes"] > GAP_THRESHOLD_MINUTES
    ]

    print(
        f"\nGaps greater than {GAP_THRESHOLD_MINUTES} minutes:"
    )

    if large_gaps.empty:
        print("No large gaps found.")
    else:
        print(
            large_gaps[
                ["timestamp", "gap_minutes"]
            ].to_string(index=False)
        )

    # Identify recording sessions
    df["session_id"] = (
        df["gap_minutes"] > GAP_THRESHOLD_MINUTES
    ).cumsum()

    sessions = (
        df.groupby("session_id")
        .agg(
            start=("timestamp", "min"),
            end=("timestamp", "max"),
            recordings=("timestamp", "count")
        )
        .reset_index()
    )

    print("\nRecording sessions:")
    print(sessions.to_string(index=False))

    print(f"\nTotal sessions: {len(sessions)}")
    print(f"Total recordings: {len(df)}")
