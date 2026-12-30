
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

df = pd.read_csv(INPUT_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

events = [
    pd.Timestamp("2003-10-29 14:39:46"),
    pd.Timestamp("2003-11-25 23:13:21"),
    pd.Timestamp("2003-11-25 23:29:56"),
    pd.Timestamp("2003-11-25 23:39:56"),
]

rms_columns = [
    f"channel_{i}_rms" for i in range(8)
]

for event in events:

    matches = df.index[df["timestamp"] == event].tolist()

    if not matches:
        print(f"\nTimestamp not found: {event}")
        continue

    index = matches[0]

    print("\n" + "=" * 100)
    print("EVENT:", event)
    print("=" * 100)

    start = max(0, index - 2)
    end = min(len(df), index + 3)

    selected = df.loc[start:end-1, ["timestamp"] + rms_columns].copy()

    selected["minutes_since_previous"] = (
        selected["timestamp"].diff().dt.total_seconds() / 60
    )

    print(selected.to_string(index=False))


print("\nInspection completed.")
