
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "Set 1": ROOT / "data/processed/ims_set1_sensor_features.csv",
    "Set 2": ROOT / "data/processed/ml_sensor_agnostic/set2_cleaned/ims_set2_cleaned_features.csv",
    "Set 3": ROOT / "data/processed/ims_set3_sensor_features.csv",
}

for name, path in FILES.items():

    print("\n" + "=" * 75)
    print(name.upper())
    print("=" * 75)

    if not path.exists():
        print(f"FILE NOT FOUND: {path}")
        continue

    df = pd.read_csv(path)

    print(f"File: {path}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))

    print("\nSensor counts:")
    if "sensor_id" in df.columns:
        print(df["sensor_id"].value_counts().sort_index())

    print("\nBaseline indicators:")
    for column in ["is_baseline", "baseline", "stage"]:
        if column in df.columns:
            print(f"\n{column}:")
            print(df[column].value_counts(dropna=False).to_string())
