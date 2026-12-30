from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "data" / "processed"
    / "ml_sensor_agnostic"
    / "final_calibrated_pipeline"
)

for dataset in ["set1", "set2", "set3"]:

    path = OUTPUT / f"{dataset}_predictions.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"])

    print(f"\n{dataset.upper()}")

    for sensor, group in df.groupby("sensor_id"):

        group = group[
            ~group["is_baseline"].astype(bool)
        ].sort_values("timestamp")

        gaps = group["timestamp"].diff().dt.total_seconds() / 60
        segments = (gaps.isna() | (gaps > 30)).sum()

        alarms = group["sustained_alarm"].astype(bool).sum()

        print(
            f"{sensor}: "
            f"segments={segments}, "
            f"alarm_recordings={alarms}, "
            f"first_alarm="
            f"{group.loc[group['sustained_alarm'].astype(bool), 'timestamp'].min()}"
        )