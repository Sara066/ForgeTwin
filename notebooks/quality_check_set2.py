
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "IMS" / "IMS" / "2nd_test"

CHANNEL_NAMES = ["B1_S1", "B2_S1", "B3_S1", "B4_S1"]

records = []

files = sorted(
    [f for f in DATA_DIR.iterdir() if f.is_file()],
    key=lambda f: f.name
)

for file_path in files:
    try:
        data = pd.read_csv(
            file_path,
            header=None,
            sep=r"\s+"
        ).astype(np.float64)

        if data.shape != (20480, 4):
            print(f"Unexpected shape: {file_path.name}: {data.shape}")
            continue

        for channel_index, sensor_id in enumerate(CHANNEL_NAMES):
            signal = data.iloc[:, channel_index].to_numpy()

            records.append({
                "filename": file_path.name,
                "sensor_id": sensor_id,
                "rms": np.sqrt(np.mean(signal ** 2)),
                "std": np.std(signal),
                "unique_values": np.unique(signal).size,
                "zero_fraction": np.mean(signal == 0),
                "minimum": signal.min(),
                "maximum": signal.max(),
                "peak_to_peak": np.ptp(signal)
            })

    except Exception as error:
        print(f"Error reading {file_path.name}: {error}")

df = pd.DataFrame(records)

# Conservative screening rules for investigation.
# These are diagnostic flags, not validated failure criteria.
df["low_variation_flag"] = (
    (df["unique_values"] <= 5) &
    (df["rms"] < 0.01)
)

df["high_zero_fraction_flag"] = (
    df["zero_fraction"] > 0.10
)

df["quality_flag"] = (
    df["low_variation_flag"] |
    df["high_zero_fraction_flag"]
)

output_dir = (
    PROJECT_ROOT /
    "data" /
    "processed" /
    "ml_sensor_agnostic" /
    "diagnostics"
)

output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "set2_quality_report.csv"
df.to_csv(output_file, index=False)

print("\n========== SET 2 QUALITY REPORT ==========")

print(f"Total recordings: {len(files)}")
print(f"Total sensor-recording observations: {len(df)}")

print("\nQuality flags by sensor:")
print(
    df.groupby("sensor_id")[
        ["low_variation_flag", "high_zero_fraction_flag", "quality_flag"]
    ].sum()
)

print("\nUnique flagged timestamps:")
print(
    df.loc[df["quality_flag"], "filename"].nunique()
)

print("\nFlagged observations:")
print(
    df[df["quality_flag"]][
        ["filename", "sensor_id", "rms", "unique_values", "zero_fraction"]
    ].to_string(index=False)
)

print(f"\nSaved report: {output_file}")
