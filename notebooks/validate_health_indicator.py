
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

path = ROOT / "data/processed/ims_set1_health_indicator.csv"

df = pd.read_csv(path, parse_dates=["timestamp"])

bearings = ["bearing_1", "bearing_2", "bearing_3", "bearing_4"]

print("\nFINAL 10 RECORDINGS")
print("=" * 80)

columns = ["timestamp"]

for bearing in bearings:
    columns.append(f"{bearing}_health")

print(df[columns].tail(10).to_string(index=False))

print("\nHEALTH INDICATOR STATISTICS")
print("=" * 80)

for bearing in bearings:

    column = f"{bearing}_health"

    print(f"\n{bearing.upper()}")

    print(f"Mean:   {df[column].mean():.2f}")
    print(f"Median: {df[column].median():.2f}")
    print(f"Minimum: {df[column].min():.2f}")
    print(f"Maximum: {df[column].max():.2f}")

    print(
        "Percentage of recordings at zero:",
        f"{(df[column] == 0).mean() * 100:.2f}%"
    )

print("\nCHANNEL-LEVEL DEGRADATION SCORES")
print("=" * 80)

for channel in range(8):

    rms = f"channel_{channel}_rms_score"
    kurt = f"channel_{channel}_kurtosis_score"

    print(
        f"Channel {channel}: "
        f"RMS={df[rms].iloc[-1]:.2f}, "
        f"Kurtosis={df[kurt].iloc[-1]:.2f}"
    )
