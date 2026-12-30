
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

first = df.head(100)
last = df.tail(100)

print("KURTOSIS COMPARISON")
print("=" * 65)

for channel in range(8):

    column = f"channel_{channel}_kurtosis"

    initial_median = first[column].median()
    final_median = last[column].median()

    initial_p90 = first[column].quantile(0.90)
    final_p90 = last[column].quantile(0.90)

    print(f"\nChannel {channel}")
    print(f"Initial median: {initial_median:.4f}")
    print(f"Final median:   {final_median:.4f}")
    print(f"Initial 90th percentile: {initial_p90:.4f}")
    print(f"Final 90th percentile:   {final_p90:.4f}")
