
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

fig, axes = plt.subplots(4, 2, figsize=(15, 12))

for channel in range(8):

    column = f"channel_{channel}_kurtosis"

    rolling_median = df[column].rolling(
        window=30,
        min_periods=1
    ).median()

    ax = axes[channel // 2, channel % 2]

    ax.plot(
        df["timestamp"],
        df[column],
        alpha=0.25,
        linewidth=0.6,
        label="Raw kurtosis"
    )

    ax.plot(
        df["timestamp"],
        rolling_median,
        linewidth=1.5,
        label="Rolling median"
    )

    ax.set_title(f"Channel {channel}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Kurtosis")
    ax.grid(alpha=0.3)
    ax.legend()

plt.suptitle("NASA IMS Set 1 - Kurtosis Trends")
plt.tight_layout()
plt.show()

# Compare first and last 100 recordings
print("\nKurtosis comparison: First 100 vs Last 100\n")

for channel in range(8):

    column = f"channel_{channel}_kurtosis"

    initial = df[column].head(100).median()
    final = df[column].tail(100).median()

    print(
        f"Channel {channel}: "
        f"Initial = {initial:.4f}, "
        f"Final = {final:.4f}"
    )
