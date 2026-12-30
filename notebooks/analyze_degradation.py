
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Compare first and last 100 recordings
first = df.head(100)
last = df.tail(100)

print("RMS comparison: First 100 vs Last 100 recordings\n")

for channel in range(8):
    column = f"channel_{channel}_rms"

    initial_rms = first[column].median()
    final_rms = last[column].median()

    percentage_change = (
        (final_rms - initial_rms) / initial_rms
    ) * 100

    print(f"Channel {channel}")
    print(f"  Initial median RMS: {initial_rms:.5f}")
    print(f"  Final median RMS:   {final_rms:.5f}")
    print(f"  Change:             {percentage_change:.2f}%")
    print()

# Plot rolling median trends
fig, axes = plt.subplots(4, 2, figsize=(15, 12))

for channel in range(8):
    column = f"channel_{channel}_rms"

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
        label="Raw RMS"
    )

    ax.plot(
        df["timestamp"],
        rolling_median,
        linewidth=1.5,
        label="Rolling median"
    )

    ax.set_title(f"Channel {channel}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("RMS")
    ax.grid(alpha=0.3)
    ax.legend()

plt.suptitle("RMS Degradation Analysis - NASA IMS Set 1")
plt.tight_layout()
plt.show()
