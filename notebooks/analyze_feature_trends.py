
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

# Load processed dataset
df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

# Basic data quality checks
print("Dataset shape:", df.shape)
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate timestamps:", df["timestamp"].duplicated().sum())

print("\nRecording period:")
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())

# Plot RMS trends for all 8 channels
fig, axes = plt.subplots(4, 2, figsize=(15, 12))

for channel in range(8):
    column = f"channel_{channel}_rms"

    ax = axes[channel // 2, channel % 2]

    ax.plot(
        df["timestamp"],
        df[column],
        linewidth=0.8
    )

    ax.set_title(f"Channel {channel} - RMS over time")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("RMS")
    ax.grid(True, alpha=0.3)

plt.suptitle(
    "NASA IMS Set 1 - Vibration RMS Trends",
    fontsize=15
)

plt.tight_layout()
plt.show()
