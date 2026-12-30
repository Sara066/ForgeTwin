
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Focus on bearings 3 and 4
fig, axes = plt.subplots(2, 2, figsize=(15, 9))

channels = [4, 5, 6, 7]

for i, channel in enumerate(channels):

    ax = axes[i // 2, i % 2]

    rms_col = f"channel_{channel}_rms"
    kurtosis_col = f"channel_{channel}_kurtosis"

    # Normalize each feature independently to [0, 1]
    rms_min = df[rms_col].min()
    rms_max = df[rms_col].max()

    kurt_min = df[kurtosis_col].min()
    kurt_max = df[kurtosis_col].max()

    rms_norm = (
        (df[rms_col] - rms_min) /
        (rms_max - rms_min)
    )

    kurt_norm = (
        (df[kurtosis_col] - kurt_min) /
        (kurt_max - kurt_min)
    )

    # Rolling medians
    rms_smooth = rms_norm.rolling(
        30, min_periods=1
    ).median()

    kurt_smooth = kurt_norm.rolling(
        30, min_periods=1
    ).median()

    ax.plot(
        df["timestamp"],
        rms_smooth,
        label="Normalized RMS",
        linewidth=1.5
    )

    ax.plot(
        df["timestamp"],
        kurt_smooth,
        label="Normalized Kurtosis",
        linewidth=1.5
    )

    bearing = 3 if channel in [4, 5] else 4

    ax.set_title(f"Bearing {bearing} - Channel {channel}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Normalized feature value")
    ax.legend()
    ax.grid(alpha=0.3)

plt.suptitle("RMS vs Kurtosis - Bearing Degradation Comparison")
plt.tight_layout()
plt.show()
