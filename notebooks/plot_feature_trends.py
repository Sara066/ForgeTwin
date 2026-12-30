
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

df = pd.read_csv(INPUT_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")

BEARINGS = {
    "Bearing 1": [0, 1],
    "Bearing 2": [2, 3],
    "Bearing 3": [4, 5],
    "Bearing 4": [6, 7],
}

fig, axes = plt.subplots(4, 2, figsize=(16, 16))

for row, (bearing, channels) in enumerate(BEARINGS.items()):

    for channel in channels:

        rms = (
            df[f"channel_{channel}_rms"]
            .rolling(30, min_periods=1)
            .median()
        )

        kurtosis = (
            df[f"channel_{channel}_kurtosis"]
            .rolling(30, min_periods=1)
            .median()
        )

        axes[row, 0].plot(
            df["timestamp"],
            rms,
            label=f"Channel {channel}"
        )

        axes[row, 1].plot(
            df["timestamp"],
            kurtosis,
            label=f"Channel {channel}"
        )

    axes[row, 0].set_title(f"{bearing} - RMS")
    axes[row, 1].set_title(f"{bearing} - Kurtosis")

    axes[row, 0].set_ylabel("RMS")
    axes[row, 1].set_ylabel("Kurtosis")

    axes[row, 0].legend()
    axes[row, 1].legend()

    axes[row, 0].grid(alpha=0.3)
    axes[row, 1].grid(alpha=0.3)

plt.tight_layout()

OUTPUT_PATH = (
    PROJECT_ROOT / "data/processed/ims_feature_trends.png"
)

plt.savefig(OUTPUT_PATH, dpi=300)

print("Saved plot to:", OUTPUT_PATH)

plt.show()
