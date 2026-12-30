
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

file_path = (
    ROOT / "data/processed/ims_set1_sensor_features.csv"
)

df = pd.read_csv(file_path)
df["timestamp"] = pd.to_datetime(df["timestamp"])

sensor = (
    df[df["sensor_id"] == "B4_S1"]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

baseline_count = int(len(sensor) * 0.20)
train_count = int(baseline_count * 0.80)

sensor["period"] = "evaluation"
sensor.loc[:train_count - 1, "period"] = "training"
sensor.loc[train_count:baseline_count - 1, "period"] = "holdout"

features = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

fig, axes = plt.subplots(
    len(features),
    1,
    figsize=(15, 14),
    sharex=True
)

for ax, feature in zip(axes, features):

    ax.plot(
        sensor["timestamp"],
        sensor[feature],
        linewidth=0.8
    )

    ax.axvline(
        sensor.iloc[train_count]["timestamp"],
        linestyle="--",
        label="Training / holdout boundary"
    )

    ax.axvline(
        sensor.iloc[baseline_count]["timestamp"],
        linestyle=":",
        label="Holdout / evaluation boundary"
    )

    ax.set_ylabel(feature)
    ax.grid(alpha=0.3)

axes[0].legend()
axes[-1].set_xlabel("Timestamp")

fig.suptitle(
    "Set1 B4_S1 — Vibration Feature Timeline",
    fontsize=14
)

plt.tight_layout()

output = (
    ROOT
    / "data/processed/model_diagnostics/"
    / "b4_feature_timeline.png"
)

plt.savefig(output, dpi=150)
plt.show()

print("Saved:", output)
