
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/processed/ims_set1_sensor_features.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/ml_sensor_agnostic/"
    / "baseline_sensitivity/b2_temporal_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SENSOR_ID = "B2_S1"

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

BASELINE_MARKERS = {
    "10% baseline": 216,
    "20% baseline": 431,
    "30% baseline": 647,
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading Set 1 features...")

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])

sensor_df = (
    df[df["sensor_id"] == SENSOR_ID]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

if len(sensor_df) != 2156:
    raise ValueError(
        f"Expected 2156 recordings, found {len(sensor_df)}"
    )

sensor_df["recording_number"] = range(
    1, len(sensor_df) + 1
)

print("Sensor:", SENSOR_ID)
print("Total recordings:", len(sensor_df))


# --------------------------------------------------
# SAVE FIRST 647 RECORDINGS
# --------------------------------------------------

analysis_df = sensor_df.iloc[:647].copy()

csv_path = OUTPUT_DIR / "B2_S1_first_647_recordings.csv"

analysis_df.to_csv(csv_path, index=False)


# --------------------------------------------------
# PLOT FEATURE TRENDS
# --------------------------------------------------

fig, axes = plt.subplots(
    nrows=5,
    ncols=1,
    figsize=(15, 16),
    sharex=True
)

for ax, feature in zip(axes, FEATURES):

    ax.plot(
        analysis_df["recording_number"],
        analysis_df[feature],
        linewidth=1,
        alpha=0.8
    )

    # Mark baseline boundaries.
    for label, position in BASELINE_MARKERS.items():

        ax.axvline(
            x=position,
            linestyle="--",
            linewidth=1.2,
            label=label
        )

    ax.set_ylabel(feature)
    ax.set_title(f"B2_S1 - {feature}")
    ax.grid(alpha=0.25)

    ax.legend(loc="upper right")


axes[-1].set_xlabel("Chronological recording number")

fig.suptitle(
    "B2_S1: Feature Changes Across First 647 Set 1 Recordings",
    fontsize=15
)

plt.tight_layout()

plot_path = OUTPUT_DIR / "B2_S1_temporal_feature_trends.png"

plt.savefig(
    plot_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nAnalysis completed.")
print("CSV:", csv_path)
print("Plot:", plot_path)
