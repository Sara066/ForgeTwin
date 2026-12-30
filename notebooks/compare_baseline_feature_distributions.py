
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/processed/ims_set1_sensor_features.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/ml_sensor_agnostic/"
    / "baseline_sensitivity/feature_analysis"
)

PLOT_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["B1_S1", "B2_S1", "B3_S1", "B4_S1"]

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

BASELINES = {
    "10%": 216,
    "20%": 431,
    "30%": 647,
}


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading Set 1 sensor features...")

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["sensor_id", "timestamp"]
).reset_index(drop=True)

required = ["sensor_id", "timestamp"] + FEATURES

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 3. CALCULATE DESCRIPTIVE STATISTICS
# --------------------------------------------------

statistics = []

for sensor_id in SENSORS:

    sensor_df = (
        df[df["sensor_id"] == sensor_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if len(sensor_df) != 2156:
        raise ValueError(
            f"{sensor_id}: expected 2156 rows, "
            f"found {len(sensor_df)}"
        )

    for baseline_name, baseline_size in BASELINES.items():

        baseline = sensor_df.iloc[:baseline_size]

        for feature in FEATURES:

            values = baseline[feature]

            statistics.append({
                "sensor_id": sensor_id,
                "baseline": baseline_name,
                "baseline_recordings": baseline_size,
                "feature": feature,
                "mean": values.mean(),
                "std": values.std(),
                "median": values.median(),
                "min": values.min(),
                "max": values.max(),
            })


stats_df = pd.DataFrame(statistics)

stats_path = OUTPUT_DIR / "baseline_feature_statistics.csv"

stats_df.to_csv(stats_path, index=False)

print("\nFeature statistics saved:", stats_path)


# --------------------------------------------------
# 4. COMPARE MEAN FEATURE VALUES
# --------------------------------------------------

mean_comparison = stats_df.pivot_table(
    index=["sensor_id", "feature"],
    columns="baseline",
    values="mean"
).reset_index()

mean_path = OUTPUT_DIR / "baseline_feature_mean_comparison.csv"

mean_comparison.to_csv(mean_path, index=False)

print("\nMean feature comparison:")
print(mean_comparison.to_string(index=False))


# --------------------------------------------------
# 5. GENERATE FEATURE DISTRIBUTION PLOTS
# --------------------------------------------------

for sensor_id in SENSORS:

    sensor_df = (
        df[df["sensor_id"] == sensor_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(14, 12)
    )

    axes = axes.flatten()

    for i, feature in enumerate(FEATURES):

        ax = axes[i]

        for baseline_name, baseline_size in BASELINES.items():

            values = sensor_df.iloc[:baseline_size][feature]

            ax.hist(
                values,
                bins=30,
                density=True,
                alpha=0.45,
                label=f"{baseline_name} ({baseline_size})"
            )

        ax.set_title(feature)
        ax.set_xlabel("Feature value")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)

    axes[5].axis("off")

    fig.suptitle(
        f"{sensor_id}: Feature Distributions Across Baselines",
        fontsize=15
    )

    plt.tight_layout()

    plot_path = PLOT_DIR / f"{sensor_id}_baseline_features.png"

    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved:", plot_path)


# --------------------------------------------------
# 6. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 60)
print("BASELINE FEATURE ANALYSIS COMPLETED")
print("=" * 60)

print("Statistics:", stats_path)
print("Mean comparison:", mean_path)
print("Plots:", PLOT_DIR)
