
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/processed/distributions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. DEFINE FEATURES AND CHANNELS
# --------------------------------------------------

FEATURES = [
    "mean",
    "rms",
    "std",
    "kurtosis",
    "skewness",
    "crest_factor",
    "peak_to_peak"
]

CHANNELS = range(8)


# --------------------------------------------------
# 4. OVERALL FEATURE DISTRIBUTIONS
# --------------------------------------------------

for feature in FEATURES:

    columns = [
        f"channel_{channel}_{feature}"
        for channel in CHANNELS
    ]

    values = df[columns].values.flatten()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Histogram
    axes[0].hist(
        values,
        bins=50,
        edgecolor="black",
        alpha=0.75
    )

    axes[0].set_title(f"Overall Distribution - {feature}")
    axes[0].set_xlabel(feature)
    axes[0].set_ylabel("Frequency")
    axes[0].grid(alpha=0.3)

    # Box plot
    axes[1].boxplot(
        values,
        vert=True,
        showfliers=True
    )

    axes[1].set_title(f"Overall Box Plot - {feature}")
    axes[1].set_ylabel(feature)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{feature}_distribution.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Saved:", output_path)


# --------------------------------------------------
# 5. CHANNEL-WISE FEATURE COMPARISON
# --------------------------------------------------

for feature in FEATURES:

    channel_data = []

    for channel in CHANNELS:

        column = f"channel_{channel}_{feature}"

        channel_data.append(
            df[column].dropna().values
        )

    plt.figure(figsize=(13, 6))

    plt.boxplot(
        channel_data,
        tick_labels=[f"Channel {i}" for i in CHANNELS],
        showfliers=True
    )

    plt.title(f"{feature} Distribution Across Channels")
    plt.xlabel("Sensor Channel")
    plt.ylabel(feature)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{feature}_channel_comparison.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Saved:", output_path)


# --------------------------------------------------
# 6. SUMMARY STATISTICS
# --------------------------------------------------

summary = []

for feature in FEATURES:

    columns = [
        f"channel_{channel}_{feature}"
        for channel in CHANNELS
    ]

    values = df[columns].values.flatten()

    summary.append({
        "Feature": feature,
        "Mean": values.mean(),
        "Median": pd.Series(values).median(),
        "Std": values.std(),
        "Minimum": values.min(),
        "Maximum": values.max(),
        "Q1": pd.Series(values).quantile(0.25),
        "Q3": pd.Series(values).quantile(0.75)
    })


summary_df = pd.DataFrame(summary)

summary_path = OUTPUT_DIR / "feature_distribution_summary.csv"

summary_df.to_csv(summary_path, index=False)


# --------------------------------------------------
# 7. DISPLAY SUMMARY
# --------------------------------------------------

print("\nFEATURE DISTRIBUTION SUMMARY")
print(summary_df.to_string(index=False))

print("\nDistribution analysis completed!")
print("All plots saved in:", OUTPUT_DIR)
