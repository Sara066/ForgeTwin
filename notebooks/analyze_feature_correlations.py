
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ml"
OUTPUT_DIR = INPUT_DIR / "correlation_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BEARINGS = [
    "bearing_1",
    "bearing_2",
    "bearing_3",
    "bearing_4",
]

FEATURES = [
    "rms_X",
    "rms_Y",
    "std_X",
    "std_Y",
    "kurtosis_X",
    "kurtosis_Y",
    "crest_factor_X",
    "crest_factor_Y",
    "peak_to_peak_X",
    "peak_to_peak_Y",
]


# --------------------------------------------------
# ANALYZE EACH BEARING
# --------------------------------------------------

all_correlations = {}

for bearing in BEARINGS:

    print(f"\nAnalyzing {bearing}...")

    file_path = INPUT_DIR / f"{bearing}_features.csv"

    df = pd.read_csv(file_path)

    feature_df = df[FEATURES]

    # Calculate Pearson correlation
    correlation_matrix = feature_df.corr(method="pearson")

    all_correlations[bearing] = correlation_matrix

    # Save correlation matrix
    correlation_matrix.to_csv(
        OUTPUT_DIR / f"{bearing}_correlation.csv"
    )

    # Generate heatmap
    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5
    )

    plt.title(f"Feature Correlation - {bearing.replace('_', ' ').title()}")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{bearing}_correlation.png",
        dpi=300
    )

    plt.close()

    # Find highly correlated feature pairs
    high_corr_pairs = []

    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):

            value = correlation_matrix.iloc[i, j]

            if abs(value) >= 0.85:
                high_corr_pairs.append(
                    (FEATURES[i], FEATURES[j], value)
                )

    print("Highly correlated feature pairs (|r| >= 0.85):")

    if high_corr_pairs:
        for feature1, feature2, value in high_corr_pairs:
            print(
                f"  {feature1} <-> {feature2}: {value:.3f}"
            )
    else:
        print("  None found.")


# --------------------------------------------------
# SAVE COMBINED SUMMARY
# --------------------------------------------------

summary_rows = []

for bearing, matrix in all_correlations.items():

    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):

            summary_rows.append({
                "bearing": bearing,
                "feature_1": FEATURES[i],
                "feature_2": FEATURES[j],
                "correlation": matrix.iloc[i, j]
            })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "all_bearings_correlation_summary.csv",
    index=False
)


print("\n" + "=" * 55)
print("CORRELATION ANALYSIS COMPLETED")
print("=" * 55)

print(f"\nOutput directory: {OUTPUT_DIR}")

print("\nGenerated files:")
print("- Four bearing-specific correlation CSV files")
print("- Four bearing-specific heatmaps")
print("- all_bearings_correlation_summary.csv")
