
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ml"

OUTPUT_DIR = INPUT_DIR / "isolation_forest"

PLOT_DIR = OUTPUT_DIR / "baseline_plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BEARINGS = [
    "bearing_1",
    "bearing_2",
    "bearing_3",
    "bearing_4"
]

# First recording session contains 156 recordings
BASELINE_SIZE = 156

# All 10 features are retained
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
    "peak_to_peak_Y"
]


# --------------------------------------------------
# PREPARE EACH BEARING
# --------------------------------------------------

summary = []

for bearing in BEARINGS:

    print("\n" + "=" * 60)
    print(f"PROCESSING {bearing.upper()}")
    print("=" * 60)

    input_file = INPUT_DIR / f"{bearing}_features.csv"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_file}"
        )

    df = pd.read_csv(input_file)

    # Check required columns
    required_columns = ["timestamp"] + FEATURES

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{bearing}: Missing columns: {missing_columns}"
        )

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise"
    )

    # Sort chronologically
    df = df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # Check duplicate timestamps
    if df["timestamp"].duplicated().any():
        raise ValueError(
            f"{bearing}: Duplicate timestamps found."
        )

    # Convert features to numeric
    df[FEATURES] = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Check missing and infinite values
    feature_values = df[FEATURES].to_numpy(dtype=float)

    if not np.isfinite(feature_values).all():
        raise ValueError(
            f"{bearing}: Missing or infinite feature values found."
        )

    # Check baseline size
    total_records = len(df)

    if total_records <= BASELINE_SIZE:
        raise ValueError(
            f"{bearing}: Not enough recordings for the selected split."
        )

    # --------------------------------------------------
    # CHRONOLOGICAL SPLIT
    # --------------------------------------------------

    baseline_df = df.iloc[:BASELINE_SIZE].copy()

    evaluation_df = df.iloc[BASELINE_SIZE:].copy()

    # Keep timestamp and all 10 features
    baseline_df = baseline_df[required_columns]

    evaluation_df = evaluation_df[required_columns]

    # --------------------------------------------------
    # SAVE DATASETS
    # --------------------------------------------------

    baseline_path = (
        OUTPUT_DIR / f"{bearing}_baseline.csv"
    )

    evaluation_path = (
        OUTPUT_DIR / f"{bearing}_evaluation.csv"
    )

    baseline_df.to_csv(
        baseline_path,
        index=False
    )

    evaluation_df.to_csv(
        evaluation_path,
        index=False
    )

    # --------------------------------------------------
    # GENERATE BASELINE FEATURE TREND PLOTS
    # --------------------------------------------------

    fig, axes = plt.subplots(
        5,
        2,
        figsize=(15, 16)
    )

    axes = axes.flatten()

    for i, feature in enumerate(FEATURES):

        axes[i].plot(
            baseline_df["timestamp"],
            baseline_df[feature],
            linewidth=0.8
        )

        axes[i].set_title(feature)
        axes[i].set_xlabel("Timestamp")
        axes[i].set_ylabel("Feature value")
        axes[i].grid(alpha=0.3)

    fig.suptitle(
        f"{bearing.replace('_', ' ').title()} - Baseline Feature Trends",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / f"{bearing}_baseline_trends.png",
        dpi=200
    )

    plt.close(fig)

    # --------------------------------------------------
    # BASELINE STATISTICS
    # --------------------------------------------------

    print("\nBaseline feature statistics:")

    for feature in FEATURES:

        series = baseline_df[feature]

        print(
            f"{feature}: "
            f"mean={series.mean():.5f}, "
            f"median={series.median():.5f}, "
            f"std={series.std():.5f}, "
            f"min={series.min():.5f}, "
            f"max={series.max():.5f}"
        )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    summary.append({

        "bearing": bearing,

        "total_records": total_records,

        "baseline_records": len(baseline_df),

        "evaluation_records": len(evaluation_df),

        "number_of_features": len(FEATURES),

        "baseline_start": baseline_df["timestamp"].iloc[0],

        "baseline_end": baseline_df["timestamp"].iloc[-1],

        "evaluation_start": evaluation_df["timestamp"].iloc[0],

        "evaluation_end": evaluation_df["timestamp"].iloc[-1]

    })

    print("\nDataset split:")
    print(f"Total recordings: {total_records}")
    print(f"Baseline recordings: {len(baseline_df)}")
    print(f"Evaluation recordings: {len(evaluation_df)}")


# --------------------------------------------------
# SAVE FINAL SUMMARY
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_path = OUTPUT_DIR / "split_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 60)
print("ISOLATION FOREST DATA PREPARATION COMPLETED")
print("=" * 60)

print("\nSplit summary:")

print(
    summary_df.to_string(index=False)
)

print(f"\nOutput directory: {OUTPUT_DIR}")

print(f"Baseline plots directory: {PLOT_DIR}")

print("\nGenerated files:")

for bearing in BEARINGS:

    print(f"- {bearing}_baseline.csv")
    print(f"- {bearing}_evaluation.csv")
    print(f"- {bearing}_baseline_trends.png")

print("- split_summary.csv")
