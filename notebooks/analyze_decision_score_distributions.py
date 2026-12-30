
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASELINE_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "predictions"
)

SET2_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "set2_cleaned"
    / "predictions"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "diagnostics"
    / "decision_score_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SENSOR_IDS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]

SCORE_COLUMN = "anomaly_score"

PERCENTILES = [1, 5, 25, 50, 75, 95, 99]


# ============================================================
# 3. HELPER FUNCTION
# ============================================================

def load_scores(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if SCORE_COLUMN not in df.columns:
        raise ValueError(
            f"{SCORE_COLUMN} missing from {file_path.name}"
        )

    scores = df[SCORE_COLUMN].dropna().to_numpy(dtype=float)

    if len(scores) == 0:
        raise ValueError(
            f"No valid scores in {file_path.name}"
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            f"Non-finite scores in {file_path.name}"
        )

    return scores


def calculate_statistics(scores):

    result = {
        "count": len(scores),
        "mean": np.mean(scores),
        "std": np.std(scores),
        "minimum": np.min(scores),
        "maximum": np.max(scores),
    }

    for percentile in PERCENTILES:
        result[f"p{percentile}"] = np.percentile(
            scores,
            percentile
        )

    return result


def calculate_histogram_overlap(baseline, set2, bins=50):

    # Use a common score range and identical bins.
    combined = np.concatenate([baseline, set2])

    bin_edges = np.linspace(
        combined.min(),
        combined.max(),
        bins + 1
    )

    baseline_density, _ = np.histogram(
        baseline,
        bins=bin_edges,
        density=True
    )

    set2_density, _ = np.histogram(
        set2,
        bins=bin_edges,
        density=True
    )

    bin_widths = np.diff(bin_edges)

    overlap = np.sum(
        np.minimum(baseline_density, set2_density)
        * bin_widths
    )

    return float(overlap)


# ============================================================
# 4. ANALYSE EACH SENSOR
# ============================================================

statistics_records = []
overlap_records = []

for sensor_id in SENSOR_IDS:

    print("\n" + "=" * 65)
    print(f"ANALYSING {sensor_id}")
    print("=" * 65)

    baseline_file = (
        BASELINE_DIR
        / f"{sensor_id}_baseline_predictions.csv"
    )

    set2_file = (
        SET2_DIR
        / f"{sensor_id}_cleaned_set2_predictions.csv"
    )

    baseline_scores = load_scores(baseline_file)
    set2_scores = load_scores(set2_file)

    # ----------------------------------------------
    # Calculate distribution statistics
    # ----------------------------------------------

    baseline_stats = calculate_statistics(
        baseline_scores
    )

    set2_stats = calculate_statistics(
        set2_scores
    )

    statistics_records.append({
        "sensor_id": sensor_id,
        "dataset": "Set1_Baseline",
        **baseline_stats
    })

    statistics_records.append({
        "sensor_id": sensor_id,
        "dataset": "Cleaned_Set2",
        **set2_stats
    })

    # ----------------------------------------------
    # Calculate histogram overlap
    # ----------------------------------------------

    overlap = calculate_histogram_overlap(
        baseline_scores,
        set2_scores
    )

    overlap_records.append({
        "sensor_id": sensor_id,
        "histogram_overlap": overlap
    })

    # ----------------------------------------------
    # Print results
    # ----------------------------------------------

    print(f"Set 1 baseline observations: {len(baseline_scores)}")
    print(f"Cleaned Set 2 observations: {len(set2_scores)}")

    print("\nSet 1 baseline statistics:")
    print(pd.Series(baseline_stats).to_string())

    print("\nCleaned Set 2 statistics:")
    print(pd.Series(set2_stats).to_string())

    print(f"\nHistogram overlap: {overlap:.4f}")

    # ----------------------------------------------
    # Plot score distributions
    # ----------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.hist(
        baseline_scores,
        bins=50,
        density=True,
        alpha=0.55,
        label="Set 1 Baseline"
    )

    plt.hist(
        set2_scores,
        bins=50,
        density=True,
        alpha=0.55,
        label="Cleaned Set 2"
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="Decision boundary (0)"
    )

    plt.xlabel("Anomaly Score")
    plt.ylabel("Density")
    plt.title(
        f"{sensor_id}: Set 1 Baseline vs Cleaned Set 2"
    )

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR
        / f"{sensor_id}_score_distribution.png"
    )

    plt.savefig(
        plot_path,
        dpi=300
    )

    plt.close()

    print(f"Plot saved: {plot_path.name}")


# ============================================================
# 5. SAVE STATISTICS
# ============================================================

statistics_df = pd.DataFrame(statistics_records)

statistics_file = (
    OUTPUT_DIR
    / "decision_score_statistics.csv"
)

statistics_df.to_csv(
    statistics_file,
    index=False
)

overlap_df = pd.DataFrame(overlap_records)

overlap_file = (
    OUTPUT_DIR
    / "decision_score_overlap.csv"
)

overlap_df.to_csv(
    overlap_file,
    index=False
)


# ============================================================
# 6. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("DECISION-SCORE DISTRIBUTION ANALYSIS COMPLETED")
print("=" * 65)

print("\nHistogram overlap:")
print(overlap_df.to_string(index=False))

print("\nStatistics saved to:")
print(statistics_file)

print("\nOverlap results saved to:")
print(overlap_file)

print("\nPlots saved in:")
print(OUTPUT_DIR)
