
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, wasserstein_distance


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SET1_BASELINE_DIR = (
    PROJECT_ROOT
    / "data/processed/ml_sensor_agnostic/baseline"
)

SET2_PATH = (
    PROJECT_ROOT
    / "data/processed/ml_sensor_agnostic/set2_cleaned"
    / "ims_set2_cleaned_features.csv"
)

SET3_PATH = (
    PROJECT_ROOT
    / "data/processed/ims_set3_sensor_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/ml_sensor_agnostic"
    / "distribution_analysis"
)

SENSORS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1"
]

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]

COMPARISONS = [
    "Set 2",
    "Set 3"
]


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_set1_baseline():

    frames = []

    for sensor_id in SENSORS:

        file_path = (
            SET1_BASELINE_DIR
            / f"{sensor_id}_baseline.csv"
        )

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing file: {file_path}"
            )

        df = pd.read_csv(file_path)

        df["sensor_id"] = sensor_id

        frames.append(df)

    return pd.concat(
        frames,
        ignore_index=True
    )


def load_set2():

    if not SET2_PATH.exists():
        raise FileNotFoundError(SET2_PATH)

    return pd.read_csv(SET2_PATH)


def load_set3():

    if not SET3_PATH.exists():
        raise FileNotFoundError(SET3_PATH)

    return pd.read_csv(SET3_PATH)


# ============================================================
# 3. VALIDATE AND PREPARE DATA
# ============================================================

def prepare_data(df, dataset_name):

    required_columns = [
        "sensor_id"
    ] + FEATURES

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )

    df = df.copy()

    for feature in FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df = df.dropna(
        subset=required_columns
    )

    df = df[
        df["sensor_id"].isin(SENSORS)
    ]

    return df


# ============================================================
# 4. SAFE PERCENTAGE CHANGE
# ============================================================

def percentage_change(reference, comparison):

    if np.isclose(reference, 0):
        return np.nan

    return (
        (comparison - reference)
        / abs(reference)
    ) * 100


# ============================================================
# 5. CALCULATE DISTRIBUTION SHIFT METRICS
# ============================================================

def calculate_shift_metrics(
    reference_values,
    comparison_values
):

    reference_values = np.asarray(
        reference_values,
        dtype=float
    )

    comparison_values = np.asarray(
        comparison_values,
        dtype=float
    )

    reference_values = reference_values[
        np.isfinite(reference_values)
    ]

    comparison_values = comparison_values[
        np.isfinite(comparison_values)
    ]

    if len(reference_values) == 0:
        raise ValueError("Reference data is empty.")

    if len(comparison_values) == 0:
        raise ValueError("Comparison data is empty.")

    # Descriptive statistics
    reference_mean = np.mean(reference_values)
    comparison_mean = np.mean(comparison_values)

    reference_median = np.median(reference_values)
    comparison_median = np.median(comparison_values)

    reference_iqr = (
        np.percentile(reference_values, 75)
        - np.percentile(reference_values, 25)
    )

    comparison_iqr = (
        np.percentile(comparison_values, 75)
        - np.percentile(comparison_values, 25)
    )

    # Kolmogorov-Smirnov test
    ks_result = ks_2samp(
        reference_values,
        comparison_values,
        alternative="two-sided",
        method="auto"
    )

    # Wasserstein distance
    wasserstein = wasserstein_distance(
        reference_values,
        comparison_values
    )

    # Normalize Wasserstein distance using baseline IQR
    if reference_iqr > 0:
        normalized_wasserstein = (
            wasserstein / reference_iqr
        )
    else:
        normalized_wasserstein = np.nan

    return {

        "reference_count": len(reference_values),

        "comparison_count": len(comparison_values),

        "reference_mean": reference_mean,

        "comparison_mean": comparison_mean,

        "mean_change_percent": percentage_change(
            reference_mean,
            comparison_mean
        ),

        "reference_median": reference_median,

        "comparison_median": comparison_median,

        "median_change_percent": percentage_change(
            reference_median,
            comparison_median
        ),

        "reference_iqr": reference_iqr,

        "comparison_iqr": comparison_iqr,

        "iqr_change_percent": percentage_change(
            reference_iqr,
            comparison_iqr
        ),

        "ks_statistic": ks_result.statistic,

        "ks_p_value": ks_result.pvalue,

        "wasserstein_distance": wasserstein,

        "normalized_wasserstein": normalized_wasserstein
    }


# ============================================================
# 6. RUN ALL SENSOR AND FEATURE COMPARISONS
# ============================================================

def run_analysis(set1, set2, set3):

    dataset_map = {
        "Set 2": set2,
        "Set 3": set3
    }

    results = []

    for sensor_id in SENSORS:

        print(
            f"\nAnalyzing sensor: {sensor_id}"
        )

        reference_sensor = set1[
            set1["sensor_id"] == sensor_id
        ]

        for comparison_name in COMPARISONS:

            comparison_sensor = dataset_map[
                comparison_name
            ]

            comparison_sensor = comparison_sensor[
                comparison_sensor["sensor_id"]
                == sensor_id
            ]

            for feature in FEATURES:

                reference_values = (
                    reference_sensor[feature].values
                )

                comparison_values = (
                    comparison_sensor[feature].values
                )

                metrics = calculate_shift_metrics(
                    reference_values,
                    comparison_values
                )

                row = {
                    "sensor_id": sensor_id,
                    "feature": feature,
                    "comparison": comparison_name
                }

                row.update(metrics)

                results.append(row)

                print(
                    f"  {feature:<15} vs {comparison_name:<6} "
                    f"| KS={metrics['ks_statistic']:.4f} "
                    f"| W={metrics['wasserstein_distance']:.6f}"
                )

    return pd.DataFrame(results)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

def save_results(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / "distribution_shift_metrics.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\nSaved detailed results:")
    print(output_path)

    # Separate readable summary
    summary_columns = [
        "sensor_id",
        "feature",
        "comparison",
        "median_change_percent",
        "mean_change_percent",
        "ks_statistic",
        "wasserstein_distance",
        "normalized_wasserstein"
    ]

    summary = results[summary_columns].copy()

    summary_path = (
        OUTPUT_DIR
        / "distribution_shift_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\nSaved summary:")
    print(summary_path)

    print("\nSUMMARY:")
    print(
        summary.to_string(index=False)
    )


# ============================================================
# 8. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("DISTRIBUTION SHIFT ANALYSIS")
    print("=" * 65)

    print("\nLoading datasets...")

    set1 = load_set1_baseline()
    set2 = load_set2()
    set3 = load_set3()

    set1 = prepare_data(
        set1,
        "Set 1 Baseline"
    )

    set2 = prepare_data(
        set2,
        "Set 2"
    )

    set3 = prepare_data(
        set3,
        "Set 3"
    )

    print("\nLoaded recording counts:")

    for name, df in [
        ("Set 1 Baseline", set1),
        ("Set 2", set2),
        ("Set 3", set3)
    ]:

        print(f"\n{name}")

        print(
            df.groupby("sensor_id").size()
        )

    print("\nCalculating distribution shift...")

    results = run_analysis(
        set1,
        set2,
        set3
    )

    save_results(results)

    print("\n" + "=" * 65)
    print("DISTRIBUTION SHIFT ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
