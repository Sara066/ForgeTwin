
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wasserstein_distance


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILES = {
    "set1": ROOT / "data/processed/ims_set1_sensor_features.csv",
    "set2": ROOT / "data/processed/ml_sensor_agnostic/set2_cleaned/ims_set2_cleaned_features.csv",
    "set3": ROOT / "data/processed/ims_set3_sensor_features.csv",
}

CALIBRATION_FILE = (
    ROOT
    / "data/processed/ml_sensor_agnostic/final_calibrated_pipeline"
    / "normalisation_calibration.csv"
)

OUTPUT_DIR = (
    ROOT / "data/processed/model_diagnostics/normalized_distributions"
)

PLOT_DIR = OUTPUT_DIR / "plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

DATASETS = ["set1", "set2", "set3"]

# Compare corresponding first sensors in each bearing.
COMPARISON_SENSORS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]


# ============================================================
# LOAD CALIBRATION
# ============================================================

def load_calibration():

    calibration = pd.read_csv(CALIBRATION_FILE)

    required = {
        "dataset",
        "sensor_id",
        "feature",
        "baseline_rows",
        "median",
        "final_scale",
    }

    missing = required - set(calibration.columns)

    if missing:
        raise ValueError(
            f"Calibration file missing columns: {missing}"
        )

    calibration["dataset"] = (
        calibration["dataset"].str.lower()
    )

    calibration["baseline_rows"] = pd.to_numeric(
        calibration["baseline_rows"],
        errors="raise",
    ).astype(int)

    if (calibration["baseline_rows"] <= 0).any():
        raise ValueError("Invalid baseline_rows values.")

    if (calibration["final_scale"] <= 0).any():
        raise ValueError("Invalid normalization scale.")

    if calibration.duplicated(
        ["dataset", "sensor_id", "feature"]
    ).any():
        raise ValueError("Duplicate calibration entries.")

    # Every feature for a sensor must use the same baseline size.
    counts = calibration.groupby(
        ["dataset", "sensor_id"]
    )["baseline_rows"].nunique()

    if (counts != 1).any():
        raise ValueError(
            "Inconsistent baseline_rows across features."
        )

    return calibration


# ============================================================
# LOAD FEATURES AND APPLY EXISTING NORMALIZATION
# ============================================================

def load_and_normalize(calibration):

    all_data = []

    for dataset in DATASETS:

        path = DATA_FILES[dataset]

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = [
            "timestamp",
            "filename",
            "sensor_id",
            *FEATURES,
        ]

        missing = set(required) - set(df.columns)

        if missing:
            raise ValueError(
                f"{dataset} missing columns: {missing}"
            )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="raise",
        )

        df["dataset"] = dataset

        # Process each sensor independently.
        for sensor_id, group in df.groupby("sensor_id"):

            group = group.copy()

            group = group.sort_values(
                ["timestamp", "filename"]
            ).reset_index(drop=True)

            sensor_cal = calibration[
                (calibration["dataset"] == dataset)
                & (calibration["sensor_id"] == sensor_id)
            ]

            if set(sensor_cal["feature"]) != set(FEATURES):
                raise ValueError(
                    f"Calibration incomplete for "
                    f"{dataset}/{sensor_id}"
                )

            baseline_values = (
                sensor_cal.set_index("feature")[
                    "baseline_rows"
                ]
            )

            baseline_counts = baseline_values.unique()

            if len(baseline_counts) != 1:
                raise ValueError(
                    f"Inconsistent baseline size for "
                    f"{dataset}/{sensor_id}"
                )

            baseline_n = int(baseline_counts[0])

            if baseline_n >= len(group):
                raise ValueError(
                    f"Baseline size exceeds available rows for "
                    f"{dataset}/{sensor_id}"
                )

            group["phase"] = "evaluation"
            group.loc[:baseline_n - 1, "phase"] = "baseline"

            sensor_cal = sensor_cal.set_index("feature")

            for feature in FEATURES:

                median = float(
                    sensor_cal.loc[feature, "median"]
                )

                scale = float(
                    sensor_cal.loc[feature, "final_scale"]
                )

                group[f"normalized_{feature}"] = (
                    group[feature] - median
                ) / scale

            all_data.append(group)

            print(
                f"{dataset.upper()} {sensor_id}: "
                f"{len(group)} rows, "
                f"{baseline_n} baseline, "
                f"{len(group) - baseline_n} evaluation"
            )

    result = pd.concat(
        all_data,
        ignore_index=True,
    )

    normalized_columns = [
        f"normalized_{feature}"
        for feature in FEATURES
    ]

    if not np.isfinite(
        result[normalized_columns].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite normalized feature values found."
        )

    return result


# ============================================================
# SUMMARY STATISTICS
# ============================================================

def create_summary(df):

    rows = []

    for (dataset, sensor, phase), group in df.groupby(
        ["dataset", "sensor_id", "phase"]
    ):

        for feature in FEATURES:

            col = f"normalized_{feature}"
            values = group[col].dropna().to_numpy()

            rows.append({
                "dataset": dataset,
                "sensor_id": sensor,
                "phase": phase,
                "feature": feature,
                "n": len(values),
                "mean": np.mean(values),
                "std": np.std(values),
                "median": np.median(values),
                "q01": np.quantile(values, 0.01),
                "q25": np.quantile(values, 0.25),
                "q75": np.quantile(values, 0.75),
                "q99": np.quantile(values, 0.99),
            })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUTPUT_DIR / "normalized_feature_summary.csv",
        index=False,
    )

    return summary


# ============================================================
# COMPARE BASELINE DISTRIBUTIONS
# ============================================================

def compare_baselines(df):

    rows = []

    # The pooled Set 1 baseline is the reference distribution
    # used to understand the pooled model's training inputs.
    for feature in FEATURES:

        col = f"normalized_{feature}"

        reference = df[
            (df["dataset"] == "set1")
            & (df["phase"] == "baseline")
        ][col].dropna().to_numpy()

        lower = np.quantile(reference, 0.01)
        upper = np.quantile(reference, 0.99)

        for dataset in DATASETS:

            for sensor in sorted(
                df[df["dataset"] == dataset]["sensor_id"].unique()
            ):

                values = df[
                    (df["dataset"] == dataset)
                    & (df["sensor_id"] == sensor)
                    & (df["phase"] == "baseline")
                ][col].dropna().to_numpy()

                rows.append({
                    "reference": "pooled_set1_baseline",
                    "dataset": dataset,
                    "sensor_id": sensor,
                    "feature": feature,
                    "n": len(values),
                    "wasserstein_distance": (
                        wasserstein_distance(reference, values)
                    ),
                    "set1_reference_p01": lower,
                    "set1_reference_p99": upper,
                    "pct_outside_set1_reference_range": (
                        np.mean(
                            (values < lower) | (values > upper)
                        ) * 100
                    ),
                })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        OUTPUT_DIR / "baseline_distribution_comparison.csv",
        index=False,
    )

    return comparison


# ============================================================
# PLOT 1: POOLED BASELINE DISTRIBUTIONS
# ============================================================

def plot_pooled_baselines(df):

    for feature in FEATURES:

        col = f"normalized_{feature}"

        plt.figure(figsize=(10, 6))

        for dataset in DATASETS:

            values = df[
                (df["dataset"] == dataset)
                & (df["phase"] == "baseline")
            ][col].to_numpy()

            plt.hist(
                values,
                bins=60,
                density=True,
                alpha=0.4,
                label=dataset.upper(),
            )

        plt.title(
            f"Pooled normalized baseline distribution: {feature}"
        )
        plt.xlabel("Normalized feature value")
        plt.ylabel("Density")
        plt.legend()
        plt.grid(alpha=0.2)
        plt.tight_layout()

        plt.savefig(
            PLOT_DIR / f"pooled_baseline_{feature}.png",
            dpi=150,
        )

        plt.close()


# ============================================================
# PLOT 2: PER-BEARING BASELINE AND EVALUATION
# ============================================================

def plot_sensor_distributions(df):

    for feature in FEATURES:

        col = f"normalized_{feature}"

        fig, axes = plt.subplots(
            2, 2,
            figsize=(15, 10),
        )

        axes = axes.flatten()

        for ax, sensor in zip(
            axes,
            COMPARISON_SENSORS,
        ):

            plot_values = []
            labels = []

            for dataset in DATASETS:

                for phase in ["baseline", "evaluation"]:

                    values = df[
                        (df["dataset"] == dataset)
                        & (df["sensor_id"] == sensor)
                        & (df["phase"] == phase)
                    ][col].dropna().to_numpy()

                    if len(values) == 0:
                        continue

                    plot_values.append(values)

                    labels.append(
                        f"{dataset.upper()}\n{phase}"
                    )

            ax.boxplot(
                plot_values,
                tick_labels=labels,
                showfliers=False,
            )

            ax.axhline(
                0,
                linestyle="--",
                linewidth=1,
            )

            ax.set_title(sensor)
            ax.set_ylabel("Normalized value")
            ax.tick_params(
                axis="x",
                labelrotation=30,
            )
            ax.grid(axis="y", alpha=0.2)

        fig.suptitle(
            f"Normalized {feature}: baseline vs evaluation",
            fontsize=14,
        )

        fig.tight_layout()

        fig.savefig(
            PLOT_DIR / f"sensor_comparison_{feature}.png",
            dpi=150,
        )

        plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nNORMALIZED DISTRIBUTION ANALYSIS")
    print("=" * 65)

    calibration = load_calibration()

    print("\nLoading features and applying existing calibration...")

    df = load_and_normalize(calibration)

    print(f"\nTotal rows: {len(df)}")

    print("\nRows by dataset and phase:")
    print(
        df.groupby(["dataset", "phase"])
        .size()
        .to_string()
    )

    print("\nGenerating normalized feature summaries...")

    summary = create_summary(df)

    comparison = compare_baselines(df)

    print("\nGenerating distribution plots...")

    plot_pooled_baselines(df)
    plot_sensor_distributions(df)

    print("\n" + "=" * 75)
    print("BASELINE DISTRIBUTION DISTANCES")
    print("=" * 75)

    for feature in FEATURES:

        print(f"\nFEATURE: {feature.upper()}")

        subset = comparison[
            (comparison["feature"] == feature)
            & (comparison["dataset"].isin(["set2", "set3"]))
        ]

        print(
            subset[
                [
                    "dataset",
                    "sensor_id",
                    "wasserstein_distance",
                    "pct_outside_set1_reference_range",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Plots directory: {PLOT_DIR}")


if __name__ == "__main__":
    main()
