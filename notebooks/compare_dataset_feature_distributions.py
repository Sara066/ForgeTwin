
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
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

PLOT_DIR = OUTPUT_DIR / "plots"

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

DATASETS = [
    "Set 1 Baseline",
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
                f"Missing Set 1 file: {file_path}"
            )

        df = pd.read_csv(file_path)

        df["sensor_id"] = sensor_id
        df["dataset"] = "Set 1 Baseline"

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def load_set2():

    df = pd.read_csv(SET2_PATH)

    df["dataset"] = "Set 2"

    return df


def load_set3():

    df = pd.read_csv(SET3_PATH)

    df["dataset"] = "Set 3"

    return df


# ============================================================
# 3. COMBINE DATASETS
# ============================================================

def prepare_combined_data():

    print("\nLoading datasets...")

    set1 = load_set1_baseline()
    set2 = load_set2()
    set3 = load_set3()

    combined = pd.concat(
        [set1, set2, set3],
        ignore_index=True
    )

    required_columns = (
        ["sensor_id", "dataset"] + FEATURES
    )

    missing = [
        col for col in required_columns
        if col not in combined.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    for feature in FEATURES:
        combined[feature] = pd.to_numeric(
            combined[feature],
            errors="coerce"
        )

    combined = combined.dropna(
        subset=["sensor_id", "dataset"] + FEATURES
    )

    combined = combined[
        combined["sensor_id"].isin(SENSORS)
    ].copy()

    print("\nDataset row counts:")

    print(
        combined.groupby(
            ["dataset", "sensor_id"]
        ).size().to_string()
    )

    return combined


# ============================================================
# 4. GENERATE DESCRIPTIVE STATISTICS
# ============================================================

def generate_statistics(combined):

    rows = []

    for dataset in DATASETS:

        for sensor_id in SENSORS:

            subset = combined[
                (combined["dataset"] == dataset)
                & (combined["sensor_id"] == sensor_id)
            ]

            for feature in FEATURES:

                values = subset[feature]

                rows.append({
                    "dataset": dataset,
                    "sensor_id": sensor_id,
                    "feature": feature,
                    "count": values.count(),
                    "mean": values.mean(),
                    "std": values.std(),
                    "median": values.median(),
                    "q1": values.quantile(0.25),
                    "q3": values.quantile(0.75),
                    "iqr": (
                        values.quantile(0.75)
                        - values.quantile(0.25)
                    ),
                    "min": values.min(),
                    "max": values.max()
                })

    stats = pd.DataFrame(rows)

    output_path = OUTPUT_DIR / "distribution_statistics.csv"

    stats.to_csv(output_path, index=False)

    print("\nSaved statistics:")
    print(output_path)

    return stats


# ============================================================
# 5. PLOT FEATURE DISTRIBUTIONS
# ============================================================

def plot_feature_distributions(combined):

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for feature in FEATURES:

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(15, 10)
        )

        axes = axes.flatten()

        for index, sensor_id in enumerate(SENSORS):

            ax = axes[index]

            plot_data = []

            for dataset in DATASETS:

                values = combined.loc[
                    (combined["dataset"] == dataset)
                    & (combined["sensor_id"] == sensor_id),
                    feature
                ].dropna()

                plot_data.append(values)

            ax.boxplot(
                plot_data,
                tick_labels=[
                    "Set 1\nBaseline",
                    "Set 2",
                    "Set 3"
                ],
                showfliers=False
            )

            ax.set_title(sensor_id)
            ax.set_ylabel(feature)
            ax.grid(
                axis="y",
                linestyle="--",
                alpha=0.5
            )

        fig.suptitle(
            f"{feature.upper()} Distribution Across Datasets",
            fontsize=15
        )

        plt.tight_layout()

        output_path = (
            PLOT_DIR
            / f"{feature}_distribution_comparison.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved plot: {output_path}")


# ============================================================
# 6. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    combined = prepare_combined_data()

    stats = generate_statistics(combined)

    plot_feature_distributions(combined)

    print("\n" + "=" * 60)
    print("DISTRIBUTION ANALYSIS COMPLETED")
    print("=" * 60)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nFeature statistics preview:")

    print(
        stats[
            [
                "dataset",
                "sensor_id",
                "feature",
                "mean",
                "median",
                "std",
                "iqr"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
