
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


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
    / "correlation_analysis"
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

def load_set1():

    frames = []

    for sensor_id in SENSORS:

        file_path = (
            SET1_BASELINE_DIR
            / f"{sensor_id}_baseline.csv"
        )

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        df = pd.read_csv(file_path)

        df["sensor_id"] = sensor_id
        df["dataset"] = "Set 1 Baseline"

        frames.append(df)

    return pd.concat(
        frames,
        ignore_index=True
    )


def load_set2():

    df = pd.read_csv(SET2_PATH)
    df["dataset"] = "Set 2"

    return df


def load_set3():

    df = pd.read_csv(SET3_PATH)
    df["dataset"] = "Set 3"

    return df


# ============================================================
# 3. PREPARE DATA
# ============================================================

def prepare_data(df):

    required_columns = (
        ["sensor_id", "dataset"] + FEATURES
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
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
    ].copy()

    return df


# ============================================================
# 4. COMPUTE CORRELATION MATRICES
# ============================================================

def calculate_correlations(combined):

    pearson_results = []
    spearman_results = []

    for dataset in DATASETS:

        for sensor_id in SENSORS:

            subset = combined[
                (combined["dataset"] == dataset)
                & (combined["sensor_id"] == sensor_id)
            ]

            feature_data = subset[FEATURES]

            if len(feature_data) < 3:
                print(
                    f"Skipping {dataset}, {sensor_id}: "
                    "insufficient rows"
                )
                continue

            pearson = feature_data.corr(
                method="pearson"
            )

            spearman = feature_data.corr(
                method="spearman"
            )

            pearson_results.append({
                "dataset": dataset,
                "sensor_id": sensor_id,
                "matrix": pearson
            })

            spearman_results.append({
                "dataset": dataset,
                "sensor_id": sensor_id,
                "matrix": spearman
            })

    return pearson_results, spearman_results


# ============================================================
# 5. SAVE CORRELATION MATRICES AS CSV
# ============================================================

def save_correlation_csv(results, method):

    frames = []

    for result in results:

        matrix = result["matrix"]

        long_format = (
            matrix
            .rename_axis("feature_1")
            .reset_index()
            .melt(
                id_vars="feature_1",
                var_name="feature_2",
                value_name="correlation"
            )
        )

        long_format["dataset"] = result["dataset"]
        long_format["sensor_id"] = result["sensor_id"]
        long_format["method"] = method

        frames.append(long_format)

    output = pd.concat(
        frames,
        ignore_index=True
    )

    output_path = (
        OUTPUT_DIR
        / f"{method}_correlations.csv"
    )

    output.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")


# ============================================================
# 6. GENERATE HEATMAPS
# ============================================================

def generate_heatmaps(results, method):

    method_dir = PLOT_DIR / method

    method_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for result in results:

        matrix = result["matrix"]

        dataset = result["dataset"]
        sensor_id = result["sensor_id"]

        fig, ax = plt.subplots(
            figsize=(9, 7)
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5,
            ax=ax
        )

        ax.set_title(
            f"{method.title()} Correlation\n"
            f"{sensor_id} - {dataset}"
        )

        plt.tight_layout()

        output_path = (
            method_dir
            / f"{sensor_id}_{dataset.replace(' ', '_')}.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Saved heatmap: {output_path}")


# ============================================================
# 7. GENERATE FEATURE-PAIR SUMMARY
# ============================================================

def generate_pair_summary(results, method):

    rows = []

    for result in results:

        matrix = result["matrix"]

        for i in range(len(FEATURES)):

            for j in range(i + 1, len(FEATURES)):

                feature_1 = FEATURES[i]
                feature_2 = FEATURES[j]

                correlation = matrix.loc[
                    feature_1,
                    feature_2
                ]

                rows.append({
                    "dataset": result["dataset"],
                    "sensor_id": result["sensor_id"],
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "correlation": correlation,
                    "absolute_correlation": abs(correlation),
                    "method": method
                })

    summary = pd.DataFrame(rows)

    output_path = (
        OUTPUT_DIR
        / f"{method}_feature_pair_summary.csv"
    )

    summary.to_csv(
        output_path,
        index=False
    )

    return summary


# ============================================================
# 8. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("FEATURE CORRELATION ANALYSIS")
    print("=" * 65)

    print("\nLoading datasets...")

    set1 = load_set1()
    set2 = load_set2()
    set3 = load_set3()

    combined = pd.concat(
        [set1, set2, set3],
        ignore_index=True
    )

    combined = prepare_data(combined)

    print("\nRecording counts:")

    print(
        combined.groupby(
            ["dataset", "sensor_id"]
        ).size().to_string()
    )

    # Pearson
    print("\nCalculating Pearson correlations...")

    pearson_results, _ = calculate_correlations(
        combined
    )

    save_correlation_csv(
        pearson_results,
        "pearson"
    )

    generate_heatmaps(
        pearson_results,
        "pearson"
    )

    pearson_summary = generate_pair_summary(
        pearson_results,
        "pearson"
    )

    # Spearman
    print("\nCalculating Spearman correlations...")

    _, spearman_results = calculate_correlations(
        combined
    )

    save_correlation_csv(
        spearman_results,
        "spearman"
    )

    generate_heatmaps(
        spearman_results,
        "spearman"
    )

    spearman_summary = generate_pair_summary(
        spearman_results,
        "spearman"
    )

    print("\n" + "=" * 65)
    print("CORRELATION ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nPearson feature-pair summary:")
    print(
        pearson_summary.to_string(index=False)
    )

    print("\nSpearman feature-pair summary:")
    print(
        spearman_summary.to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
