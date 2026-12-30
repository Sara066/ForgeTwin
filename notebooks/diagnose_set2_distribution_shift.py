
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASELINE_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "baseline"
)

SET2_FILE = (
    ROOT
    / "data"
    / "processed"
    / "ims_set2_sensor_features.csv"
)

MODEL_DIR = (
    ROOT
    / "ml"
    / "saved_models"
    / "isolation_forest_sensor_wise"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "set2_predictions"
)

SENSOR_IDS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]

FEATURE_COLUMNS = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]


def describe_features(data, dataset_name, sensor_id):

    rows = []

    for feature in FEATURE_COLUMNS:

        values = data[feature]

        rows.append({
            "dataset": dataset_name,
            "sensor_id": sensor_id,
            "feature": feature,
            "mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "median": values.median(),
            "max": values.max(),
            "q25": values.quantile(0.25),
            "q75": values.quantile(0.75),
        })

    return rows


def main():

    set2 = pd.read_csv(SET2_FILE)

    all_statistics = []
    score_statistics = []

    for sensor_id in SENSOR_IDS:

        print("\n" + "=" * 65)
        print(f"ANALYSING {sensor_id}")
        print("=" * 65)

        baseline_file = (
            BASELINE_DIR
            / f"{sensor_id}_baseline.csv"
        )

        baseline = pd.read_csv(baseline_file)

        set2_sensor = set2[
            set2["sensor_id"] == sensor_id
        ].copy()

        model = joblib.load(
            MODEL_DIR / f"{sensor_id}.joblib"
        )

        # Feature distribution comparison.
        all_statistics.extend(
            describe_features(
                baseline,
                "Set1_Baseline",
                sensor_id,
            )
        )

        all_statistics.extend(
            describe_features(
                set2_sensor,
                "Set2",
                sensor_id,
            )
        )

        # Calculate anomaly scores using the same frozen model.
        baseline_scores = -model.decision_function(
            baseline[FEATURE_COLUMNS]
        )

        set2_scores = -model.decision_function(
            set2_sensor[FEATURE_COLUMNS]
        )

        for dataset_name, scores in [
            ("Set1_Baseline", baseline_scores),
            ("Set2", set2_scores),
        ]:

            score_statistics.append({
                "sensor_id": sensor_id,
                "dataset": dataset_name,
                "mean_score": np.mean(scores),
                "median_score": np.median(scores),
                "min_score": np.min(scores),
                "max_score": np.max(scores),
                "anomaly_rate_percent": (
                    np.mean(scores > 0) * 100
                ),
            })

        print("\nFeature comparison:")
        sensor_stats = pd.DataFrame(
            all_statistics
        )

        print(
            sensor_stats[
                sensor_stats["sensor_id"] == sensor_id
            ].to_string(index=False)
        )

        print("\nAnomaly score comparison:")
        print(
            f"Set 1 baseline mean score: "
            f"{np.mean(baseline_scores):.6f}"
        )

        print(
            f"Set 2 mean score: "
            f"{np.mean(set2_scores):.6f}"
        )

        print(
            f"Set 1 baseline anomaly rate: "
            f"{np.mean(baseline_scores > 0) * 100:.2f}%"
        )

        print(
            f"Set 2 anomaly rate: "
            f"{np.mean(set2_scores > 0) * 100:.2f}%"
        )

    # Save diagnostic results.
    feature_df = pd.DataFrame(all_statistics)
    score_df = pd.DataFrame(score_statistics)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_output = (
        OUTPUT_DIR / "set2_feature_distribution_comparison.csv"
    )

    score_output = (
        OUTPUT_DIR / "set2_score_distribution_comparison.csv"
    )

    feature_df.to_csv(feature_output, index=False)
    score_df.to_csv(score_output, index=False)

    print("\n" + "=" * 65)
    print("ANOMALY SCORE SUMMARY")
    print("=" * 65)

    print(score_df.to_string(index=False))

    print("\nSaved feature comparison:", feature_output)
    print("Saved score comparison:", score_output)

    print("\nDistribution shift diagnosis completed!")


if __name__ == "__main__":
    main()
