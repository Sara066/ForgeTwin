
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "data/processed/ml_sensor_agnostic/dc_correction"
)

OUTPUT_DIR = DATA_DIR / "feature_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["B1_S1", "B2_S1", "B3_S1", "B4_S1"]

FIVE_FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

FOUR_FEATURES = [
    "rms",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

BASELINE_SIZE = 431


def train_and_evaluate(X_train, X_test):

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        max_samples="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_scores = -model.decision_function(X_train)
    test_scores = -model.decision_function(X_test)

    return {
        "baseline_anomaly_rate": np.mean(
            train_predictions == -1
        ) * 100,

        "set2_anomaly_rate": np.mean(
            test_predictions == -1
        ) * 100,

        "baseline_mean_score": np.mean(train_scores),
        "set2_mean_score": np.mean(test_scores),

        "set2_median_score": np.median(test_scores),
    }


def main():

    set1 = pd.read_csv(
        DATA_DIR / "set1_dc_corrected_features.csv"
    )

    set2 = pd.read_csv(
        DATA_DIR / "set2_dc_corrected_features.csv"
    )

    results = []

    for sensor_id in SENSORS:

        print("\n" + "=" * 65)
        print(f"FEATURE COMPARISON: {sensor_id}")
        print("=" * 65)

        train_data = (
            set1[set1["sensor_id"] == sensor_id]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        test_data = (
            set2[set2["sensor_id"] == sensor_id]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        baseline = train_data.iloc[:BASELINE_SIZE]

        for model_name, features in [
            ("Five_features", FIVE_FEATURES),
            ("Four_features", FOUR_FEATURES),
        ]:

            metrics = train_and_evaluate(
                baseline[features],
                test_data[features]
            )

            results.append({
                "sensor_id": sensor_id,
                "model": model_name,
                **metrics
            })

            print(f"\n{model_name}")
            print(
                f"Baseline anomaly rate: "
                f"{metrics['baseline_anomaly_rate']:.2f}%"
            )
            print(
                f"Set 2 anomaly rate: "
                f"{metrics['set2_anomaly_rate']:.2f}%"
            )
            print(
                f"Set 2 mean anomaly score: "
                f"{metrics['set2_mean_score']:.6f}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "four_vs_five_feature_results.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(
        results_df[
            [
                "sensor_id",
                "model",
                "baseline_anomaly_rate",
                "set2_anomaly_rate",
                "set2_mean_score",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
