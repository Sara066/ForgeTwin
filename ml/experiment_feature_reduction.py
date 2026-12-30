
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SET1_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ims_set1_sensor_features.csv"
)

SET2_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "set2_cleaned"
    / "ims_set2_cleaned_features.csv"
)

SET3_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ims_set3_sensor_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "feature_reduction_experiment"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "ml"
    / "saved_models"
    / "feature_reduction_experiment"
)

SENSORS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]

# Original five-feature configuration
FEATURES_5 = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

# Four-feature configuration: STD removed
FEATURES_4 = [
    "rms",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

FEATURE_CONFIGS = {
    "five_features": FEATURES_5,
    "four_features": FEATURES_4,
}

BASELINE_SIZE = 431

MODEL_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.05,
    "max_samples": "auto",
    "random_state": 42,
    "n_jobs": -1,
}


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_dataset(path, dataset_name):

    if not path.exists():
        raise FileNotFoundError(
            f"{dataset_name} dataset not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "timestamp",
        "sensor_id",
        *FEATURES_5,
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            f"{dataset_name} contains invalid timestamps."
        )

    if df[FEATURES_5].isna().any().any():
        raise ValueError(
            f"{dataset_name} contains missing feature values."
        )

    if not np.isfinite(
        df[FEATURES_5].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{dataset_name} contains non-finite feature values."
        )

    print(
        f"Loaded {dataset_name}: "
        f"{len(df):,} rows"
    )

    return df


# ============================================================
# PREPARE SENSOR-WISE DATA
# ============================================================

def get_sensor_data(df, sensor_id):

    sensor_df = (
        df[df["sensor_id"] == sensor_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if sensor_df.empty:
        raise ValueError(
            f"No data found for sensor {sensor_id}"
        )

    if sensor_df["timestamp"].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found for {sensor_id}"
        )

    return sensor_df


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(X_train, sensor_id, config_name):

    model = IsolationForest(**MODEL_PARAMS)

    model.fit(X_train)

    model_path = (
        MODEL_DIR
        / config_name
        / f"{sensor_id}.joblib"
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, model_path)

    print(
        f"  Saved {config_name} model: {model_path}"
    )

    return model


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    evaluation_df,
    feature_columns,
    sensor_id,
    config_name,
    dataset_name,
):

    X_eval = evaluation_df[feature_columns]

    predictions = model.predict(X_eval)

    scores = -model.decision_function(X_eval)

    # Convert sklearn output:
    # -1 = anomaly
    #  1 = normal
    is_anomaly = (predictions == -1).astype(int)

    result_df = pd.DataFrame({
        "timestamp": evaluation_df["timestamp"].values,
        "sensor_id": sensor_id,
        "dataset": dataset_name,
        "model_configuration": config_name,
        "is_anomaly": is_anomaly,
        "anomaly_score": scores,
    })

    total = len(result_df)
    anomaly_count = int(is_anomaly.sum())
    normal_count = total - anomaly_count

    summary = {
        "dataset": dataset_name,
        "sensor_id": sensor_id,
        "model_configuration": config_name,
        "feature_count": len(feature_columns),
        "total_recordings": total,
        "normal_recordings": normal_count,
        "anomalous_recordings": anomaly_count,
        "anomaly_rate_percent": (
            anomaly_count / total * 100
        ),
        "mean_anomaly_score": float(np.mean(scores)),
        "median_anomaly_score": float(np.median(scores)),
    }

    output_path = (
        OUTPUT_DIR
        / "predictions"
        / config_name
        / dataset_name
        / f"{sensor_id}.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result_df.to_csv(
        output_path,
        index=False
    )

    return summary


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 65)
    print("FEATURE REDUCTION EXPERIMENT")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load all datasets
    set1 = load_dataset(SET1_PATH, "Set1")
    set2 = load_dataset(SET2_PATH, "Set2")
    set3 = load_dataset(SET3_PATH, "Set3")

    # Set 1 baseline and two unseen holdouts.
    # These are one-based recording ranges:
    # Baseline: 1-431
    # Holdout 1: 648-1078
    # Holdout 2: 1079-1509

    set1_holdout_1 = {}
    set1_holdout_2 = {}

    for sensor_id in SENSORS:

        sensor_df = get_sensor_data(
            set1,
            sensor_id
        )

        if len(sensor_df) < 1509:
            raise ValueError(
                f"{sensor_id} has only {len(sensor_df)} "
                "Set 1 recordings; expected at least 1509."
            )

        set1_holdout_1[sensor_id] = (
            sensor_df.iloc[647:1078].copy()
        )

        set1_holdout_2[sensor_id] = (
            sensor_df.iloc[1078:1509].copy()
        )

    set1_baseline = {
        sensor_id: get_sensor_data(
            set1,
            sensor_id
        ).iloc[:BASELINE_SIZE].copy()
        for sensor_id in SENSORS
    }

    set2_sensor_data = {
        sensor_id: get_sensor_data(set2, sensor_id)
        for sensor_id in SENSORS
    }

    set3_sensor_data = {
        sensor_id: get_sensor_data(set3, sensor_id)
        for sensor_id in SENSORS
    }

    print("\nBaseline sizes:")

    for sensor_id in SENSORS:
        print(
            f"{sensor_id}: "
            f"{len(set1_baseline[sensor_id])}"
        )

    # Store experiment results
    all_results = []

    # Train and evaluate independently per sensor
    for sensor_id in SENSORS:

        print("\n" + "=" * 65)
        print(f"PROCESSING {sensor_id}")
        print("=" * 65)

        baseline_df = set1_baseline[sensor_id]

        for config_name, feature_columns in FEATURE_CONFIGS.items():

            print(f"\nConfiguration: {config_name}")
            print(f"Features: {feature_columns}")

            X_train = baseline_df[feature_columns]

            # Train on exactly the same baseline
            model = train_model(
                X_train,
                sensor_id,
                config_name
            )

            evaluation_sets = {
                "Set1_Holdout_1": (
                    set1_holdout_1[sensor_id]
                ),
                "Set1_Holdout_2": (
                    set1_holdout_2[sensor_id]
                ),
                "Set2": (
                    set2_sensor_data[sensor_id]
                ),
                "Set3": (
                    set3_sensor_data[sensor_id]
                ),
            }

            for dataset_name, evaluation_df in evaluation_sets.items():

                summary = evaluate_model(
                    model=model,
                    evaluation_df=evaluation_df,
                    feature_columns=feature_columns,
                    sensor_id=sensor_id,
                    config_name=config_name,
                    dataset_name=dataset_name,
                )

                all_results.append(summary)

                print(
                    f"  {dataset_name}: "
                    f"Anomaly rate = "
                    f"{summary['anomaly_rate_percent']:.2f}%"
                )

    # Save combined results
    results_df = pd.DataFrame(all_results)

    summary_path = (
        OUTPUT_DIR
        / "feature_reduction_summary.csv"
    )

    results_df.to_csv(
        summary_path,
        index=False
    )

    # Create side-by-side comparison
    comparison = results_df.pivot_table(
        index=["dataset", "sensor_id"],
        columns="model_configuration",
        values="anomaly_rate_percent"
    ).reset_index()

    comparison["difference_percentage_points"] = (
        comparison["four_features"]
        - comparison["five_features"]
    )

    comparison_path = (
        OUTPUT_DIR
        / "feature_reduction_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nAnomaly-rate comparison:")
    print(
        comparison.to_string(index=False)
    )

    print(f"\nFull summary saved: {summary_path}")
    print(f"Comparison saved: {comparison_path}")
    print(f"Predictions saved under: {OUTPUT_DIR / 'predictions'}")
    print(f"Models saved under: {MODEL_DIR}")


if __name__ == "__main__":
    main()
