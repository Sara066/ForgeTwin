
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SET1_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ims_set1_sensor_features.csv"
)

SET2_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ml_sensor_agnostic" / "set2_cleaned"
    / "ims_set2_cleaned_features.csv"
)

SET3_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ims_set3_sensor_features.csv"
)

MODEL_DIR = (
    PROJECT_ROOT / "ml" / "saved_models"
    / "feature_reduction_experiment"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "ml_sensor_agnostic"
    / "feature_reduction_experiment"
    / "agreement_analysis"
)

SENSORS = ["B1_S1", "B2_S1", "B3_S1", "B4_S1"]

FEATURES_5 = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

FEATURES_4 = [
    "rms",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

BASELINE_SIZE = 431

CONFIGURATIONS = {
    "five_features": FEATURES_5,
    "four_features": FEATURES_4,
}


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(path, name):

    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    df = pd.read_csv(path)

    required = ["timestamp", "sensor_id", *FEATURES_5]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError(f"{name} has invalid timestamps.")

    if df.duplicated(["sensor_id", "timestamp"]).any():
        raise ValueError(f"{name} has duplicate sensor timestamps.")

    if df[FEATURES_5].isna().any().any():
        raise ValueError(f"{name} has missing feature values.")

    if not np.isfinite(df[FEATURES_5].to_numpy(dtype=float)).all():
        raise ValueError(f"{name} has non-finite feature values.")

    print(f"Loaded {name}: {len(df):,} rows")

    return df


def get_sensor_data(df, sensor_id):

    sensor_df = (
        df[df["sensor_id"] == sensor_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if sensor_df.empty:
        raise ValueError(f"No records found for {sensor_id}")

    return sensor_df


# ============================================================
# LOAD SAVED MODELS
# ============================================================

def load_models(sensor_id):

    models = {}

    for config_name in CONFIGURATIONS:

        model_path = (
            MODEL_DIR / config_name / f"{sensor_id}.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Run experiment_feature_reduction.py first."
            )

        models[config_name] = joblib.load(model_path)

    return models


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

def predict_with_model(model, df, features):

    X = df[features]

    predictions = model.predict(X)
    scores = -model.decision_function(X)

    # 1 = anomaly, 0 = normal
    is_anomaly = (predictions == -1).astype(int)

    return is_anomaly, scores


# ============================================================
# AGREEMENT ANALYSIS
# ============================================================

def analyze_agreement(
    sensor_df,
    sensor_id,
    dataset_name,
    models
):

    predictions = {}

    for config_name, features in CONFIGURATIONS.items():

        predictions[config_name] = predict_with_model(
            models[config_name],
            sensor_df,
            features
        )

    five_flags, five_scores = predictions["five_features"]
    four_flags, four_scores = predictions["four_features"]

    # Agreement categories
    both_normal = (
        (five_flags == 0) & (four_flags == 0)
    )

    both_anomalous = (
        (five_flags == 1) & (four_flags == 1)
    )

    five_only = (
        (five_flags == 1) & (four_flags == 0)
    )

    four_only = (
        (five_flags == 0) & (four_flags == 1)
    )

    total = len(sensor_df)

    identical = (
        (five_flags == four_flags).sum()
    )

    agreement_percent = identical / total * 100

    # Recording-level results
    detail_df = pd.DataFrame({
        "timestamp": sensor_df["timestamp"].values,
        "sensor_id": sensor_id,
        "dataset": dataset_name,
        "five_feature_prediction": five_flags,
        "four_feature_prediction": four_flags,
        "five_feature_score": five_scores,
        "four_feature_score": four_scores,
        "prediction_agreement": (
            five_flags == four_flags
        ),
        "agreement_category": np.select(
            [
                both_normal,
                both_anomalous,
                five_only,
                four_only,
            ],
            [
                "Both Normal",
                "Both Anomalous",
                "Five-feature Only",
                "Four-feature Only",
            ],
            default="Unknown"
        )
    })

    # Save detailed predictions
    detail_path = (
        OUTPUT_DIR / "recording_level"
        / dataset_name / f"{sensor_id}.csv"
    )

    detail_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    detail_df.to_csv(detail_path, index=False)

    # Summary
    summary = {
        "dataset": dataset_name,
        "sensor_id": sensor_id,
        "total_recordings": total,

        "both_normal": int(both_normal.sum()),
        "both_anomalous": int(both_anomalous.sum()),

        "five_feature_only": int(five_only.sum()),
        "four_feature_only": int(four_only.sum()),

        "identical_predictions": int(identical),
        "prediction_agreement_percent": agreement_percent,
        "prediction_disagreement_percent": (
            100 - agreement_percent
        ),

        "five_feature_anomaly_rate": (
            five_flags.mean() * 100
        ),

        "four_feature_anomaly_rate": (
            four_flags.mean() * 100
        ),

        "mean_absolute_score_difference": (
            np.mean(np.abs(five_scores - four_scores))
        ),
    }

    return summary, detail_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FEATURE REDUCTION: PREDICTION AGREEMENT ANALYSIS")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    set1 = load_dataset(SET1_PATH, "Set 1")
    set2 = load_dataset(SET2_PATH, "Set 2")
    set3 = load_dataset(SET3_PATH, "Set 3")

    evaluation_data = {}

    for sensor_id in SENSORS:

        sensor_set1 = get_sensor_data(set1, sensor_id)

        if len(sensor_set1) < 1509:
            raise ValueError(
                f"{sensor_id} needs at least 1509 Set 1 rows."
            )

        evaluation_data[(sensor_id, "Set1_Holdout_1")] = (
            sensor_set1.iloc[647:1078].copy()
        )

        evaluation_data[(sensor_id, "Set1_Holdout_2")] = (
            sensor_set1.iloc[1078:1509].copy()
        )

        evaluation_data[(sensor_id, "Set2")] = (
            get_sensor_data(set2, sensor_id)
        )

        evaluation_data[(sensor_id, "Set3")] = (
            get_sensor_data(set3, sensor_id)
        )

    all_summaries = []
    all_disagreements = []

    for sensor_id in SENSORS:

        print("\n" + "=" * 70)
        print(f"SENSOR: {sensor_id}")
        print("=" * 70)

        models = load_models(sensor_id)

        for dataset_name in [
            "Set1_Holdout_1",
            "Set1_Holdout_2",
            "Set2",
            "Set3",
        ]:

            sensor_df = evaluation_data[
                (sensor_id, dataset_name)
            ]

            summary, detail_df = analyze_agreement(
                sensor_df=sensor_df,
                sensor_id=sensor_id,
                dataset_name=dataset_name,
                models=models,
            )

            all_summaries.append(summary)

            disagreements = detail_df[
                ~detail_df["prediction_agreement"]
            ].copy()

            all_disagreements.append(disagreements)

            print(f"\n{dataset_name}")
            print(
                f"  Total recordings: "
                f"{summary['total_recordings']}"
            )
            print(
                f"  Agreement: "
                f"{summary['prediction_agreement_percent']:.2f}%"
            )
            print(
                f"  Both normal: {summary['both_normal']}"
            )
            print(
                f"  Both anomalous: {summary['both_anomalous']}"
            )
            print(
                f"  Five-feature only: "
                f"{summary['five_feature_only']}"
            )
            print(
                f"  Four-feature only: "
                f"{summary['four_feature_only']}"
            )

    # Save summary
    summary_df = pd.DataFrame(all_summaries)

    summary_path = OUTPUT_DIR / "agreement_summary.csv"

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # Save all disagreement recordings
    disagreements_df = pd.concat(
        all_disagreements,
        ignore_index=True
    )

    disagreements_path = (
        OUTPUT_DIR / "disagreement_recordings.csv"
    )

    disagreements_df.to_csv(
        disagreements_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("AGREEMENT ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nSummary:")
    print(
        summary_df[
            [
                "dataset",
                "sensor_id",
                "prediction_agreement_percent",
                "five_feature_only",
                "four_feature_only",
            ]
        ].to_string(index=False)
    )

    print(f"\nSummary saved: {summary_path}")
    print(f"Disagreements saved: {disagreements_path}")
    print(f"Detailed predictions saved: {OUTPUT_DIR / 'recording_level'}")


if __name__ == "__main__":
    main()
