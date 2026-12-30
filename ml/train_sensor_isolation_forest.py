
from pathlib import Path
import sys
import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ML_DIR = (
    PROJECT_ROOT / "data/processed/ml_sensor_agnostic"
)

BASELINE_DIR = ML_DIR / "baseline"
EVALUATION_DIR = ML_DIR / "evaluation"

MODEL_DIR = (
    PROJECT_ROOT
    / "ml/saved_models/isolation_forest_sensor_wise"
)

PREDICTION_DIR = ML_DIR / "predictions"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]

SENSOR_IDS = [
    "B1_S1", "B1_S2",
    "B2_S1", "B2_S2",
    "B3_S1", "B3_S2",
    "B4_S1", "B4_S2"
]


# --------------------------------------------------
# MODEL SUMMARY
# --------------------------------------------------

summary_records = []


# --------------------------------------------------
# TRAIN EACH SENSOR MODEL
# --------------------------------------------------

for sensor_id in SENSOR_IDS:

    print("\n" + "=" * 55)
    print(f"Training model for {sensor_id}")
    print("=" * 55)

    # Load datasets
    baseline_path = (
        BASELINE_DIR / f"{sensor_id}_baseline.csv"
    )

    evaluation_path = (
        EVALUATION_DIR / f"{sensor_id}_evaluation.csv"
    )

    baseline_df = pd.read_csv(baseline_path)
    evaluation_df = pd.read_csv(evaluation_path)

    baseline_df["timestamp"] = pd.to_datetime(
        baseline_df["timestamp"]
    )

    evaluation_df["timestamp"] = pd.to_datetime(
        evaluation_df["timestamp"]
    )

    X_train = baseline_df[FEATURES]
    X_evaluation = evaluation_df[FEATURES]

    # Validate input dimensions
    if X_train.shape[1] != 5:
        raise ValueError(
            f"{sensor_id}: Expected 5 features."
        )

    if X_train.isnull().any().any():
        raise ValueError(
            f"{sensor_id}: Missing values in baseline."
        )

    if X_evaluation.isnull().any().any():
        raise ValueError(
            f"{sensor_id}: Missing values in evaluation."
        )

    # ----------------------------------------------
    # Train Isolation Forest
    # ----------------------------------------------

    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        max_samples="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    # ----------------------------------------------
    # Predict baseline
    # ----------------------------------------------

    baseline_predictions = model.predict(X_train)

    baseline_scores = -model.decision_function(
        X_train
    )

    # ----------------------------------------------
    # Predict evaluation
    # ----------------------------------------------

    evaluation_predictions = model.predict(
        X_evaluation
    )

    evaluation_scores = -model.decision_function(
        X_evaluation
    )

    # ----------------------------------------------
    # Convert predictions into dataframes
    # ----------------------------------------------

    baseline_results = baseline_df.copy()

    baseline_results["is_anomaly"] = (
        baseline_predictions == -1
    ).astype(int)

    baseline_results["anomaly_score"] = (
        baseline_scores
    )

    evaluation_results = evaluation_df.copy()

    evaluation_results["is_anomaly"] = (
        evaluation_predictions == -1
    ).astype(int)

    evaluation_results["anomaly_score"] = (
        evaluation_scores
    )

    # ----------------------------------------------
    # Save predictions
    # ----------------------------------------------

    baseline_output = (
        PREDICTION_DIR
        / f"{sensor_id}_baseline_predictions.csv"
    )

    evaluation_output = (
        PREDICTION_DIR
        / f"{sensor_id}_evaluation_predictions.csv"
    )

    baseline_results.to_csv(
        baseline_output,
        index=False
    )

    evaluation_results.to_csv(
        evaluation_output,
        index=False
    )

    # ----------------------------------------------
    # Save model
    # ----------------------------------------------

    model_path = MODEL_DIR / f"{sensor_id}.joblib"

    joblib.dump(model, model_path)

    # ----------------------------------------------
    # Calculate summary
    # ----------------------------------------------

    baseline_anomaly_rate = (
        baseline_results["is_anomaly"].mean() * 100
    )

    evaluation_anomaly_rate = (
        evaluation_results["is_anomaly"].mean() * 100
    )

    baseline_mean_score = (
        baseline_results["anomaly_score"].mean()
    )

    evaluation_mean_score = (
        evaluation_results["anomaly_score"].mean()
    )

    summary_records.append({
        "sensor_id": sensor_id,
        "bearing_id": baseline_df["bearing_id"].iloc[0],
        "baseline_anomaly_rate": baseline_anomaly_rate,
        "evaluation_anomaly_rate": evaluation_anomaly_rate,
        "baseline_mean_score": baseline_mean_score,
        "evaluation_mean_score": evaluation_mean_score
    })

    print("Baseline anomaly rate:", round(
        baseline_anomaly_rate, 2
    ), "%")

    print("Evaluation anomaly rate:", round(
        evaluation_anomaly_rate, 2
    ), "%")

    print("Baseline mean score:", round(
        baseline_mean_score, 5
    ))

    print("Evaluation mean score:", round(
        evaluation_mean_score, 5
    ))

    print("Model saved:", model_path)


# --------------------------------------------------
# SAVE OVERALL SUMMARY
# --------------------------------------------------

summary_df = pd.DataFrame(summary_records)

summary_path = (
    ML_DIR / "sensor_model_training_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 65)
print("ALL SENSOR MODELS TRAINED SUCCESSFULLY")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nSummary saved to:", summary_path)
print("Models saved to:", MODEL_DIR)
print("Predictions saved to:", PREDICTION_DIR)
