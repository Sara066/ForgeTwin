
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "set2_cleaned"
    / "ims_set2_cleaned_features.csv"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "ml"
    / "saved_models"
    / "isolation_forest_sensor_wise"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "set2_cleaned"
    / "predictions"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "cleaned_set2_model_evaluation_summary.csv"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SENSOR_IDS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]

FEATURE_NAMES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]


# ============================================================
# 3. VALIDATE INPUTS
# ============================================================

print("=" * 65)
print("CLEANED SET 2 - FROZEN MODEL EVALUATION")
print("=" * 65)

if not FEATURE_FILE.exists():
    raise FileNotFoundError(
        f"Cleaned feature file not found:\n{FEATURE_FILE}"
    )

for sensor_id in SENSOR_IDS:
    model_path = MODEL_DIR / f"{sensor_id}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found for {sensor_id}:\n{model_path}"
        )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. LOAD CLEANED SET 2 DATA
# ============================================================

print("\nLoading cleaned Set 2 features...")

df = pd.read_csv(FEATURE_FILE)

required_columns = [
    "timestamp",
    "filename",
    "bearing_id",
    "sensor_id",
    *FEATURE_NAMES,
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in feature dataset: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected in required columns."
    )

if not np.isfinite(
    df[FEATURE_NAMES].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Non-finite feature values detected."
    )

print(f"Total feature rows: {len(df)}")
print(f"Total recordings: {df['filename'].nunique()}")


# ============================================================
# 5. EVALUATE EACH SENSOR USING FROZEN SET 1 MODEL
# ============================================================

summary_results = []

for sensor_id in SENSOR_IDS:

    print("\n" + "-" * 65)
    print(f"Evaluating {sensor_id}")
    print("-" * 65)

    # Filter cleaned Set 2 observations for this sensor.
    sensor_df = (
        df[df["sensor_id"] == sensor_id]
        .copy()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if sensor_df.empty:
        raise ValueError(
            f"No observations found for {sensor_id}"
        )

    # Load the original Set 1-trained model.
    model_path = MODEL_DIR / f"{sensor_id}.joblib"

    model = joblib.load(model_path)

    # Prepare features in exactly the training order.
    X = sensor_df[FEATURE_NAMES].to_numpy(dtype=float)

    # Predict using the frozen model.
    # Isolation Forest: 1 = normal, -1 = anomaly.
    predictions = model.predict(X)

    # Higher score means more anomalous.
    anomaly_scores = -model.decision_function(X)

    # Convert predictions into binary anomaly flags.
    is_anomaly = (predictions == -1).astype(int)

    # Add predictions to the sensor dataframe.
    sensor_df["prediction"] = predictions
    sensor_df["is_anomaly"] = is_anomaly
    sensor_df["anomaly_score"] = anomaly_scores

    # Calculate evaluation statistics.
    total_recordings = len(sensor_df)
    anomaly_count = int(is_anomaly.sum())
    normal_count = total_recordings - anomaly_count

    anomaly_rate = (
        anomaly_count / total_recordings
    ) * 100

    mean_anomaly_score = float(
        np.mean(anomaly_scores)
    )

    median_anomaly_score = float(
        np.median(anomaly_scores)
    )

    print(f"Total recordings:       {total_recordings}")
    print(f"Normal observations:    {normal_count}")
    print(f"Anomalous observations: {anomaly_count}")
    print(f"Anomaly rate:           {anomaly_rate:.2f}%")
    print(f"Mean anomaly score:     {mean_anomaly_score:.6f}")
    print(f"Median anomaly score:   {median_anomaly_score:.6f}")

    # Save individual sensor predictions.
    prediction_file = (
        OUTPUT_DIR
        / f"{sensor_id}_cleaned_set2_predictions.csv"
    )

    sensor_df.to_csv(
        prediction_file,
        index=False
    )

    print(f"Predictions saved: {prediction_file.name}")

    # Store summary.
    summary_results.append({
        "sensor_id": sensor_id,
        "total_recordings": total_recordings,
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "anomaly_rate_percent": anomaly_rate,
        "mean_anomaly_score": mean_anomaly_score,
        "median_anomaly_score": median_anomaly_score,
    })


# ============================================================
# 6. SAVE EVALUATION SUMMARY
# ============================================================

summary_df = pd.DataFrame(summary_results)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


# ============================================================
# 7. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 65)
print("CLEANED SET 2 EVALUATION SUMMARY")
print("=" * 65)

print(
    summary_df.to_string(
        index=False,
        formatters={
            "anomaly_rate_percent": "{:.2f}%".format,
            "mean_anomaly_score": "{:.6f}".format,
            "median_anomaly_score": "{:.6f}".format,
        }
    )
)

print("\n" + "=" * 65)
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 65)

print(f"\nSummary saved to:\n{SUMMARY_FILE}")

print("\nIndividual prediction files saved in:")
print(OUTPUT_DIR)
