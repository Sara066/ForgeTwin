
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SET1_PATH = (
    ROOT / "data/processed/ims_set1_sensor_features.csv"
)

SET2_PATH = (
    ROOT
    / "data/processed/ml_sensor_agnostic/set2_cleaned/"
    / "ims_set2_cleaned_features.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/ml_sensor_agnostic/"
    / "baseline_sensitivity/b2_model_comparison"
)

MODEL_DIR = (
    ROOT / "ml/saved_models/b2_baseline_sensitivity"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SENSOR_ID = "B2_S1"

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

BASELINE_SIZES = {
    "10_percent": 216,
    "20_percent": 431,
    "30_percent": 647,
}

MODEL_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.05,
    "max_samples": "auto",
    "random_state": 42,
    "n_jobs": -1,
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading Set 1 and cleaned Set 2 data...")

set1 = pd.read_csv(SET1_PATH)
set2 = pd.read_csv(SET2_PATH)

set1 = (
    set1[set1["sensor_id"] == SENSOR_ID]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

set2 = (
    set2[set2["sensor_id"] == SENSOR_ID]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

# Validate feature columns.
for feature in FEATURES:
    if feature not in set1.columns or feature not in set2.columns:
        raise ValueError(f"Missing feature: {feature}")

X_set2 = set2[FEATURES].copy()

if X_set2.isnull().any().any():
    raise ValueError("Set 2 contains missing feature values.")

print("Set 1 recordings:", len(set1))
print("Cleaned Set 2 recordings:", len(set2))


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

results = []
all_predictions = []

for baseline_name, baseline_size in BASELINE_SIZES.items():

    print("\n" + "=" * 55)
    print("Experiment:", baseline_name)
    print("Baseline size:", baseline_size)

    baseline = set1.iloc[:baseline_size]

    X_train = baseline[FEATURES].copy()

    # Train a fresh model for this baseline size.
    model = IsolationForest(**MODEL_PARAMS)

    model.fit(X_train)

    # Evaluate on the same cleaned Set 2 observations.
    predictions = model.predict(X_set2)

    anomaly_scores = -model.decision_function(X_set2)

    is_anomaly = (predictions == -1).astype(int)

    anomaly_count = int(is_anomaly.sum())
    normal_count = int((is_anomaly == 0).sum())

    anomaly_rate = is_anomaly.mean() * 100

    print("Normal observations:", normal_count)
    print("Anomalous observations:", anomaly_count)
    print(f"Anomaly rate: {anomaly_rate:.2f}%")
    print(f"Mean anomaly score: {anomaly_scores.mean():.6f}")
    print(f"Median anomaly score: {pd.Series(anomaly_scores).median():.6f}")

    # Save individual predictions.
    prediction_df = set2[
        ["timestamp", "filename", "bearing_id", "sensor_id"]
    ].copy()

    prediction_df["baseline"] = baseline_name
    prediction_df["baseline_size"] = baseline_size
    prediction_df["is_anomaly"] = is_anomaly
    prediction_df["anomaly_score"] = anomaly_scores

    all_predictions.append(prediction_df)

    prediction_path = (
        OUTPUT_DIR / f"{baseline_name}_predictions.csv"
    )

    prediction_df.to_csv(prediction_path, index=False)

    # Save model.
    model_path = MODEL_DIR / f"{baseline_name}.joblib"

    joblib.dump(model, model_path)

    # Summary.
    results.append({
        "baseline": baseline_name,
        "baseline_size": baseline_size,
        "set2_recordings": len(set2),
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "anomaly_rate_percent": anomaly_rate,
        "mean_anomaly_score": anomaly_scores.mean(),
        "median_anomaly_score": pd.Series(
            anomaly_scores
        ).median(),
    })


# --------------------------------------------------
# SAVE COMPARISON
# --------------------------------------------------

summary_df = pd.DataFrame(results)

summary_path = OUTPUT_DIR / "b2_baseline_sensitivity_summary.csv"

summary_df.to_csv(summary_path, index=False)

combined_predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

combined_path = OUTPUT_DIR / "b2_all_baseline_predictions.csv"

combined_predictions.to_csv(
    combined_path,
    index=False
)

print("\n" + "=" * 55)
print("FINAL BASELINE COMPARISON")

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nSaved summary:", summary_path)
print("Saved predictions:", combined_path)
print("Saved models:", MODEL_DIR)
print("\nExperiment completed successfully.")
