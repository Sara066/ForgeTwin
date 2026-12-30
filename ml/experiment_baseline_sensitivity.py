
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SET1_FEATURES = (
    ROOT / "data/processed/ims_set1_sensor_features.csv"
)

SET2_FEATURES = (
    ROOT
    / "data/processed/ml_sensor_agnostic/set2_cleaned/"
    / "ims_set2_cleaned_features.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/ml_sensor_agnostic/"
    / "baseline_sensitivity"
)

MODEL_DIR = OUTPUT_DIR / "models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. EXPERIMENT CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

SENSORS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]

BASELINE_PERCENTAGES = [10, 20, 30]

TOTAL_SET1_RECORDINGS = 2156

MODEL_PARAMS = {
    "n_estimators": 200,
    "contamination": 0.05,
    "max_samples": "auto",
    "random_state": 42,
    "n_jobs": -1,
}


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

print("Loading Set 1 and cleaned Set 2 features...")

set1 = pd.read_csv(SET1_FEATURES)
set2 = pd.read_csv(SET2_FEATURES)

for df, name in [(set1, "Set 1"), (set2, "Set 2")]:
    required = ["timestamp", "sensor_id"] + FEATURES

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    if df[FEATURES].isna().any().any():
        raise ValueError(f"{name} contains missing feature values.")

    if not df[FEATURES].apply(
        lambda col: pd.to_numeric(col, errors="coerce").notna().all()
    ).all():
        raise ValueError(f"{name} contains non-numeric features.")

print("Set 1 rows:", len(set1))
print("Cleaned Set 2 rows:", len(set2))


# --------------------------------------------------
# 4. RUN BASELINE SENSITIVITY EXPERIMENT
# --------------------------------------------------

results = []

for sensor_id in SENSORS:

    print(f"\nProcessing {sensor_id}...")

    sensor_set1 = (
        set1[set1["sensor_id"] == sensor_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    sensor_set2 = (
        set2[set2["sensor_id"] == sensor_id]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    if len(sensor_set1) != TOTAL_SET1_RECORDINGS:
        raise ValueError(
            f"{sensor_id}: expected {TOTAL_SET1_RECORDINGS} "
            f"Set 1 recordings, found {len(sensor_set1)}"
        )

    if len(sensor_set2) != 982:
        raise ValueError(
            f"{sensor_id}: expected 982 cleaned Set 2 "
            f"recordings, found {len(sensor_set2)}"
        )

    X_set2 = sensor_set2[FEATURES]

    for percentage in BASELINE_PERCENTAGES:

        baseline_size = round(
            TOTAL_SET1_RECORDINGS * percentage / 100
        )

        baseline = sensor_set1.iloc[:baseline_size]
        X_baseline = baseline[FEATURES]

        print(
            f"  Baseline {percentage}%: "
            f"{baseline_size} recordings"
        )

        # Train a fresh model for this experiment.
        model = IsolationForest(**MODEL_PARAMS)

        model.fit(X_baseline)

        # Evaluate baseline and Set 2.
        baseline_predictions = model.predict(X_baseline)
        set2_predictions = model.predict(X_set2)

        baseline_scores = -model.decision_function(X_baseline)
        set2_scores = -model.decision_function(X_set2)

        baseline_anomalies = (
            baseline_predictions == -1
        ).sum()

        set2_anomalies = (
            set2_predictions == -1
        ).sum()

        baseline_rate = (
            baseline_anomalies / len(X_baseline)
        ) * 100

        set2_rate = (
            set2_anomalies / len(X_set2)
        ) * 100

        results.append({
            "sensor_id": sensor_id,
            "baseline_percentage": percentage,
            "baseline_recordings": baseline_size,
            "baseline_anomaly_rate": baseline_rate,
            "set2_recordings": len(X_set2),
            "set2_anomalies": set2_anomalies,
            "set2_anomaly_rate": set2_rate,
            "baseline_mean_score": baseline_scores.mean(),
            "set2_mean_score": set2_scores.mean(),
            "baseline_median_score": pd.Series(
                baseline_scores
            ).median(),
            "set2_median_score": pd.Series(
                set2_scores
            ).median(),
        })

        # Save experiment-specific model.
        model_path = (
            MODEL_DIR
            / f"{sensor_id}_baseline_{percentage}pct.joblib"
        )

        joblib.dump(model, model_path)

        # Save Set 2 predictions.
        prediction_df = sensor_set2[
            ["timestamp", "filename", "bearing_id", "sensor_id"]
            + FEATURES
        ].copy()

        prediction_df["is_anomaly"] = (
            set2_predictions == -1
        ).astype(int)

        prediction_df["anomaly_score"] = set2_scores

        prediction_path = (
            PREDICTION_DIR
            / f"{sensor_id}_baseline_{percentage}pct_set2.csv"
        )

        prediction_df.to_csv(
            prediction_path,
            index=False
        )

        print(
            f"    Set 2 anomaly rate: {set2_rate:.2f}%"
        )


# --------------------------------------------------
# 5. SAVE AND DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

summary_path = OUTPUT_DIR / "baseline_sensitivity_summary.csv"

results_df.to_csv(summary_path, index=False)

print("\n" + "=" * 65)
print("BASELINE SENSITIVITY RESULTS")
print("=" * 65)

print(
    results_df[
        [
            "sensor_id",
            "baseline_percentage",
            "baseline_recordings",
            "set2_anomaly_rate",
            "baseline_median_score",
            "set2_median_score",
        ]
    ].to_string(index=False)
)

print("\nResults saved to:", summary_path)
print("Experiment completed successfully.")
