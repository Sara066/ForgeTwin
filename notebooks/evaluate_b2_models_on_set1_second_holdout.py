
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ims_set1_sensor_features.csv"
)

MODEL_DIR = (
    PROJECT_ROOT / "ml" / "saved_models" / "b2_baseline_sensitivity"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "baseline_sensitivity"
    / "b2_model_comparison"
    / "set1_second_holdout_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_ID = "B2_S1"

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

# Python indexing: rows 647 through 1077
# Corresponds to recordings 648 through 1078.
HOLDOUT_START = 1078
HOLDOUT_END = 1509

MODELS = {
    "10_percent": 216,
    "20_percent": 431,
    "30_percent": 647,
}


# --------------------------------------------------
# 2. LOAD AND VALIDATE SET 1 FEATURES
# --------------------------------------------------

print("Loading Set 1 sensor features...")

df = pd.read_csv(FEATURES_FILE)

df = df[df["sensor_id"] == SENSOR_ID].copy()

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

if len(df) != 2156:
    raise ValueError(
        f"Expected 2156 B2_S1 recordings, found {len(df)}"
    )

if df["timestamp"].duplicated().any():
    raise ValueError("Duplicate timestamps found.")

if df[FEATURES].isnull().any().any():
    raise ValueError("Missing feature values found.")

if not np.isfinite(df[FEATURES].to_numpy()).all():
    raise ValueError("Non-finite feature values found.")

holdout = df.iloc[HOLDOUT_START:HOLDOUT_END].copy()

if len(holdout) != 431:
    raise ValueError(
        f"Expected 431 holdout recordings, found {len(holdout)}"
    )

X_holdout = holdout[FEATURES]

print(f"Sensor: {SENSOR_ID}")
print(f"Total Set 1 recordings: {len(df)}")
print(f"Holdout recordings: {len(holdout)}")
print(f"Holdout starts: {holdout['timestamp'].iloc[0]}")
print(f"Holdout ends:   {holdout['timestamp'].iloc[-1]}")


# --------------------------------------------------
# 3. LOAD MODELS AND EVALUATE ON COMMON HOLDOUT
# --------------------------------------------------

summary_rows = []
prediction_frames = []

for model_name, baseline_size in MODELS.items():

    model_path = MODEL_DIR / f"{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"\nEvaluating {model_name}...")

    model = joblib.load(model_path)

    # -1 = anomaly, 1 = normal
    predictions = model.predict(X_holdout)

    # Higher score = more anomalous
    scores = -model.decision_function(X_holdout)

    is_anomaly = (predictions == -1).astype(int)

    anomaly_count = int(is_anomaly.sum())
    normal_count = len(is_anomaly) - anomaly_count
    anomaly_rate = anomaly_count / len(is_anomaly) * 100

    summary_rows.append({
        "model": model_name,
        "training_recordings": baseline_size,
        "holdout_recordings": len(holdout),
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "anomaly_rate_percent": anomaly_rate,
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "score_std": float(np.std(scores)),
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_p25": float(np.percentile(scores, 25)),
        "score_p75": float(np.percentile(scores, 75)),
    })

    model_predictions = holdout[
        ["timestamp", "filename", "bearing_id", "sensor_id"]
    ].copy()

    model_predictions["model"] = model_name
    model_predictions["is_anomaly"] = is_anomaly
    model_predictions["anomaly_score"] = scores

    prediction_frames.append(model_predictions)

    print(f"Normal recordings:  {normal_count}")
    print(f"Anomalous recordings: {anomaly_count}")
    print(f"Anomaly rate: {anomaly_rate:.2f}%")
    print(f"Mean anomaly score: {np.mean(scores):.6f}")


# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

summary_df = pd.DataFrame(summary_rows)

summary_path = OUTPUT_DIR / "b2_set1_holdout_summary.csv"
summary_df.to_csv(summary_path, index=False)

predictions_df = pd.concat(
    prediction_frames,
    ignore_index=True
)

predictions_path = OUTPUT_DIR / "b2_set1_holdout_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)

print("\n========== HOLDOUT COMPARISON ==========")
print(summary_df.to_string(index=False))

print(f"\nSummary saved to: {summary_path}")
print(f"Predictions saved to: {predictions_path}")


# --------------------------------------------------
# 5. PLOT DECISION-SCORE DISTRIBUTIONS
# --------------------------------------------------

plt.figure(figsize=(12, 6))

all_scores = predictions_df["anomaly_score"].to_numpy()

# Shared bins make the three distributions easier to compare.
bins = np.linspace(
    all_scores.min(),
    all_scores.max(),
    45
)

for model_name in MODELS:

    model_scores = predictions_df.loc[
        predictions_df["model"] == model_name,
        "anomaly_score"
    ]

    plt.hist(
        model_scores,
        bins=bins,
        density=True,
        alpha=0.40,
        label=model_name
    )

plt.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=2,
    label="Decision boundary"
)

plt.title("B2_S1: Set 1 Holdout Decision-Score Distributions")
plt.xlabel("Anomaly score (-decision_function)")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plot_path = OUTPUT_DIR / "b2_set1_holdout_score_distributions.png"
plt.savefig(plot_path, dpi=300)
plt.show()

print(f"Plot saved to: {plot_path}")
