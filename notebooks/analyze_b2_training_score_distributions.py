
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SET1_PATH = (
    ROOT / "data/processed/ims_set1_sensor_features.csv"
)

MODEL_DIR = (
    ROOT / "ml/saved_models/b2_baseline_sensitivity"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/ml_sensor_agnostic/"
    / "baseline_sensitivity/b2_model_comparison/"
    / "training_score_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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

BASELINES = {
    "10_percent": 216,
    "20_percent": 431,
    "30_percent": 647,
}


# --------------------------------------------------
# LOAD SET 1
# --------------------------------------------------

print("Loading Set 1 features...")

df = pd.read_csv(SET1_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

sensor_df = (
    df[df["sensor_id"] == SENSOR_ID]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

if len(sensor_df) != 2156:
    raise ValueError("Unexpected number of Set 1 recordings.")


# --------------------------------------------------
# CALCULATE TRAINING SCORES
# --------------------------------------------------

statistics = []
score_data = []

for baseline_name, baseline_size in BASELINES.items():

    print(f"\nAnalyzing {baseline_name}...")

    baseline = sensor_df.iloc[:baseline_size]
    X_train = baseline[FEATURES]

    model_path = MODEL_DIR / f"{baseline_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = joblib.load(model_path)

    # Scores on the same data used to fit the model.
    scores = -model.decision_function(X_train)

    predictions = model.predict(X_train)

    anomaly_rate = (predictions == -1).mean() * 100

    statistics.append({
        "baseline": baseline_name,
        "recordings": baseline_size,
        "mean_score": scores.mean(),
        "median_score": pd.Series(scores).median(),
        "std_score": scores.std(),
        "min_score": scores.min(),
        "max_score": scores.max(),
        "p25": pd.Series(scores).quantile(0.25),
        "p75": pd.Series(scores).quantile(0.75),
        "training_anomaly_rate": anomaly_rate,
    })

    for score in scores:
        score_data.append({
            "baseline": baseline_name,
            "anomaly_score": score,
        })


# --------------------------------------------------
# SAVE STATISTICS
# --------------------------------------------------

stats_df = pd.DataFrame(statistics)

stats_path = OUTPUT_DIR / "training_score_statistics.csv"

stats_df.to_csv(stats_path, index=False)

print("\nTRAINING SCORE STATISTICS")
print(stats_df.to_string(index=False))


# --------------------------------------------------
# PLOT SCORE DISTRIBUTIONS
# --------------------------------------------------

score_df = pd.DataFrame(score_data)

plt.figure(figsize=(11, 6))

all_scores = score_df["anomaly_score"]

common_bins = pd.np.linspace(
    all_scores.min(),
    all_scores.max(),
    51
) if hasattr(pd, "np") else None

# Use NumPy for common histogram bins.
import numpy as np

common_bins = np.linspace(
    all_scores.min(),
    all_scores.max(),
    51
)

for baseline_name in BASELINES:

    values = score_df.loc[
        score_df["baseline"] == baseline_name,
        "anomaly_score"
    ]

    plt.hist(
        values,
        bins=common_bins,
        density=True,
        alpha=0.45,
        label=baseline_name
    )

plt.axvline(
    x=0,
    color="black",
    linestyle="--",
    label="Decision boundary"
)

plt.title("B2_S1: Training Decision-Score Distributions")
plt.xlabel("Anomaly score (-decision_function)")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()

plot_path = OUTPUT_DIR / "training_score_distributions.png"

plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nAnalysis completed.")
print("Statistics:", stats_path)
print("Plot:", plot_path)
