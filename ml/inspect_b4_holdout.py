
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

feature_path = (
    ROOT / "data/processed/ims_set1_sensor_features.csv"
)

prediction_path = (
    ROOT
    / "data/processed/model_diagnostics/"
    / "corrected_training_composition/"
    / "all_predictions.csv"
)

features = pd.read_csv(feature_path)
predictions = pd.read_csv(prediction_path)

features["timestamp"] = pd.to_datetime(features["timestamp"])
predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])

sensor = (
    features[features["sensor_id"] == "B4_S1"]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

# First 20% is baseline; first 80% of baseline is training.
baseline_count = int(len(sensor) * 0.20)
train_count = int(baseline_count * 0.80)

train = sensor.iloc[:train_count]
holdout = sensor.iloc[train_count:baseline_count]

holdout_predictions = predictions[
    (predictions["dataset"] == "set1")
    & (predictions["sensor_id"] == "B4_S1")
    & (predictions["phase"] == "holdout")
    & (predictions["model"] == "all8_retrained")
].copy()

print("\nTRAINING PERIOD")
print(train["timestamp"].min(), "to", train["timestamp"].max())

print("\nHOLDOUT PERIOD")
print(holdout["timestamp"].min(), "to", holdout["timestamp"].max())

print("\nHOLDOUT ANOMALY FLAGS")
print(
    holdout_predictions["is_anomaly"]
    .value_counts(dropna=False)
)

print("\nANOMALOUS HOLDOUT RECORDINGS")

anomalous = holdout_predictions[
    holdout_predictions["is_anomaly"].astype(str).str.lower()
    .isin(["true", "1"])
]

print(
    anomalous[
        ["timestamp", "filename", "anomaly_score"]
    ].to_string(index=False)
)

print("\nRAW FEATURE MEDIANS")

feature_columns = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

comparison = pd.DataFrame({
    "training_median": train[feature_columns].median(),
    "holdout_median": holdout[feature_columns].median(),
})

comparison["holdout_vs_training_ratio"] = (
    comparison["holdout_median"]
    / comparison["training_median"].replace(0, float("nan"))
)

print(comparison.to_string())
