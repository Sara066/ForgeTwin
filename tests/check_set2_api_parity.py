
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.telemetry_service import TelemetryService


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

DATASET = "set2"

RAW_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "IMS"
    / "IMS"
    / "2nd_test"
)

SAVED_PREDICTIONS = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "final_calibrated_pipeline"
    / "set2_predictions.csv"
)

MAX_RECORDINGS = 60


# --------------------------------------------------
# PROCESS RECORDINGS THROUGH BACKEND
# --------------------------------------------------

print("\nStarting Set 2 backend parity test...")

if not RAW_DIRECTORY.exists():
    raise FileNotFoundError(
        f"Raw Set 2 directory not found: {RAW_DIRECTORY}"
    )

if not SAVED_PREDICTIONS.exists():
    raise FileNotFoundError(
        f"Saved predictions not found: {SAVED_PREDICTIONS}"
    )

service = TelemetryService()

api_predictions = service.process_directory(
    relative_directory="data/raw/IMS/IMS/2nd_test",
    dataset=DATASET,
    max_recordings=MAX_RECORDINGS,
)

print(f"\nBackend rows: {len(api_predictions)}")

if api_predictions.empty:
    raise RuntimeError("Backend returned no predictions.")


# --------------------------------------------------
# LOAD SAVED PIPELINE PREDICTIONS
# --------------------------------------------------

saved = pd.read_csv(SAVED_PREDICTIONS)

saved["timestamp"] = pd.to_datetime(saved["timestamp"])
api_predictions["timestamp"] = pd.to_datetime(
    api_predictions["timestamp"]
)

# Standardise anomaly flag column names
if "anomaly" in saved.columns:
    saved["anomaly"] = saved["anomaly"].astype(bool)
else:
    raise ValueError("Saved predictions missing 'anomaly' column.")

if "is_anomaly" not in api_predictions.columns:
    raise ValueError("Backend predictions missing 'is_anomaly' column.")

api_predictions["is_anomaly"] = (
    api_predictions["is_anomaly"].astype(bool)
)


# --------------------------------------------------
# MATCH USING COMPOSITE KEY
# --------------------------------------------------

keys = ["timestamp", "bearing_id", "sensor_id"]

merged = api_predictions.merge(
    saved[keys + ["anomaly_score", "anomaly"]],
    on=keys,
    how="left",
    suffixes=("_api", "_saved"),
    indicator=True,
)

matched = merged[merged["_merge"] == "both"].copy()

missing = merged[merged["_merge"] != "both"]

if matched.empty:
    raise RuntimeError(
        "No matching rows found. Check timestamps and sensor mappings."
    )


# --------------------------------------------------
# SCORE AND FLAG COMPARISON
# --------------------------------------------------

score_difference = (
    matched["anomaly_score_api"]
    - matched["anomaly_score_saved"]
).abs()

flag_matches = (
    matched["is_anomaly"]
    == matched["anomaly"]
)

max_score_difference = score_difference.max()
mean_score_difference = score_difference.mean()

all_scores_match = np.allclose(
    matched["anomaly_score_api"],
    matched["anomaly_score_saved"],
    rtol=1e-9,
    atol=1e-9,
)

all_flags_match = bool(flag_matches.all())


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("SET 2 BACKEND PARITY RESULTS")
print("=" * 55)

print(f"Backend rows: {len(api_predictions)}")
print(f"Matched saved rows: {len(matched)}")
print(f"Missing saved rows: {len(missing)}")

print(f"\nMaximum score difference: {max_score_difference}")
print(f"Mean score difference: {mean_score_difference}")

print(
    f"\nMatching anomaly flags: "
    f"{flag_matches.sum()} / {len(matched)}"
)

print(f"\nAll scores match: {all_scores_match}")
print(f"All flags match: {all_flags_match}")


# --------------------------------------------------
# ANOMALY RATE BY SENSOR
# --------------------------------------------------

print("\nAnomaly rates by sensor:")

rates = (
    api_predictions.groupby("sensor_id")["is_anomaly"]
    .mean()
    .mul(100)
)

for sensor_id, rate in rates.items():
    print(f"{sensor_id}: {rate:.2f}%")


# --------------------------------------------------
# FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 55)

if (
    len(missing) == 0
    and all_scores_match
    and all_flags_match
):
    print("PASS: Backend predictions match saved predictions.")
else:
    print("CHECK REQUIRED: Backend and saved predictions differ.")

print("=" * 55)
