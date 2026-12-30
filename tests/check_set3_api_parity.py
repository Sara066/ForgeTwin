
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.telemetry_service import TelemetryService


# Generate API predictions for the first 60 Set 3 recordings.
service = TelemetryService()

api = service.process_directory(
    relative_directory="data/raw/IMS/IMS/3rd_test/4th_test/txt",
    dataset="set3",
    max_recordings=60
)

saved_path = (
    PROJECT_ROOT
    / "data/processed/ml_sensor_agnostic/final_calibrated_pipeline/set3_predictions.csv"
)

saved = pd.read_csv(saved_path)

# Standardise timestamp types.
api["timestamp"] = pd.to_datetime(api["timestamp"])
saved["timestamp"] = pd.to_datetime(saved["timestamp"])

keys = ["timestamp", "bearing_id", "sensor_id"]

# Keep saved predictions corresponding to API timestamps and sensors.
saved_subset = saved[
    saved["timestamp"].isin(api["timestamp"])
].copy()

# Check uniqueness before merging.
if api.duplicated(keys).any():
    raise ValueError("Duplicate API prediction keys found.")

if saved_subset.duplicated(keys).any():
    raise ValueError("Duplicate saved prediction keys found.")

# Compare predictions by their actual identity.
comparison = api.merge(
    saved_subset,
    on=keys,
    how="left",
    suffixes=("_api", "_saved"),
    indicator=True,
    validate="one_to_one"
)

print("\n========== SET 3 API PARITY ==========")

print("API rows:", len(api))
print("Matched saved rows:", (comparison["_merge"] == "both").sum())
print("Missing saved rows:", (comparison["_merge"] != "both").sum())

matched = comparison[comparison["_merge"] == "both"].copy()

if not matched.empty:

    score_difference = (
        matched["anomaly_score_api"]
        - matched["anomaly_score_saved"]
    ).abs()

    api_flags = matched["is_anomaly"].astype(bool)
    saved_flags = matched["anomaly"].astype(bool)

    print(
        "Maximum score difference:",
        score_difference.max()
    )

    print(
        "Mean score difference:",
        score_difference.mean()
    )

    print(
        "Matching anomaly flags:",
        (api_flags == saved_flags).sum(),
        "/",
        len(matched)
    )

    print(
        "All scores match:",
        np.allclose(
            matched["anomaly_score_api"],
            matched["anomaly_score_saved"],
            atol=1e-10,
            rtol=0
        )
    )

    print(
        "All flags match:",
        (api_flags == saved_flags).all()
    )

else:
    print("No matching rows were found.")

print("\nAPI anomaly counts:")
print(api.groupby("sensor_id")["is_anomaly"].mean() * 100)

print("\nSaved anomaly counts:")
print(saved_subset.groupby("sensor_id")["anomaly"].mean() * 100)

print("\n=====================================")
