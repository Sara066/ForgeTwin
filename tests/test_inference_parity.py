
import sys
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.ml_inference import MLInferenceService


def main():
    print("Loading inference service...")
    service = MLInferenceService()

    print("Loading datasets...")
    raw = pd.read_csv(
        "data/processed/ims_set1_sensor_features.csv"
    )

    saved = pd.read_csv(
        "data/processed/ml_sensor_agnostic/final_calibrated_pipeline/set1_predictions.csv"
    )

    raw["dataset"] = "set1"

    print("Running backend predictions...")
    backend = service.predict_batch(raw)

    comparison = saved[
        ["timestamp", "sensor_id", "anomaly_score", "anomaly"]
    ].merge(
        backend[
            ["timestamp", "sensor_id", "anomaly_score", "anomaly"]
        ],
        on=["timestamp", "sensor_id"],
        suffixes=("_saved", "_backend"),
        how="inner",
        validate="one_to_one",
    )

    score_diff = (
        comparison["anomaly_score_saved"]
        - comparison["anomaly_score_backend"]
    ).abs()

    flag_match = (
        comparison["anomaly_saved"].astype(bool)
        == comparison["anomaly_backend"].astype(bool)
    )

    print("\n========== PARITY TEST ==========")
    print("Saved rows:", len(saved))
    print("Backend rows:", len(backend))
    print("Matched rows:", len(comparison))
    print("Maximum score difference:", score_diff.max())
    print("Mean score difference:", score_diff.mean())
    print("Matching anomaly flags:", flag_match.sum())
    print("All scores match:", np.allclose(
        comparison["anomaly_score_saved"],
        comparison["anomaly_score_backend"],
        rtol=1e-9,
        atol=1e-10,
    ))
    print("All flags match:", flag_match.all())


if __name__ == "__main__":
    main()
