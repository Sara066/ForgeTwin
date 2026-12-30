
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ims_set3_sensor_features.csv"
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
    / "set3_evaluation"
)

PREDICTION_DIR = OUTPUT_DIR / "predictions"

PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SENSOR_IDS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1"
]

FEATURE_COLUMNS = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]

EXPECTED_ROWS = 6324


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():

    print("=" * 65)
    print("SET 3 FROZEN MODEL EVALUATION")
    print("=" * 65)

    # Load Set 3 feature dataset
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Set 3 feature file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print(f"\nLoaded Set 3 dataset: {len(df)} rows")

    summary_records = []

    # Evaluate each sensor independently
    for sensor_id in SENSOR_IDS:

        print("\n" + "-" * 65)
        print(f"Evaluating sensor: {sensor_id}")
        print("-" * 65)

        # Load corresponding sensor data
        sensor_df = (
            df[df["sensor_id"] == sensor_id]
            .copy()
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        if len(sensor_df) != EXPECTED_ROWS:
            raise ValueError(
                f"{sensor_id}: expected {EXPECTED_ROWS} rows, "
                f"found {len(sensor_df)}"
            )

        # Load frozen Set 1 model
        model_path = MODEL_DIR / f"{sensor_id}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        model = joblib.load(model_path)

        print(f"Loaded model: {model_path.name}")

        # Prepare features as a DataFrame.
        # Keeping column names avoids sklearn feature-name warnings.
        X = sensor_df[FEATURE_COLUMNS].copy()

        if not np.isfinite(X.to_numpy()).all():
            raise ValueError(
                f"{sensor_id}: non-finite feature values found"
            )

        # Predict using the frozen model
        predictions = model.predict(X)

        # Isolation Forest:
        #  1 = normal
        # -1 = anomaly
        anomaly_scores = -model.decision_function(X)

        # Convert predictions to binary anomaly flags
        is_anomaly = (predictions == -1).astype(int)

        # Build prediction dataframe
        result_df = sensor_df[
            [
                "timestamp",
                "filename",
                "bearing_id",
                "sensor_id",
                "source_channel"
            ] + FEATURE_COLUMNS
        ].copy()

        result_df["prediction"] = predictions
        result_df["is_anomaly"] = is_anomaly
        result_df["anomaly_score"] = anomaly_scores

        # Save sensor predictions
        output_file = (
            PREDICTION_DIR
            / f"{sensor_id}_predictions.csv"
        )

        result_df.to_csv(output_file, index=False)

        # Calculate evaluation statistics
        anomaly_count = int(is_anomaly.sum())
        normal_count = len(is_anomaly) - anomaly_count

        anomaly_rate = (
            anomaly_count / len(is_anomaly)
        ) * 100

        mean_score = float(np.mean(anomaly_scores))
        median_score = float(np.median(anomaly_scores))

        summary_records.append({
            "sensor_id": sensor_id,
            "total_recordings": len(result_df),
            "normal_count": normal_count,
            "anomaly_count": anomaly_count,
            "anomaly_rate_percent": anomaly_rate,
            "mean_anomaly_score": mean_score,
            "median_anomaly_score": median_score,
            "min_anomaly_score": float(
                np.min(anomaly_scores)
            ),
            "max_anomaly_score": float(
                np.max(anomaly_scores)
            )
        })

        print(f"Total recordings : {len(result_df)}")
        print(f"Normal           : {normal_count}")
        print(f"Anomalies        : {anomaly_count}")
        print(f"Anomaly rate     : {anomaly_rate:.2f}%")
        print(f"Mean score       : {mean_score:.6f}")
        print(f"Median score     : {median_score:.6f}")
        print(f"Saved            : {output_file}")

    # --------------------------------------------------
    # Save overall summary
    # --------------------------------------------------

    summary_df = pd.DataFrame(summary_records)

    summary_file = (
        OUTPUT_DIR / "set3_evaluation_summary.csv"
    )

    summary_df.to_csv(summary_file, index=False)

    print("\n" + "=" * 65)
    print("SET 3 EVALUATION SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(f"\nSummary saved to: {summary_file}")

    print("\n" + "=" * 65)
    print("SET 3 FROZEN MODEL EVALUATION COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
