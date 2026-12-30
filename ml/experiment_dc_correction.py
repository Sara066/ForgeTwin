
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import kurtosis
from sklearn.ensemble import IsolationForest
import joblib


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SET1_DIR = ROOT / "data/raw/IMS/IMS/1st_test"
SET2_DIR = ROOT / "data/raw/IMS/IMS/2nd_test"

OUTPUT_DIR = (
    ROOT / "data/processed/ml_sensor_agnostic/dc_correction"
)

MODEL_DIR = ROOT / "ml/saved_models/dc_corrected"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

FEATURE_COLUMNS = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

SET1_MAPPING = {
    "B1_S1": 0,
    "B2_S1": 2,
    "B3_S1": 4,
    "B4_S1": 6,
}

SET2_MAPPING = {
    "B1_S1": 0,
    "B2_S1": 1,
    "B3_S1": 2,
    "B4_S1": 3,
}

BASELINE_SIZE = 431


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(signal):

    signal = np.asarray(signal, dtype=np.float64)

    # Remove the mean/DC component from this recording
    signal = signal - np.mean(signal)

    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)

    peak = np.max(np.abs(signal))

    crest_factor = (
        peak / rms if rms != 0 else 0
    )

    return {
        "rms": rms,
        "std": std,
        "kurtosis": kurtosis(signal),
        "crest_factor": crest_factor,
        "peak_to_peak": np.ptp(signal),
    }


def extract_dataset(folder, mapping, dataset_name):

    files = sorted([
        f for f in folder.iterdir()
        if f.is_file()
    ])

    records = []

    print(f"\nExtracting {dataset_name}: {len(files)} recordings")

    for file_path in files:

        data = pd.read_csv(
            file_path,
            header=None,
            sep=r"\s+"
        ).to_numpy(dtype=np.float64)

        for sensor_id, channel in mapping.items():

            features = extract_features(data[:, channel])

            records.append({
                "timestamp": pd.to_datetime(
                    file_path.name,
                    format="%Y.%m.%d.%H.%M.%S"
                ),
                "filename": file_path.name,
                "sensor_id": sensor_id,
                **features,
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    set1 = extract_dataset(
        SET1_DIR,
        SET1_MAPPING,
        "Set 1"
    )

    set2 = extract_dataset(
        SET2_DIR,
        SET2_MAPPING,
        "Set 2"
    )

    set1.to_csv(
        OUTPUT_DIR / "set1_dc_corrected_features.csv",
        index=False
    )

    set2.to_csv(
        OUTPUT_DIR / "set2_dc_corrected_features.csv",
        index=False
    )

    results = []

    for sensor_id in SET1_MAPPING:

        print("\n" + "=" * 65)
        print(f"DC-CORRECTED MODEL: {sensor_id}")
        print("=" * 65)

        train_data = (
            set1[set1["sensor_id"] == sensor_id]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        test_data = (
            set2[set2["sensor_id"] == sensor_id]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        baseline = train_data.iloc[:BASELINE_SIZE]

        X_train = baseline[FEATURE_COLUMNS]
        X_set2 = test_data[FEATURE_COLUMNS]

        model = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            max_samples="auto",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train)

        baseline_predictions = model.predict(X_train)
        set2_predictions = model.predict(X_set2)

        baseline_scores = -model.decision_function(X_train)
        set2_scores = -model.decision_function(X_set2)

        baseline_rate = np.mean(
            baseline_predictions == -1
        ) * 100

        set2_rate = np.mean(
            set2_predictions == -1
        ) * 100

        results.append({
            "sensor_id": sensor_id,
            "baseline_anomaly_rate": baseline_rate,
            "set2_anomaly_rate": set2_rate,
            "baseline_mean_score": np.mean(baseline_scores),
            "set2_mean_score": np.mean(set2_scores),
            "baseline_median_score": np.median(baseline_scores),
            "set2_median_score": np.median(set2_scores),
        })

        joblib.dump(
            model,
            MODEL_DIR / f"{sensor_id}.joblib"
        )

        print(f"Baseline anomaly rate: {baseline_rate:.2f}%")
        print(f"Set 2 anomaly rate: {set2_rate:.2f}%")
        print(f"Baseline mean score: {np.mean(baseline_scores):.6f}")
        print(f"Set 2 mean score: {np.mean(set2_scores):.6f}")

        predictions = test_data.copy()

        predictions["is_anomaly"] = (
            set2_predictions == -1
        ).astype(int)

        predictions["anomaly_score"] = set2_scores

        predictions.to_csv(
            OUTPUT_DIR / f"{sensor_id}_set2_predictions.csv",
            index=False
        )

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "dc_corrected_model_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("DC-CORRECTED MODEL SUMMARY")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nExperiment completed!")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
