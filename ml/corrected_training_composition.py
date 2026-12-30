
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILES = {
    "set1": PROJECT_ROOT / "data/processed/ims_set1_sensor_features.csv",
    "set2": (
        PROJECT_ROOT
        / "data/processed/ml_sensor_agnostic/set2_cleaned/"
        / "ims_set2_cleaned_features.csv"
    ),
    "set3": PROJECT_ROOT / "data/processed/ims_set3_sensor_features.csv",
}

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/processed/model_diagnostics/"
    / "corrected_training_composition"
)

MODEL_DIR = PROJECT_ROOT / "ml/saved_models/experiments"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

BASELINE_FRACTION = 0.20
TRAIN_FRACTION_OF_BASELINE = 0.80

MODEL_PARAMETERS = {
    "n_estimators": 200,
    "contamination": 0.05,
    "random_state": 42,
    "n_jobs": -1,
}


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_dataset(dataset_name, file_path):
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing feature file: {file_path}"
        )

    data = pd.read_csv(file_path)

    required_columns = [
        "timestamp",
        "filename",
        "bearing_id",
        "sensor_id",
        *FEATURES,
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name}: missing columns {missing}"
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    if data["timestamp"].isna().any():
        raise ValueError(
            f"{dataset_name}: invalid timestamps found"
        )

    for feature in FEATURES:
        data[feature] = pd.to_numeric(
            data[feature],
            errors="coerce"
        )

    if data[FEATURES].isna().any().any():
        raise ValueError(
            f"{dataset_name}: missing feature values found"
        )

    if not np.isfinite(
        data[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{dataset_name}: infinite feature values found"
        )

    if data.duplicated(
        subset=["timestamp", "sensor_id"]
    ).any():
        raise ValueError(
            f"{dataset_name}: duplicate sensor timestamps found"
        )

    data["dataset"] = dataset_name

    data = data.sort_values(
        ["sensor_id", "timestamp"]
    ).reset_index(drop=True)

    return data


datasets = {}

for name, path in DATA_FILES.items():
    datasets[name] = load_dataset(name, path)

    print(
        f"{name}: {len(datasets[name])} rows, "
        f"{datasets[name]['sensor_id'].nunique()} sensors"
    )


# ============================================================
# 3. CALIBRATION FUNCTIONS
# ============================================================

def calculate_calibration(baseline_df):
    calibration = {}

    for feature in FEATURES:
        values = baseline_df[feature].to_numpy(dtype=float)

        median = np.median(values)

        mad = np.median(
            np.abs(values - median)
        )

        scaled_mad = 1.4826 * mad
        scale_floor = 0.05 * abs(median)

        scale = max(
            scaled_mad,
            scale_floor,
            1e-10
        )

        calibration[feature] = {
            "median": median,
            "scaled_mad": scaled_mad,
            "scale_floor": scale_floor,
            "scale": scale,
        }

    return calibration


def normalize_dataframe(data, calibration):
    normalized = data.copy()

    for feature in FEATURES:
        median = calibration[feature]["median"]
        scale = calibration[feature]["scale"]

        normalized[feature] = (
            normalized[feature] - median
        ) / scale

    return normalized


# ============================================================
# 4. SPLIT SET1 BASELINE WITHOUT LEAKAGE
# ============================================================

set1 = datasets["set1"]

training_parts = []
set1_holdout_parts = []
set1_evaluation_parts = []

calibration_rows = []
training_information = []

set1_calibrations = {}

for sensor_id, sensor_df in set1.groupby("sensor_id"):

    sensor_df = sensor_df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    total_rows = len(sensor_df)

    baseline_count = int(
        total_rows * BASELINE_FRACTION
    )

    baseline_df = sensor_df.iloc[
        :baseline_count
    ].copy()

    train_count = int(
        baseline_count * TRAIN_FRACTION_OF_BASELINE
    )

    train_df = baseline_df.iloc[
        :train_count
    ].copy()

    holdout_df = baseline_df.iloc[
        train_count:
    ].copy()

    evaluation_df = sensor_df.iloc[
        baseline_count:
    ].copy()

    if len(train_df) == 0 or len(holdout_df) == 0:
        raise ValueError(
            f"Not enough baseline data for {sensor_id}"
        )

    # Calibration is calculated ONLY from training rows.
    calibration = calculate_calibration(train_df)

    set1_calibrations[sensor_id] = calibration

    train_normalized = normalize_dataframe(
        train_df,
        calibration
    )

    holdout_normalized = normalize_dataframe(
        holdout_df,
        calibration
    )

    evaluation_normalized = normalize_dataframe(
        evaluation_df,
        calibration
    )

    training_parts.append(train_normalized)
    set1_holdout_parts.append(holdout_normalized)
    set1_evaluation_parts.append(evaluation_normalized)

    training_information.append({
        "dataset": "set1",
        "sensor_id": sensor_id,
        "total_rows": total_rows,
        "baseline_rows": baseline_count,
        "training_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "evaluation_rows": len(evaluation_df),
    })

    for feature in FEATURES:
        calibration_rows.append({
            "dataset": "set1",
            "sensor_id": sensor_id,
            "feature": feature,
            **calibration[feature],
        })


set1_training = pd.concat(
    training_parts,
    ignore_index=True
)

set1_holdout = pd.concat(
    set1_holdout_parts,
    ignore_index=True
)

set1_evaluation = pd.concat(
    set1_evaluation_parts,
    ignore_index=True
)

print("\nSet1 split:")
print("Training rows:", len(set1_training))
print("Holdout rows:", len(set1_holdout))
print("Evaluation rows:", len(set1_evaluation))


# ============================================================
# 5. TRAIN ALL8 AND S1-ONLY MODELS
# ============================================================

all8_training = set1_training.copy()

s1_training = set1_training[
    set1_training["sensor_id"].str.endswith("_S1")
].copy()

if len(all8_training) != 2752:
    print(
        "WARNING: All8 training rows differ from "
        "the expected 2752. Check the input data."
    )

if len(s1_training) != 1376:
    print(
        "WARNING: S1-only training rows differ from "
        "the expected 1376. Check the input data."
    )

all8_model = IsolationForest(**MODEL_PARAMETERS)
s1_only_model = IsolationForest(**MODEL_PARAMETERS)

all8_model.fit(all8_training[FEATURES])
s1_only_model.fit(s1_training[FEATURES])

joblib.dump(
    all8_model,
    MODEL_DIR / "corrected_all8_model.joblib"
)

joblib.dump(
    s1_only_model,
    MODEL_DIR / "corrected_s1_only_model.joblib"
)

print("\nModels trained successfully.")
print("All8 training rows:", len(all8_training))
print("S1-only training rows:", len(s1_training))


# ============================================================
# 6. NORMALIZE SET2 AND SET3 USING THEIR OWN BASELINES
# ============================================================

def normalize_cross_dataset(data, dataset_name):

    normalized_parts = []

    for sensor_id, sensor_df in data.groupby("sensor_id"):

        sensor_df = sensor_df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        baseline_count = int(
            len(sensor_df) * BASELINE_FRACTION
        )

        if baseline_count < 1:
            raise ValueError(
                f"{dataset_name}/{sensor_id}: "
                "not enough recordings for calibration"
            )

        baseline_df = sensor_df.iloc[
            :baseline_count
        ].copy()

        calibration = calculate_calibration(
            baseline_df
        )

        normalized_sensor = normalize_dataframe(
            sensor_df,
            calibration
        )

        # Explicitly label calibration vs evaluation.
        normalized_sensor["phase"] = "cross_dataset"
        normalized_sensor.iloc[
            :baseline_count,
            normalized_sensor.columns.get_loc("phase")
        ] = "calibration"

        normalized_parts.append(normalized_sensor)

        for feature in FEATURES:
            calibration_rows.append({
                "dataset": dataset_name,
                "sensor_id": sensor_id,
                "feature": feature,
                **calibration[feature],
            })

        print(
            f"{dataset_name}/{sensor_id}: "
            f"{baseline_count} calibration rows, "
            f"{len(sensor_df) - baseline_count} evaluation rows"
        )

    return pd.concat(
        normalized_parts,
        ignore_index=True
    )


set2_normalized = normalize_cross_dataset(
    datasets["set2"],
    "set2"
)

set3_normalized = normalize_cross_dataset(
    datasets["set3"],
    "set3"
)


# ============================================================
# 7. PREPARE EVALUATION DATA
# ============================================================

set1_holdout["phase"] = "holdout"
set1_evaluation["phase"] = "evaluation"

evaluation_data = pd.concat(
    [
        set1_holdout,
        set1_evaluation,
        set2_normalized,
        set3_normalized,
    ],
    ignore_index=True
)


# ============================================================
# 8. PREDICTION FUNCTION
# ============================================================

def generate_predictions(model, data, model_name):

    result = data.copy()

    X = result[FEATURES]

    result["anomaly_score"] = (
        -model.decision_function(X)
    )

    result["is_anomaly"] = (
        model.predict(X) == -1
    )

    result["model"] = model_name

    return result


all8_predictions = generate_predictions(
    all8_model,
    evaluation_data,
    "all8_retrained"
)

s1_predictions = generate_predictions(
    s1_only_model,
    evaluation_data,
    "s1_only"
)

predictions = pd.concat(
    [
        all8_predictions,
        s1_predictions,
    ],
    ignore_index=True
)


# ============================================================
# 9. ADD EARLY / MIDDLE / LATE STAGES
# ============================================================

def assign_stages(data):

    result = data.copy()
    result["stage"] = "not_applicable"

    evaluation_mask = (
        (
            (result["dataset"] == "set1")
            & (result["phase"] == "evaluation")
        )
        |
        (
            result["dataset"].isin(["set2", "set3"])
            & (result["phase"] == "cross_dataset")
        )
    )

    for (_, _), indices in (
        result[evaluation_mask]
        .groupby(["dataset", "sensor_id"])
        .groups.items()
    ):

        ordered_indices = sorted(
            list(indices),
            key=lambda idx: result.loc[idx, "timestamp"]
        )

        chunks = np.array_split(
            ordered_indices,
            3
        )

        for stage_name, chunk in zip(
            ["early", "middle", "late"],
            chunks
        ):

            result.loc[
                list(chunk),
                "stage"
            ] = stage_name

    return result


predictions = assign_stages(predictions)


# ============================================================
# 10. CREATE SUMMARY TABLES
# ============================================================

baseline_summary = (
    predictions[
        (predictions["dataset"] == "set1")
        & (predictions["phase"] == "holdout")
    ]
    .groupby(
        ["model", "dataset", "sensor_id"]
    )["is_anomaly"]
    .mean()
    .mul(100)
    .reset_index(name="anomaly_rate_percent")
)

stage_summary = (
    predictions[
        predictions["stage"].isin(
            ["early", "middle", "late"]
        )
    ]
    .groupby(
        ["model", "dataset", "sensor_id", "stage"]
    )["is_anomaly"]
    .mean()
    .mul(100)
    .reset_index(name="anomaly_rate_percent")
)

overall_summary = (
    predictions
    .groupby(
        ["model", "dataset", "sensor_id", "phase"]
    )["is_anomaly"]
    .mean()
    .mul(100)
    .reset_index(name="anomaly_rate_percent")
)


# ============================================================
# 11. VALIDATE PHASE LABELS
# ============================================================

for dataset_name in ["set2", "set3"]:

    dataset_rows = predictions[
        (predictions["dataset"] == dataset_name)
        & (predictions["model"] == "all8_retrained")
    ]

    if dataset_rows.empty:
        raise ValueError(
            f"No predictions found for {dataset_name}"
        )

    for sensor_id, sensor_rows in dataset_rows.groupby("sensor_id"):

        calibration_count = (
            sensor_rows["phase"] == "calibration"
        ).sum()

        evaluation_count = (
            sensor_rows["phase"] == "cross_dataset"
        ).sum()

        if calibration_count == 0 or evaluation_count == 0:
            raise ValueError(
                f"Invalid phase split for "
                f"{dataset_name}/{sensor_id}"
            )

        print(
            f"Phase check {dataset_name}/{sensor_id}: "
            f"calibration={calibration_count}, "
            f"evaluation={evaluation_count}"
        )


# ============================================================
# 12. SAVE OUTPUTS
# ============================================================

predictions.to_csv(
    OUTPUT_DIR / "all_predictions.csv",
    index=False
)

baseline_summary.to_csv(
    OUTPUT_DIR / "holdout_summary.csv",
    index=False
)

stage_summary.to_csv(
    OUTPUT_DIR / "stage_wise_comparison.csv",
    index=False
)

overall_summary.to_csv(
    OUTPUT_DIR / "overall_summary.csv",
    index=False
)

pd.DataFrame(calibration_rows).to_csv(
    OUTPUT_DIR / "calibration_parameters.csv",
    index=False
)

pd.DataFrame(training_information).to_csv(
    OUTPUT_DIR / "training_information.csv",
    index=False
)


# ============================================================
# 13. PRINT IMPORTANT RESULTS
# ============================================================

print("\n========== TRAINING INFORMATION ==========")
print(
    pd.DataFrame(training_information).to_string(
        index=False
    )
)

print("\n========== SET1 HOLDOUT ANOMALY RATES ==========")
print(baseline_summary.to_string(index=False))

print("\n========== STAGE-WISE ANOMALY RATES ==========")
print(stage_summary.to_string(index=False))

print("\n========== OVERALL SUMMARY ==========")
print(overall_summary.to_string(index=False))

print("\nCorrected experiment completed.")
print("Outputs saved to:", OUTPUT_DIR)
print("Models saved to:", MODEL_DIR)
