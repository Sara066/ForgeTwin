
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILES = {
    "set1": ROOT / "data/processed/ims_set1_sensor_features.csv",
    "set2": ROOT / "data/processed/ml_sensor_agnostic/set2_cleaned/ims_set2_cleaned_features.csv",
    "set3": ROOT / "data/processed/ims_set3_sensor_features.csv",
}

CALIBRATION_FILE = (
    ROOT / "data/processed/ml_sensor_agnostic/"
    "final_calibrated_pipeline/normalisation_calibration.csv"
)

ORIGINAL_MODEL_FILE = (
    ROOT / "ml/saved_models/final_calibrated/"
    "pooled_isolation_forest.joblib"
)

OUTPUT_DIR = (
    ROOT / "data/processed/model_diagnostics/"
    "training_composition_comparison"
)

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

NORMALIZED_FEATURES = [
    f"norm_{feature}" for feature in FEATURES
]

S1_SENSORS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]

TRAIN_FRACTION = 0.80

N_ESTIMATORS = 200
CONTAMINATION = 0.05
RANDOM_STATE = 42


# ============================================================
# 2. FILE VALIDATION
# ============================================================

def validate_file(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")


def load_calibration():

    validate_file(CALIBRATION_FILE)

    calibration = pd.read_csv(CALIBRATION_FILE)

    required = {
        "dataset",
        "sensor_id",
        "feature",
        "baseline_rows",
        "median",
        "final_scale",
    }

    missing = required - set(calibration.columns)

    if missing:
        raise ValueError(
            f"Calibration file missing columns: {sorted(missing)}"
        )

    if calibration.duplicated(
        ["dataset", "sensor_id", "feature"]
    ).any():
        raise ValueError("Duplicate calibration entries found.")

    return calibration


# ============================================================
# 3. LOAD FEATURE DATASETS
# ============================================================

def load_feature_data():

    datasets = {}

    required = {
        "timestamp",
        "filename",
        "bearing_id",
        "sensor_id",
        *FEATURES,
    }

    for dataset, path in FEATURE_FILES.items():

        validate_file(path)

        df = pd.read_csv(path)

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{dataset} missing columns: {sorted(missing)}"
            )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            errors="coerce",
        )

        if df["timestamp"].isna().any():
            raise ValueError(
                f"Invalid timestamps in {dataset}"
            )

        df = df.sort_values(
            ["sensor_id", "timestamp", "filename"]
        ).reset_index(drop=True)

        if df.duplicated(
            ["sensor_id", "timestamp"]
        ).any():
            raise ValueError(
                f"Duplicate sensor timestamps in {dataset}"
            )

        feature_values = df[FEATURES].to_numpy(dtype=float)

        if not np.isfinite(feature_values).all():
            raise ValueError(
                f"Non-finite feature values in {dataset}"
            )

        df["dataset"] = dataset

        datasets[dataset] = df

        print(
            f"Loaded {dataset.upper()}: "
            f"{len(df):,} rows, "
            f"{df['sensor_id'].nunique()} sensors"
        )

    return datasets


# ============================================================
# 4. APPLY EXISTING NORMALISATION
# ============================================================

def normalize_datasets(datasets, calibration):

    normalized = {}

    for dataset, df in datasets.items():

        result = df.copy()

        result["baseline_order"] = -1
        result["baseline_rows"] = 0

        for sensor_id, indices in result.groupby(
            "sensor_id", sort=False
        ).groups.items():

            sensor_indices = list(indices)

            sensor_cal = calibration[
                (calibration["dataset"] == dataset)
                & (calibration["sensor_id"] == sensor_id)
            ].copy()

            if len(sensor_cal) != len(FEATURES):
                raise ValueError(
                    f"Incomplete calibration for "
                    f"{dataset} {sensor_id}"
                )

            sensor_cal = sensor_cal.set_index("feature")

            if set(sensor_cal.index) != set(FEATURES):
                raise ValueError(
                    f"Incorrect feature calibration for "
                    f"{dataset} {sensor_id}"
                )

            baseline_counts = (
                sensor_cal["baseline_rows"].unique()
            )

            if len(baseline_counts) != 1:
                raise ValueError(
                    f"Inconsistent baseline counts for "
                    f"{dataset} {sensor_id}"
                )

            baseline_count = int(baseline_counts[0])

            if baseline_count <= 0:
                raise ValueError(
                    f"Invalid baseline count for "
                    f"{dataset} {sensor_id}"
                )

            if len(sensor_indices) <= baseline_count:
                raise ValueError(
                    f"Insufficient rows for "
                    f"{dataset} {sensor_id}"
                )

            result.loc[
                sensor_indices, "baseline_rows"
            ] = baseline_count

            result.loc[
                sensor_indices, "baseline_order"
            ] = np.arange(len(sensor_indices))

            for feature in FEATURES:

                median = float(
                    sensor_cal.loc[feature, "median"]
                )

                scale = float(
                    sensor_cal.loc[feature, "final_scale"]
                )

                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(
                        f"Invalid scale for "
                        f"{dataset} {sensor_id} {feature}"
                    )

                result.loc[
                    sensor_indices, f"norm_{feature}"
                ] = (
                    result.loc[sensor_indices, feature]
                    - median
                ) / scale

        if not np.isfinite(
            result[NORMALIZED_FEATURES].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Non-finite normalized features in {dataset}"
            )

        normalized[dataset] = result

    return normalized


# ============================================================
# 5. BUILD SET1 TRAINING AND HOLDOUT SPLITS
# ============================================================

def build_set1_training_data(set1):

    all_sensor_training = []
    s1_training = []
    test_parts = []

    for sensor_id, group in set1.groupby(
        "sensor_id", sort=True
    ):

        group = group.sort_values(
            ["timestamp", "filename"]
        ).reset_index(drop=True)

        baseline_count = int(
            group["baseline_rows"].iloc[0]
        )

        baseline = group.iloc[:baseline_count].copy()

        evaluation = group.iloc[baseline_count:].copy()

        split_index = int(
            np.floor(baseline_count * TRAIN_FRACTION)
        )

        training = baseline.iloc[:split_index].copy()

        heldout_baseline = baseline.iloc[split_index:].copy()

        if training.empty or heldout_baseline.empty:
            raise ValueError(
                f"Invalid split for {sensor_id}"
            )

        all_sensor_training.append(training)

        if sensor_id in S1_SENSORS:
            s1_training.append(training)

        heldout_baseline["phase"] = "baseline_holdout"

        evaluation["phase"] = "evaluation"

        test_parts.extend([
            heldout_baseline,
            evaluation,
        ])

        print(
            f"{sensor_id}: "
            f"baseline={baseline_count}, "
            f"train={len(training)}, "
            f"held-out={len(heldout_baseline)}, "
            f"evaluation={len(evaluation)}"
        )

    all8_train = pd.concat(
        all_sensor_training,
        ignore_index=True,
    )

    s1_train = pd.concat(
        s1_training,
        ignore_index=True,
    )

    set1_test = pd.concat(
        test_parts,
        ignore_index=True,
    )

    return all8_train, s1_train, set1_test


# ============================================================
# 6. BUILD COMMON TEST DATA
# ============================================================

def build_test_data(normalized, set1_test):

    test_parts = [set1_test.copy()]

    for dataset in ["set2", "set3"]:

        df = normalized[dataset].copy()

        baseline_mask = (
            df["baseline_order"] < df["baseline_rows"]
        )

        df["phase"] = np.where(
            baseline_mask,
            "baseline",
            "evaluation",
        )

        test_parts.append(df)

    test = pd.concat(
        test_parts,
        ignore_index=True,
    )

    test = test.sort_values(
        ["dataset", "sensor_id", "timestamp"]
    ).reset_index(drop=True)

    return test


# ============================================================
# 7. MODEL INPUT
# ============================================================

def get_model_input(df):

    # The model receives normalized values but uses the
    # original feature names expected during model fitting.
    X = df[NORMALIZED_FEATURES].copy()

    X.columns = FEATURES

    return X.astype(float)


# ============================================================
# 8. TRAIN ALTERNATIVE MODELS
# ============================================================

def train_model(training_df, model_name):

    X_train = get_model_input(training_df)

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train)

    print(
        f"{model_name}: "
        f"trained on {len(X_train):,} rows"
    )

    return model


# ============================================================
# 9. GENERATE PREDICTIONS
# ============================================================

def predict(model, test_df, model_name):

    X = get_model_input(test_df)

    # Verify feature names match the fitted model.
    if hasattr(model, "feature_names_in_"):

        expected = list(model.feature_names_in_)

        if list(X.columns) != expected:
            raise ValueError(
                f"Feature mismatch for {model_name}. "
                f"Expected {expected}, received {list(X.columns)}"
            )

    scores = -model.decision_function(X)

    flags = model.predict(X) == -1

    result = test_df[
        [
            "dataset",
            "timestamp",
            "filename",
            "bearing_id",
            "sensor_id",
            "phase",
        ]
    ].copy()

    result["model"] = model_name

    result["anomaly_score"] = scores

    result["is_anomaly"] = flags

    return result


# ============================================================
# 10. CREATE SUMMARY
# ============================================================

def create_summary(predictions):

    summary = (
        predictions
        .groupby(
            [
                "model",
                "dataset",
                "sensor_id",
                "phase",
            ],
            as_index=False,
        )
        .agg(
            total_readings=("is_anomaly", "size"),
            anomalies=("is_anomaly", "sum"),
            mean_anomaly_score=("anomaly_score", "mean"),
            median_anomaly_score=("anomaly_score", "median"),
        )
    )

    summary["anomaly_rate_pct"] = (
        summary["anomalies"]
        / summary["total_readings"]
        * 100
    )

    return summary


# ============================================================
# 11. SAVE TRAINING INFORMATION
# ============================================================

def create_training_information(
    all8_train,
    s1_train,
):

    return pd.DataFrame([
        {
            "model": "original_full_baseline",
            "training_rows": 3448,
            "sensors": 8,
            "description": (
                "Existing model trained on full Set1 baseline"
            ),
        },
        {
            "model": "all8_retrained",
            "training_rows": len(all8_train),
            "sensors": 8,
            "description": (
                "First 80 percent of each Set1 sensor baseline"
            ),
        },
        {
            "model": "s1_only",
            "training_rows": len(s1_train),
            "sensors": 4,
            "description": (
                "First 80 percent of four Set1 S1 sensor baselines"
            ),
        },
    ])


# ============================================================
# 12. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading calibration...")

    calibration = load_calibration()

    print("\nLoading feature datasets...")

    datasets = load_feature_data()

    print("\nApplying existing normalisation...")

    normalized = normalize_datasets(
        datasets,
        calibration,
    )

    print("\nCreating Set1 training and holdout splits...")

    all8_train, s1_train, set1_test = (
        build_set1_training_data(normalized["set1"])
    )

    print("\nBuilding common test dataset...")

    test_df = build_test_data(
        normalized,
        set1_test,
    )

    print(
        f"\nTotal test rows: {len(test_df):,}"
    )

    # --------------------------------------------------------
    # Load original reference model
    # --------------------------------------------------------

    print("\nLoading original model...")

    validate_file(ORIGINAL_MODEL_FILE)

    original_model = joblib.load(
        ORIGINAL_MODEL_FILE
    )

    # --------------------------------------------------------
    # Train alternative models
    # --------------------------------------------------------

    print("\nTraining all-eight-sensor model...")

    all8_model = train_model(
        all8_train,
        "all8_retrained",
    )

    print("\nTraining S1-only model...")

    s1_model = train_model(
        s1_train,
        "s1_only",
    )

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    predictions = []

    predictions.append(
        predict(
            original_model,
            test_df,
            "original_full_baseline",
        )
    )

    predictions.append(
        predict(
            all8_model,
            test_df,
            "all8_retrained",
        )
    )

    predictions.append(
        predict(
            s1_model,
            test_df,
            "s1_only",
        )
    )

    all_predictions = pd.concat(
        predictions,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Generate summaries
    # --------------------------------------------------------

    print("\nGenerating summaries...")

    summary = create_summary(
        all_predictions
    )

    training_info = create_training_information(
        all8_train,
        s1_train,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    all_predictions.to_csv(
        OUTPUT_DIR / "composition_predictions.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "composition_summary.csv",
        index=False,
    )

    training_info.to_csv(
        OUTPUT_DIR / "training_information.csv",
        index=False,
    )

    joblib.dump(
        all8_model,
        OUTPUT_DIR / "all8_retrained_model.joblib",
    )

    joblib.dump(
        s1_model,
        OUTPUT_DIR / "s1_only_model.joblib",
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("TRAINING COMPOSITION COMPARISON COMPLETED")

    print("=" * 75)

    print("\nTraining information:")

    print(
        training_info.to_string(index=False)
    )

    print("\nBaseline anomaly rates:")

    baseline_summary = summary[
        summary["phase"].isin([
            "baseline_holdout",
            "baseline",
        ])
    ]

    print(
        baseline_summary[
            [
                "model",
                "dataset",
                "sensor_id",
                "phase",
                "anomaly_rate_pct",
            ]
        ].to_string(index=False)
    )

    print("\nEvaluation-period anomaly rates:")

    evaluation_summary = summary[
        summary["phase"] == "evaluation"
    ]

    print(
        evaluation_summary[
            [
                "model",
                "dataset",
                "sensor_id",
                "anomaly_rate_pct",
            ]
        ].to_string(index=False)
    )

    print("\nOutput directory:")

    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
