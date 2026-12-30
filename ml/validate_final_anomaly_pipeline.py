
"""
ForgeTwin: Final Calibrated Anomaly Detection Pipeline

Methodology:
1. Load Set 1, Set 2 and Set 3 sensor features.
2. Calibrate each sensor using its own first 20% of recordings.
3. Apply median/MAD normalisation.
4. Train one pooled Isolation Forest on Set 1 baseline only.
5. Freeze the model and evaluate all three datasets.
6. Calculate stage-wise anomaly rates on evaluation recordings.
7. Calculate gap-aware rolling anomaly rates and sustained alarms.
8. Save models, predictions and evaluation reports.

Important:
- Set 2 and Set 3 are calibrated using their own initial baselines.
- The Isolation Forest is never retrained on Set 2 or Set 3.
- Anomaly detection does not establish physical failure.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"

PATHS = {
    "set1": DATA / "ims_set1_sensor_features.csv",

    "set2": (
        DATA
        / "ml_sensor_agnostic"
        / "set2_cleaned"
        / "ims_set2_cleaned_features.csv"
    ),

    "set3": DATA / "ims_set3_sensor_features.csv",
}

OUTPUT = (
    DATA
    / "ml_sensor_agnostic"
    / "final_calibrated_pipeline"
)

MODEL_DIR = (
    ROOT
    / "ml"
    / "saved_models"
    / "final_calibrated"
)

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

BASELINE_FRACTION = 0.20

# Isolation Forest parameters
N_ESTIMATORS = 200
CONTAMINATION = 0.05
RANDOM_STATE = 42

# Sustained alarm parameters
ROLLING_WINDOW = 50
ALARM_RATE = 0.50
CONSECUTIVE_WINDOWS = 3

# Timestamp gap handling
MAX_GAP_MINUTES = 30


# ==================================================
# 2. LOAD AND VALIDATE DATA
# ==================================================

def load_dataset(name, path):

    print(f"\nLoading {name}...")

    if not path.exists():
        raise FileNotFoundError(
            f"{name} dataset not found: {path}"
        )

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"]
    )

    required_columns = (
        ["timestamp", "sensor_id"] + FEATURES
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing columns: {missing}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            f"{name}: missing values detected."
        )

    feature_values = df[FEATURES].to_numpy()

    if not np.isfinite(feature_values).all():
        raise ValueError(
            f"{name}: non-finite feature values detected."
        )

    df = df.sort_values(
        ["sensor_id", "timestamp"]
    ).reset_index(drop=True)

    if df.duplicated(
        ["sensor_id", "timestamp"]
    ).any():

        raise ValueError(
            f"{name}: duplicate sensor timestamps detected."
        )

    print(f"  Recordings: {df['timestamp'].nunique()}")
    print(f"  Sensors: {df['sensor_id'].nunique()}")
    print(f"  Feature rows: {len(df)}")

    return df


# ==================================================
# 3. PER-SENSOR BASELINE NORMALISATION
# ==================================================

def normalise_dataset(name, df):

    print(f"\nNormalising {name}...")

    parts = []
    calibration_rows = []

    for sensor_id, group in df.groupby(
        "sensor_id",
        sort=True
    ):

        group = group.sort_values(
            "timestamp"
        ).copy()

        # First 20% of this sensor's recordings
        n = int(
            len(group) * BASELINE_FRACTION
        )

        if n < 2:
            raise ValueError(
                f"{name}/{sensor_id}: "
                "insufficient baseline recordings."
            )

        baseline = group[FEATURES].iloc[:n]

        # Baseline median
        median = baseline.median()

        # Scaled MAD
        mad = (
            (baseline - median)
            .abs()
            .median()
            * 1.4826
        )

        # Minimum scale floor
        scale_floor = 0.05 * median.abs()

        scale = pd.concat(
            [mad, scale_floor],
            axis=1
        ).max(axis=1)

        # Numerical safety floor
        scale = scale.clip(lower=1e-10)

        if not np.isfinite(
            scale.to_numpy()
        ).all():

            raise ValueError(
                f"{name}/{sensor_id}: "
                "invalid normalisation scale."
            )

        # Save calibration information
        for feature in FEATURES:

            calibration_rows.append({

                "dataset": name,

                "sensor_id": sensor_id,

                "feature": feature,

                "baseline_rows": n,

                "median": median[feature],

                "mad_scaled": mad[feature],

                "scale_floor": scale_floor[feature],

                "final_scale": scale[feature],

                "used_minimum_clip": (
                    scale[feature] <= 1e-10
                ),
            })

        # Normalise all recordings using baseline statistics
        group[FEATURES] = (
            group[FEATURES] - median
        ) / scale

        # Mark baseline recordings
        group["is_baseline"] = False

        group.loc[
            group.index[:n],
            "is_baseline"
        ] = True

        parts.append(group)

        print(
            f"  {sensor_id}: "
            f"{n}/{len(group)} baseline recordings"
        )

    result = pd.concat(
        parts,
        ignore_index=True
    )

    result = result.sort_values(
        ["sensor_id", "timestamp"]
    ).reset_index(drop=True)

    calibration_report = pd.DataFrame(
        calibration_rows
    )

    return result, calibration_report


# ==================================================
# 4. GAP-AWARE TEMPORAL ALARM CALCULATION
# ==================================================

def add_temporal_metrics(group):

    group = group.sort_values(
        "timestamp"
    ).copy()

    # Calculate gaps between consecutive recordings
    time_gap = (
        group["timestamp"]
        .diff()
        .dt.total_seconds()
        / 60
    )

    # Start a new segment after a gap > 30 minutes
    group["segment_id"] = (
        time_gap.isna()
        | (time_gap > MAX_GAP_MINUTES)
    ).cumsum()

    group["rolling_anomaly_rate"] = np.nan

    group["sustained_alarm"] = False

    # Process each continuous timestamp segment separately
    for _, segment in group.groupby(
        "segment_id",
        sort=False
    ):

        rolling = (
            segment["anomaly"]
            .astype(float)
            .rolling(
                window=ROLLING_WINDOW,
                min_periods=ROLLING_WINDOW
            )
            .mean()
        )

        # A window is high when anomaly rate >= 50%
        high = rolling >= ALARM_RATE

        # Require 3 consecutive high rolling windows
        sustained = (
            high.astype(int)
            .rolling(
                window=CONSECUTIVE_WINDOWS,
                min_periods=CONSECUTIVE_WINDOWS
            )
            .sum()
            .eq(CONSECUTIVE_WINDOWS)
        )

        group.loc[
            segment.index,
            "rolling_anomaly_rate"
        ] = rolling

        group.loc[
            segment.index,
            "sustained_alarm"
        ] = sustained

    return group


# ==================================================
# 5. FIRST SUSTAINED ALARM
# ==================================================

def describe_first_alarm(group):

    alarms = group[
        group["sustained_alarm"]
    ]

    if alarms.empty:

        return pd.NaT, np.nan

    first_time = alarms[
        "timestamp"
    ].iloc[0]

    run_end = group[
        "timestamp"
    ].iloc[-1]

    hours_before_end = (
        run_end - first_time
    ).total_seconds() / 3600

    return first_time, hours_before_end


# ==================================================
# 6. STAGE-WISE ANOMALY SUMMARY
# ==================================================

def stage_summary(group, dataset):

    group = group.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    n = len(group)

    third = n // 3

    if third == 0:
        raise ValueError(
            f"{dataset}/{group['sensor_id'].iloc[0]}: "
            "not enough evaluation recordings for three stages."
        )

    # Preserve the original experiment's stage division
    stages = {

        "early": group.iloc[:third],

        "middle": group.iloc[third:-third],

        "late": group.iloc[-third:],
    }

    result = {

        "dataset": dataset,

        "sensor_id": group[
            "sensor_id"
        ].iloc[0],

        "evaluation_recordings": n,
    }

    for stage_name, stage in stages.items():

        result[
            f"{stage_name}_anomaly_rate_pct"
        ] = (
            stage["anomaly"].mean() * 100
            if len(stage)
            else np.nan
        )

    first_alarm, hours = describe_first_alarm(
        group
    )

    result["first_sustained_alarm"] = first_alarm

    result["hours_before_run_end"] = hours

    return result


# ==================================================
# 7. MAIN PIPELINE
# ==================================================

def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    normalised_runs = {}

    calibration_reports = []

    # ----------------------------------------------
    # Load and normalise all datasets
    # ----------------------------------------------

    for name, path in PATHS.items():

        raw = load_dataset(
            name,
            path
        )

        normalised, calibration = normalise_dataset(
            name,
            raw
        )

        normalised_runs[name] = normalised

        calibration_reports.append(
            calibration
        )

    # Save normalisation calibration report
    calibration_report = pd.concat(
        calibration_reports,
        ignore_index=True
    )

    calibration_report.to_csv(
        OUTPUT / "normalisation_calibration.csv",
        index=False
    )

    # ----------------------------------------------
    # Train pooled model on Set 1 baseline only
    # ----------------------------------------------

    set1 = normalised_runs["set1"]

    X_train = set1.loc[
        set1["is_baseline"],
        FEATURES
    ]

    print("\nTraining pooled Isolation Forest...")

    print(
        f"Training rows: {len(X_train)}"
    )

    model = IsolationForest(

        n_estimators=N_ESTIMATORS,

        contamination=CONTAMINATION,

        random_state=RANDOM_STATE,

        n_jobs=-1,
    )

    model.fit(X_train)

    # Save frozen model
    model_path = (
        MODEL_DIR
        / "pooled_isolation_forest.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"Model saved: {model_path}"
    )

    # ----------------------------------------------
    # Evaluate all three datasets
    # ----------------------------------------------

    stage_results = []

    all_predictions = []

    for name, df in normalised_runs.items():

        print(f"\nEvaluating {name}...")

        df = df.copy()

        # Apply the same frozen model to all datasets
        df["anomaly_score"] = (
            -model.decision_function(
                df[FEATURES]
            )
        )

        df["anomaly"] = (
            model.predict(
                df[FEATURES]
            ) == -1
        )

        evaluated_groups = []

        # Process each sensor independently
        for sensor_id, group in df.groupby(
            "sensor_id",
            sort=True
        ):

            group = group.sort_values(
                "timestamp"
            ).copy()

            # Separate baseline and evaluation periods
            baseline_rows = group[
                group["is_baseline"]
            ].copy()

            evaluation = group[
                ~group["is_baseline"]
            ].copy()

            # Calculate temporal metrics only on evaluation data
            evaluation = add_temporal_metrics(
                evaluation
            )

            # Stage-wise anomaly statistics
            summary = stage_summary(
                evaluation,
                name
            )

            stage_results.append(
                summary
            )

            evaluated_groups.append(
                pd.concat(
                    [
                        baseline_rows,
                        evaluation
                    ]
                ).sort_values(
                    "timestamp"
                )
            )

        # Combine sensors for this dataset
        predictions = pd.concat(
            evaluated_groups,
            ignore_index=True
        )

        predictions = predictions.sort_values(
            ["sensor_id", "timestamp"]
        )

        predictions.to_csv(
            OUTPUT / f"{name}_predictions.csv",
            index=False
        )

        all_predictions.append(
            predictions
        )

    # ----------------------------------------------
    # Save consolidated outputs
    # ----------------------------------------------

    summary = pd.DataFrame(
        stage_results
    )

    summary.to_csv(
        OUTPUT / "stage_wise_anomaly_summary.csv",
        index=False
    )

    combined = pd.concat(
        all_predictions,
        ignore_index=True
    )

    combined.to_csv(
        OUTPUT / "all_predictions.csv",
        index=False
    )

    # ----------------------------------------------
    # Print final results
    # ----------------------------------------------

    print("\n")
    print("=" * 75)
    print("FINAL CALIBRATED ANOMALY DETECTION RESULTS")
    print("=" * 75)

    for _, row in summary.iterrows():

        if pd.isna(
            row["hours_before_run_end"]
        ):

            alarm_text = "No sustained alarm"

        else:

            alarm_text = (
                f"{row['first_sustained_alarm']} | "
                f"{row['hours_before_run_end']:.1f} h before run end"
            )

        print(

            f"\n{row['dataset']} | {row['sensor_id']}"

            f"\n  Early:  "
            f"{row['early_anomaly_rate_pct']:.1f}%"

            f"\n  Middle: "
            f"{row['middle_anomaly_rate_pct']:.1f}%"

            f"\n  Late:   "
            f"{row['late_anomaly_rate_pct']:.1f}%"

            f"\n  Alarm:  {alarm_text}"
        )

    print("\n")
    print("=" * 75)
    print("PIPELINE COMPLETED")
    print("=" * 75)

    print("\nOutputs:")
    print(OUTPUT)

    print("\nFrozen model:")
    print(model_path)


# ==================================================
# 8. ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
