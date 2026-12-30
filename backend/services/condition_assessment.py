
from pathlib import Path

import pandas as pd

from backend.digital_twin.bearing_condition import (
    calculate_sensor_condition,
    aggregate_bearing_condition,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROLLING_WINDOW = 50
MAX_RECORDING_GAP_MINUTES = 30

# Provisional thresholds: not validated failure thresholds.
WARNING_ANOMALY_RATE = 0.30
CRITICAL_ANOMALY_RATE = 0.60

WARNING_CONSECUTIVE_ANOMALIES = 5
CRITICAL_CONSECUTIVE_ANOMALIES = 10


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and standardise model predictions.

    Expected columns:
        timestamp
        sensor_id
        bearing_id
        anomaly_score
        anomaly OR is_anomaly
    """

    required = [
        "timestamp",
        "sensor_id",
        "bearing_id",
        "anomaly_score",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df.copy()

    if "is_anomaly" in data.columns:
        flag_column = "is_anomaly"
    elif "anomaly" in data.columns:
        flag_column = "anomaly"
    else:
        raise ValueError(
            "Missing anomaly or is_anomaly column."
        )

    data = data.rename(
        columns={flag_column: "is_anomaly"}
    )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
    )

    data["anomaly_score"] = pd.to_numeric(
        data["anomaly_score"],
        errors="coerce",
    )

    if data["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found.")

    if data["anomaly_score"].isna().any():
        raise ValueError("Invalid anomaly scores found.")

    if data["sensor_id"].isna().any():
        raise ValueError("Missing sensor IDs found.")

    if data["bearing_id"].isna().any():
        raise ValueError("Missing bearing IDs found.")

    if data["is_anomaly"].isna().any():
        raise ValueError("Missing anomaly flags found.")

    if data["is_anomaly"].dtype == object:
        data["is_anomaly"] = (
            data["is_anomaly"]
            .astype(str)
            .str.lower()
            .map({
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0,
            })
        )

    if data["is_anomaly"].isna().any():
        raise ValueError("Invalid anomaly flags found.")

    if not data["is_anomaly"].isin([0, 1]).all():
        raise ValueError(
            "Anomaly flags must contain only 0 and 1."
        )

    data["is_anomaly"] = data["is_anomaly"].astype(int)

    data["sensor_id"] = data["sensor_id"].astype(str)
    data["bearing_id"] = data["bearing_id"].astype(str)

    data = data.sort_values(
        ["bearing_id", "sensor_id", "timestamp"]
    ).reset_index(drop=True)

    # Duplicate timestamps are checked per sensor,
    # not globally across the bearing.
    duplicates = data.duplicated(
        ["bearing_id", "sensor_id", "timestamp"]
    )

    if duplicates.any():
        raise ValueError(
            "Duplicate timestamps found for a sensor."
        )

    return data


# ============================================================
# CONDITION CLASSIFICATION
# ============================================================

def determine_bearing_condition(latest: pd.Series) -> dict:
    """
    Classify bearing condition using aggregated sensor evidence.

    A bearing needs at least one complete rolling window
    before it can be classified Healthy, Warning or Critical.
    """

    available_count = int(
        latest["available_sensor_count"]
    )

    if available_count == 0:
        return {
            "status": "Unavailable",
            "recommendation": (
                "No valid sensor readings are available. "
                "Check sensor connectivity and data ingestion."
            ),
        }

    rolling_rate = latest["mean_rolling_anomaly_rate"]

    # Readings exist, but no sensor has completed its
    # required rolling window.
    if pd.isna(rolling_rate):
        return {
            "status": "Insufficient Data",
            "recommendation": (
                "Insufficient monitoring history for a reliable "
                "condition assessment. Continue collecting readings."
            ),
        }

    consecutive = latest["max_consecutive_anomalies"]

    if pd.isna(consecutive):
        consecutive = 0

    consecutive = int(consecutive)

    if (
        rolling_rate >= CRITICAL_ANOMALY_RATE
        and consecutive >= CRITICAL_CONSECUTIVE_ANOMALIES
    ):
        return {
            "status": "Critical",
            "recommendation": (
                "Persistent abnormal vibration evidence detected. "
                "Arrange an immediate inspection and assess whether "
                "maintenance or shutdown is necessary."
            ),
        }

    if (
        rolling_rate >= WARNING_ANOMALY_RATE
        or consecutive >= WARNING_CONSECUTIVE_ANOMALIES
    ):
        return {
            "status": "Warning",
            "recommendation": (
                "Unusual vibration behaviour detected. "
                "Increase monitoring frequency and schedule "
                "a bearing inspection."
            ),
        }

    return {
        "status": "Healthy",
        "recommendation": (
            "No sustained abnormal behaviour detected under the "
            "current assessment thresholds. Continue routine monitoring."
        ),
    }


# ============================================================
# SINGLE BEARING ASSESSMENT
# ============================================================

def assess_bearing(
    df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:

    data = prepare_predictions(df)

    bearing_ids = data["bearing_id"].unique()

    if len(bearing_ids) != 1:
        raise ValueError(
            "assess_bearing expects readings for exactly one bearing."
        )

    bearing_id = bearing_ids[0]

    sensor_conditions = {}

    for sensor_id, sensor_df in data.groupby("sensor_id"):

        sensor_conditions[sensor_id] = calculate_sensor_condition(
            predictions=sensor_df,
            sensor_id=sensor_id,
            rolling_window=ROLLING_WINDOW,
            max_gap_minutes=MAX_RECORDING_GAP_MINUTES,
        )

    bearing_metrics = aggregate_bearing_condition(
        sensor_conditions=sensor_conditions,
        bearing_id=bearing_id,
    )

    if bearing_metrics.empty:
        raise ValueError("No bearing metrics could be calculated.")

    latest = bearing_metrics.iloc[-1]

    condition = determine_bearing_condition(latest)

    # Find the most recent normal reading across available sensors.
    normal_records = data[
        data["is_anomaly"] == 0
    ]

    last_normal_timestamp = (
        normal_records["timestamp"].max()
        if not normal_records.empty
        else None
    )

    minutes_since_normal = None

    if last_normal_timestamp is not None:
        minutes_since_normal = (
            latest["timestamp"] - last_normal_timestamp
        ).total_seconds() / 60

    rolling_rate = latest["mean_rolling_anomaly_rate"]

    assessment = {
        "bearing_id": bearing_id,
        "last_updated": latest["timestamp"],
        "status": condition["status"],
        "available_sensor_count": int(
            latest["available_sensor_count"]
        ),
        "anomaly_sensor_count": int(
            latest["anomaly_sensor_count"]
        ),
        "anomaly_sensor_fraction": (
            round(float(latest["anomaly_sensor_fraction"]), 4)
            if pd.notna(latest["anomaly_sensor_fraction"])
            else None
        ),
        "mean_rolling_anomaly_rate": (
            round(float(rolling_rate) * 100, 2)
            if pd.notna(rolling_rate)
            else None
        ),
        "max_rolling_anomaly_rate": (
            round(
                float(latest["max_rolling_anomaly_rate"]) * 100,
                2,
            )
            if pd.notna(latest["max_rolling_anomaly_rate"])
            else None
        ),
        "max_consecutive_anomalies": (
            int(latest["max_consecutive_anomalies"])
            if pd.notna(latest["max_consecutive_anomalies"])
            else 0
        ),
        "last_normal_timestamp": last_normal_timestamp,
        "minutes_since_last_normal": (
            round(minutes_since_normal, 2)
            if minutes_since_normal is not None
            else None
        ),
        "recommendation": condition["recommendation"],
        "thresholds_are_provisional": True,
    }

    return assessment, bearing_metrics


# ============================================================
# MULTI-BEARING ASSESSMENT
# ============================================================

def assess_all_bearings(
    predictions: pd.DataFrame,
) -> list[dict]:
    """
    Assess all bearings from one combined prediction DataFrame.

    The DataFrame must contain bearing_id and sensor_id.
    """

    data = prepare_predictions(predictions)

    assessments = []

    for bearing_id, bearing_df in data.groupby("bearing_id"):

        assessment, _ = assess_bearing(bearing_df)
        assessments.append(assessment)

    return assessments


# ============================================================
# CSV DIRECTORY ASSESSMENT
# ============================================================

def assess_prediction_directory(
    prediction_directory: str,
) -> list[dict]:
    """
    Read prediction CSV files from a directory.

    Files must contain bearing_id, sensor_id, timestamp,
    anomaly_score and anomaly/is_anomaly.
    """

    directory = Path(prediction_directory)

    if not directory.exists():
        raise FileNotFoundError(directory)

    csv_files = sorted(directory.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No prediction CSV files found in {directory}"
        )

    frames = [
        pd.read_csv(file_path)
        for file_path in csv_files
    ]

    predictions = pd.concat(
        frames,
        ignore_index=True,
    )

    return assess_all_bearings(predictions)
