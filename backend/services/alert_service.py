
import pandas as pd

from backend.digital_twin.bearing_condition import (
    calculate_sensor_condition,
    aggregate_bearing_condition,
)

ROLLING_WINDOW = 50
MAX_GAP_MINUTES = 30

WARNING_RATE = 0.30
CRITICAL_RATE = 0.60
WARNING_CONSECUTIVE = 5
CRITICAL_CONSECUTIVE = 10


def generate_maintenance_alerts(predictions: pd.DataFrame):
    """Generate historical warning and critical alert events."""

    required = {
        "timestamp",
        "bearing_id",
        "sensor_id",
        "anomaly_score",
        "is_anomaly",
    }

    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = predictions.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values(
        ["bearing_id", "sensor_id", "timestamp"]
    )

    alerts = []

    for bearing_id, bearing_df in data.groupby("bearing_id"):

        sensor_conditions = {}

        for sensor_id, sensor_df in bearing_df.groupby("sensor_id"):
            sensor_conditions[sensor_id] = calculate_sensor_condition(
                predictions=sensor_df,
                sensor_id=sensor_id,
                rolling_window=ROLLING_WINDOW,
                max_gap_minutes=MAX_GAP_MINUTES,
            )

        metrics = aggregate_bearing_condition(
            sensor_conditions=sensor_conditions,
            bearing_id=bearing_id,
        )

        if metrics.empty:
            continue

        metrics = metrics.sort_values("timestamp").reset_index(drop=True)

        for _, row in metrics.iterrows():

            rate = row["mean_rolling_anomaly_rate"]
            consecutive = row["max_consecutive_anomalies"]

            if pd.isna(rate):
                continue

            consecutive = (
                int(consecutive)
                if pd.notna(consecutive)
                else 0
            )

            rate = float(rate)

            if (
                rate >= CRITICAL_RATE
                and consecutive >= CRITICAL_CONSECUTIVE
            ):
                severity = "Critical"

            elif (
                rate >= WARNING_RATE
                or consecutive >= WARNING_CONSECUTIVE
            ):
                severity = "Warning"

            else:
                continue

            alerts.append({
                "bearing_id": bearing_id,
                "timestamp": row["timestamp"],
                "severity": severity,
                "mean_anomaly_rate": round(rate * 100, 2),
                "max_anomaly_rate": round(
                    float(row["max_rolling_anomaly_rate"]) * 100, 2
                ) if pd.notna(row["max_rolling_anomaly_rate"]) else None,
                "consecutive_anomalies": consecutive,
                "anomalous_sensors": int(
                    row["anomaly_sensor_count"]
                ),
                "available_sensors": int(
                    row["available_sensor_count"]
                ),
            })

    alerts.sort(
        key=lambda item: item["timestamp"],
        reverse=True,
    )

    return alerts
