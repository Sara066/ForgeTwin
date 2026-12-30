import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from backend.digital_twin.bearing_condition import (
    calculate_sensor_condition,
    aggregate_bearing_condition,
)

from backend.services.condition_assessment import (
    assess_bearing,
)


def make_sensor_data(sensor_id, anomaly_values, start):
    timestamps = pd.date_range(
        start=start,
        periods=len(anomaly_values),
        freq="5min",
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "sensor_id": sensor_id,
        "bearing_id": "B1",
        "anomaly_score": [0.1] * len(anomaly_values),
        "anomaly": anomaly_values,
    })


def test_sensor_rolling_metrics():
    values = [0] * 40 + [1] * 10

    predictions = make_sensor_data(
        "B1_S1",
        values,
        "2026-01-01",
    )

    result = calculate_sensor_condition(
        predictions,
        "B1_S1",
    )

    assert len(result) == 50
    assert result["rolling_anomaly_rate"].iloc[48] != result[
        "rolling_anomaly_rate"
    ].iloc[48]  # NaN before 50 readings

    assert result["rolling_anomaly_rate"].iloc[49] == 0.2
    assert result["consecutive_anomalies"].iloc[-1] == 10


def test_gap_resets_rolling_window():
    first = pd.date_range(
        "2026-01-01",
        periods=50,
        freq="5min",
    )

    second = pd.date_range(
        "2026-01-02",
        periods=10,
        freq="5min",
    )

    timestamps = first.append(second)

    predictions = pd.DataFrame({
        "timestamp": timestamps,
        "anomaly": [1] * 50 + [0] * 10,
    })

    result = calculate_sensor_condition(
        predictions,
        "B1_S1",
    )

    assert result["segment_id"].nunique() == 2
    assert result["rolling_anomaly_rate"].iloc[49] == 1.0
    assert pd.isna(result["rolling_anomaly_rate"].iloc[50])
    assert result["consecutive_anomalies"].iloc[50] == 0


def test_two_sensor_aggregation():
    timestamps = pd.date_range(
        "2026-01-01",
        periods=50,
        freq="5min",
    )

    sensor_1 = calculate_sensor_condition(
        pd.DataFrame({
            "timestamp": timestamps,
            "anomaly": [1] * 50,
        }),
        "B1_S1",
    )

    sensor_2 = calculate_sensor_condition(
        pd.DataFrame({
            "timestamp": timestamps,
            "anomaly": [0] * 50,
        }),
        "B1_S2",
    )

    result = aggregate_bearing_condition(
        {
            "B1_S1": sensor_1,
            "B1_S2": sensor_2,
        },
        "B1",
    )

    latest = result.iloc[-1]

    assert latest["available_sensor_count"] == 2
    assert latest["anomaly_sensor_count"] == 1
    assert latest["anomaly_sensor_fraction"] == 0.5
    assert latest["mean_rolling_anomaly_rate"] == 0.5


def test_bearing_assessment():
    timestamps = pd.date_range(
        "2026-01-01",
        periods=50,
        freq="5min",
    )

    predictions = pd.DataFrame({
        "timestamp": timestamps,
        "bearing_id": ["B1"] * 50,
        "sensor_id": ["B1_S1"] * 50,
        "anomaly_score": [0.1] * 50,
        "anomaly": [0] * 50,
    })

    assessment, metrics = assess_bearing(predictions)

    assert assessment["bearing_id"] == "B1"
    assert assessment["status"] == "Healthy"
    assert assessment["available_sensor_count"] == 1
    assert len(metrics) == 50


if __name__ == "__main__":
    test_sensor_rolling_metrics()
    test_gap_resets_rolling_window()
    test_two_sensor_aggregation()
    test_bearing_assessment()

    print("All bearing condition tests passed.")
