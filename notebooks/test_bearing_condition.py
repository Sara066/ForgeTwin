
from pathlib import Path
import pandas as pd

from backend.digital_twin.bearing_condition import (
    calculate_sensor_condition,
)

ROOT = Path(__file__).resolve().parents[1]

prediction_dir = (
    ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "predictions"
)

sensor_ids = [
    "B1_S1", "B1_S2",
    "B2_S1", "B2_S2",
    "B3_S1", "B3_S2",
    "B4_S1", "B4_S2",
]

summaries = []

for sensor_id in sensor_ids:

    file_path = (
        prediction_dir
        / f"{sensor_id}_evaluation_predictions.csv"
    )

    predictions = pd.read_csv(file_path)

    result = calculate_sensor_condition(
        predictions,
        sensor_id=sensor_id,
    )

    summaries.append({
        "sensor_id": sensor_id,
        "recordings": len(result),
        "segments": result["segment_id"].nunique(),
        "mean_rolling_rate": result[
            "rolling_anomaly_rate"
        ].mean(),
        "max_consecutive_anomalies": result[
            "consecutive_anomalies"
        ].max(),
    })

    assert len(result) == 1725
    assert result["sensor_id"].eq(sensor_id).all()

summary_df = pd.DataFrame(summaries)

print("\nALL SENSOR CONDITION SUMMARIES")
print(summary_df.to_string(index=False))

print("\nAll eight sensor tests passed!")

from backend.digital_twin.bearing_condition import (
    calculate_sensor_condition,
    aggregate_bearing_condition,
)

# Load B3 sensor predictions
b3_s1 = pd.read_csv(
    prediction_dir / "B3_S1_evaluation_predictions.csv"
)

b3_s2 = pd.read_csv(
    prediction_dir / "B3_S2_evaluation_predictions.csv"
)

# Calculate individual sensor conditions
b3_s1_condition = calculate_sensor_condition(
    b3_s1, "B3_S1"
)

b3_s2_condition = calculate_sensor_condition(
    b3_s2, "B3_S2"
)

# Aggregate both sensors
b3_condition = aggregate_bearing_condition(
    sensor_conditions={
        "B3_S1": b3_s1_condition,
        "B3_S2": b3_s2_condition,
    },
    bearing_id="B3",
)

print("\nFIRST 10 BEARING-LEVEL RECORDS")
print(b3_condition.head(10).to_string(index=False))

print("\nBEARING-LEVEL SUMMARY")
print(
    b3_condition[
        [
            "available_sensor_count",
            "anomaly_sensor_count",
            "anomaly_sensor_fraction",
            "mean_rolling_anomaly_rate",
            "max_rolling_anomaly_rate",
        ]
    ].describe()
)

# Basic validation
assert len(b3_condition) == 1725
assert b3_condition["bearing_id"].eq("B3").all()
assert (b3_condition["available_sensor_count"] == 2).all()
assert b3_condition["anomaly_sensor_count"].between(0, 2).all()

print("\nB3 BEARING AGGREGATION TEST PASSED!")


print("\nCOMPLETE AGGREGATION SUMMARY")
print(
    b3_condition[
        [
            "available_sensor_count",
            "anomaly_sensor_count",
            "anomaly_sensor_fraction",
            "mean_rolling_anomaly_rate",
            "max_rolling_anomaly_rate",
        ]
    ].describe().to_string()
)

# Simulate missing readings from B3_S2.
# Remove 10 timestamps to test availability handling.
b3_s2_missing = b3_s2_condition.drop(
    index=b3_s2_condition.index[100:110]
).copy()

b3_missing_test = aggregate_bearing_condition(
    sensor_conditions={
        "B3_S1": b3_s1_condition,
        "B3_S2": b3_s2_missing,
    },
    bearing_id="B3",
)

print("\nMISSING SENSOR TEST")
print(
    b3_missing_test.iloc[95:115][
        [
            "timestamp",
            "B3_S1_available",
            "B3_S2_available",
            "available_sensor_count",
            "anomaly_sensor_count",
            "anomaly_sensor_fraction",
        ]
    ].to_string(index=False)
)

assert (
    b3_missing_test["available_sensor_count"].eq(1).sum() == 10
)

assert (
    b3_missing_test.loc[100:109, "B3_S2_available"].eq(False).all()
)

print("\nMISSING SENSOR TEST PASSED!")