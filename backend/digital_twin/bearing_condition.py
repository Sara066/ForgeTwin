
import pandas as pd


ROLLING_WINDOW = 50
MAX_RECORDING_GAP_MINUTES = 30


def calculate_sensor_condition(
    predictions: pd.DataFrame,
    sensor_id: str,
    rolling_window: int = ROLLING_WINDOW,
    max_gap_minutes: int = MAX_RECORDING_GAP_MINUTES,
) -> pd.DataFrame:
    """
    Calculate rolling anomaly evidence for one sensor.

    Accepts either 'anomaly' or 'is_anomaly' as the anomaly flag.
    A rolling rate is available only after rolling_window readings.
    """

    if rolling_window <= 0:
        raise ValueError("rolling_window must be positive.")

    if max_gap_minutes <= 0:
        raise ValueError("max_gap_minutes must be positive.")

    if "timestamp" not in predictions.columns:
        raise ValueError("Missing timestamp column.")

    if "is_anomaly" in predictions.columns:
        flag_column = "is_anomaly"
    elif "anomaly" in predictions.columns:
        flag_column = "anomaly"
    else:
        raise ValueError(
            "Predictions must contain 'anomaly' or 'is_anomaly'."
        )

    df = predictions[["timestamp", flag_column]].copy()
    df = df.rename(columns={flag_column: "is_anomaly"})

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found.")

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found for this sensor.")

    if df["is_anomaly"].isna().any():
        raise ValueError("Missing anomaly flags found.")

    if df["is_anomaly"].dtype == object:
        df["is_anomaly"] = (
            df["is_anomaly"]
            .astype(str)
            .str.lower()
            .map({
                "true": 1,
                "false": 0,
                "1": 1,
                "0": 0,
            })
        )

    if df["is_anomaly"].isna().any():
        raise ValueError("Invalid anomaly flags found.")

    if not df["is_anomaly"].isin([0, 1]).all():
        raise ValueError("Anomaly flags must contain only 0 or 1.")

    df["is_anomaly"] = df["is_anomaly"].astype(int)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Start a new segment after a large recording gap.
    time_gap = df["timestamp"].diff()

    df["segment_id"] = (
        time_gap > pd.Timedelta(minutes=max_gap_minutes)
    ).cumsum()

    # Rolling rate is calculated independently in each segment.
    df["rolling_anomaly_rate"] = (
        df.groupby("segment_id")["is_anomaly"]
        .transform(
            lambda values: values.rolling(
                window=rolling_window,
                min_periods=rolling_window,
            ).mean()
        )
    )

    df["rolling_anomaly_percentage"] = (
        df["rolling_anomaly_rate"] * 100
    )

    # Consecutive anomaly count resets after a gap or normal reading.
    consecutive_counts = []
    count = 0
    previous_segment = None

    for row in df.itertuples():
        if row.segment_id != previous_segment:
            count = 0

        if row.is_anomaly == 1:
            count += 1
        else:
            count = 0

        consecutive_counts.append(count)
        previous_segment = row.segment_id

    df["consecutive_anomalies"] = consecutive_counts

    df["sensor_id"] = sensor_id
    df["available"] = True

    return df[
        [
            "timestamp",
            "sensor_id",
            "is_anomaly",
            "rolling_anomaly_rate",
            "rolling_anomaly_percentage",
            "consecutive_anomalies",
            "segment_id",
            "available",
        ]
    ]


def aggregate_bearing_condition(
    sensor_conditions: dict,
    bearing_id: str,
) -> pd.DataFrame:
    """
    Combine sensor-level evidence into timestamp-aligned
    bearing-level evidence.

    Missing sensor readings are not treated as normal readings.
    """

    if not sensor_conditions:
        raise ValueError("At least one sensor is required.")

    merged = None

    for sensor_id, sensor_df in sensor_conditions.items():

        required = {
            "timestamp",
            "is_anomaly",
            "rolling_anomaly_rate",
            "consecutive_anomalies",
            "available",
        }

        missing = required - set(sensor_df.columns)

        if missing:
            raise ValueError(
                f"{sensor_id} is missing columns: {sorted(missing)}"
            )

        sensor_data = sensor_df[
            [
                "timestamp",
                "is_anomaly",
                "rolling_anomaly_rate",
                "consecutive_anomalies",
                "available",
            ]
        ].copy()

        sensor_data["timestamp"] = pd.to_datetime(
            sensor_data["timestamp"],
            errors="raise",
        )

        if sensor_data["timestamp"].duplicated().any():
            raise ValueError(
                f"Duplicate timestamps found for {sensor_id}."
            )

        sensor_data = sensor_data.rename(
            columns={
                "is_anomaly": f"{sensor_id}_anomaly",
                "rolling_anomaly_rate": f"{sensor_id}_rolling_rate",
                "consecutive_anomalies":
                    f"{sensor_id}_consecutive",
                "available": f"{sensor_id}_available",
            }
        )

        if merged is None:
            merged = sensor_data
        else:
            merged = merged.merge(
                sensor_data,
                on="timestamp",
                how="outer",
                validate="one_to_one",
            )

    merged = merged.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    anomaly_columns = [
        f"{sensor_id}_anomaly"
        for sensor_id in sensor_conditions
    ]

    rate_columns = [
        f"{sensor_id}_rolling_rate"
        for sensor_id in sensor_conditions
    ]

    consecutive_columns = [
        f"{sensor_id}_consecutive"
        for sensor_id in sensor_conditions
    ]

    availability_columns = [
        f"{sensor_id}_available"
        for sensor_id in sensor_conditions
    ]

    # A missing reading is unavailable, not normal.
    for column in availability_columns:
        merged[column] = (
            merged[column].fillna(False).astype(bool)
        )

    available_mask = merged[availability_columns]

    merged["available_sensor_count"] = (
        available_mask.sum(axis=1)
    )

    anomaly_mask = (
        merged[anomaly_columns]
        .fillna(0)
        .astype(int)
        .eq(1)
    )

    merged["anomaly_sensor_count"] = (
        anomaly_mask & available_mask.to_numpy()
    ).sum(axis=1)

    merged["anomaly_sensor_fraction"] = (
        merged["anomaly_sensor_count"]
        .div(merged["available_sensor_count"])
        .where(merged["available_sensor_count"] > 0)
    )

    # Only available sensors with a complete rolling window
    # contribute to the rolling-rate aggregates.
    available_rates = merged[rate_columns].where(
        available_mask.to_numpy()
    )

    merged["mean_rolling_anomaly_rate"] = (
        available_rates.mean(axis=1)
    )

    merged["max_rolling_anomaly_rate"] = (
        available_rates.max(axis=1)
    )

    available_consecutive = merged[consecutive_columns].where(
        available_mask.to_numpy()
    )

    merged["max_consecutive_anomalies"] = (
        available_consecutive.max(axis=1)
    )

    merged["bearing_id"] = bearing_id

    return merged
