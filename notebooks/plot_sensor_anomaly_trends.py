
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "predictions"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "plots"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

BEARINGS = {
    "B1": ["B1_S1", "B1_S2"],
    "B2": ["B2_S1", "B2_S2"],
    "B3": ["B3_S1", "B3_S2"],
    "B4": ["B4_S1", "B4_S2"],
}

ROLLING_WINDOW = 50
MAX_GAP_MINUTES = 30

# Consistent sensor colours across all plots and segments
SENSOR_COLORS = {
    "S1": "tab:blue",
    "S2": "tab:orange"
}


# ============================================================
# 3. LOAD SENSOR PREDICTIONS
# ============================================================

def load_sensor_predictions(sensor_id):

    file_path = (
        PREDICTIONS_DIR
        / f"{sensor_id}_evaluation_predictions.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    # Validate required columns
    required_columns = [
        "timestamp",
        "is_anomaly"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{sensor_id} is missing columns: {missing_columns}"
        )

    # Convert timestamps
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise"
    )

    # Sort chronologically
    df = (
        df.sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Validate anomaly labels
    if df["is_anomaly"].isna().any():
        raise ValueError(
            f"{sensor_id} contains missing anomaly labels."
        )

    if not df["is_anomaly"].isin([0, 1]).all():
        raise ValueError(
            f"{sensor_id} contains invalid anomaly labels."
        )

    df["is_anomaly"] = df["is_anomaly"].astype(int)

    # --------------------------------------------------------
    # GAP DETECTION
    # --------------------------------------------------------

    df["time_gap"] = df["timestamp"].diff()

    # Start a new segment when the recording gap exceeds 30 min
    df["segment_id"] = (
        df["time_gap"] > pd.Timedelta(
            minutes=MAX_GAP_MINUTES
        )
    ).cumsum()

    # --------------------------------------------------------
    # GAP-AWARE ROLLING ANOMALY RATE
    # --------------------------------------------------------

    df["rolling_anomaly_rate"] = (
        df.groupby("segment_id")["is_anomaly"]
        .transform(
            lambda segment: (
                segment.rolling(
                    window=ROLLING_WINDOW,
                    min_periods=ROLLING_WINDOW
                ).mean() * 100
            )
        )
    )

    return df


# ============================================================
# 4. GENERATE BEARING-WISE PLOTS
# ============================================================

def plot_bearing_trends(bearing_id, sensor_ids):

    plt.figure(figsize=(15, 6))

    for sensor_id in sensor_ids:

        df = load_sensor_predictions(sensor_id)

        # Determine sensor colour
        if sensor_id.endswith("_S1"):
            sensor_color = SENSOR_COLORS["S1"]

        elif sensor_id.endswith("_S2"):
            sensor_color = SENSOR_COLORS["S2"]

        else:
            sensor_color = "tab:gray"

        first_segment = True

        # Plot each continuous recording segment separately
        for segment_id, segment in df.groupby("segment_id"):

            plt.plot(
                segment["timestamp"],
                segment["rolling_anomaly_rate"],
                color=sensor_color,
                label=(
                    sensor_id
                    if first_segment
                    else None
                ),
                linewidth=1.8
            )

            first_segment = False

    # --------------------------------------------------------
    # GRAPH FORMATTING
    # --------------------------------------------------------

    plt.title(
        f"{bearing_id} - Sensor-wise Rolling Anomaly Trends",
        fontsize=14
    )

    plt.xlabel(
        "Timestamp",
        fontsize=11
    )

    plt.ylabel(
        "Rolling Anomaly Rate (%)",
        fontsize=11
    )

    plt.ylim(0, 100)

    plt.legend(loc="upper right")

    plt.grid(
        True,
        alpha=0.3
    )

    plt.xticks(rotation=30)

    plt.tight_layout()

    # --------------------------------------------------------
    # SAVE PLOT
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR
        / f"{bearing_id}_anomaly_trend.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print(f"Saved plot: {output_path}")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("SENSOR-WISE GAP-AWARE ANOMALY TREND ANALYSIS")
    print("=" * 65)

    for bearing_id, sensor_ids in BEARINGS.items():

        print(
            f"\nGenerating anomaly trend for {bearing_id}..."
        )

        plot_bearing_trends(
            bearing_id,
            sensor_ids
        )

    print("\n" + "=" * 65)
    print("ALL BEARING PLOTS GENERATED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
