
"""
Evaluate trained Isolation Forest models for the four bearings.

Input:
    data/processed/ml/predictions/bearing_1_predictions.csv
    data/processed/ml/predictions/bearing_2_predictions.csv
    data/processed/ml/predictions/bearing_3_predictions.csv
    data/processed/ml/predictions/bearing_4_predictions.csv

Output:
    data/processed/ml/evaluation/
        isolation_forest_evaluation_summary.csv
        bearing_1_rolling_metrics.csv
        bearing_2_rolling_metrics.csv
        bearing_3_rolling_metrics.csv
        bearing_4_rolling_metrics.csv
        bearing_1_evaluation.png
        bearing_2_evaluation.png
        bearing_3_evaluation.png
        bearing_4_evaluation.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

PREDICTION_DIR = (
    ROOT_DIR / "data" / "processed" / "ml" / "predictions"
)

OUTPUT_DIR = (
    ROOT_DIR / "data" / "processed" / "ml" / "evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEARINGS = [
    "bearing_1",
    "bearing_2",
    "bearing_3",
    "bearing_4",
]

# Rolling window is based on number of recordings,
# not elapsed clock time.
ROLLING_WINDOW = 50

# A window is considered to show sustained anomalous
# behaviour when at least 50% of its recordings are anomalous.
ROLLING_ANOMALY_THRESHOLD = 0.50

# Require this many consecutive rolling windows to meet
# the threshold before declaring sustained detection.
CONSECUTIVE_WINDOWS = 3

# Number of final recordings used for end-of-run analysis.
FINAL_RECORDINGS = 100


# ---------------------------------------------------------
# COLUMN DETECTION
# ---------------------------------------------------------

TIMESTAMP_CANDIDATES = [
    "timestamp",
    "datetime",
    "date_time",
    "time",
]

ANOMALY_CANDIDATES = [
    "is_anomaly",
    "anomaly",
    "anomaly_label",
    "predicted_anomaly",
    "prediction",
    "predictions",
]

SCORE_CANDIDATES = [
    "anomaly_score",
    "score_samples",
    "decision_score",
    "decision_function",
    "scores",
]


def find_column(df, candidates, description):
    """Find a column using a list of possible column names."""

    lower_columns = {
        str(column).lower().strip(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate in lower_columns:
            return lower_columns[candidate]

    raise ValueError(
        f"Could not find the {description} column.\n"
        f"Available columns: {list(df.columns)}"
    )


def convert_anomaly_values(series):
    """
    Convert anomaly predictions into:
        1 = anomaly
        0 = normal

    Supports:
        -1 = anomaly, 1 = normal (sklearn convention)
        True = anomaly, False = normal
        anomaly / normal strings
        1 = anomaly, 0 = normal
    """

    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        unique_values = set(series.dropna().unique())

        if unique_values.issubset({-1, 1}):
            return (series == -1).astype(int)

        if unique_values.issubset({0, 1}):
            return (series == 1).astype(int)

        raise ValueError(
            "Unrecognized numeric anomaly labels: "
            f"{unique_values}. Expected -1/1 or 0/1."
        )

    values = series.astype(str).str.lower().str.strip()

    mapping = {
        "true": 1,
        "false": 0,
        "anomaly": 1,
        "normal": 0,
        "outlier": 1,
        "inlier": 0,
        "yes": 1,
        "no": 0,
    }

    converted = values.map(mapping)

    if converted.isna().any():
        unknown = values[converted.isna()].unique()

        raise ValueError(
            f"Unrecognized anomaly labels: {unknown}"
        )

    return converted.astype(int)


# ---------------------------------------------------------
# LOAD AND PREPARE PREDICTIONS
# ---------------------------------------------------------

def load_predictions(bearing):

    input_file = (
        PREDICTION_DIR / f"{bearing}_predictions.csv"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {input_file}"
        )

    df = pd.read_csv(input_file)

    if df.empty:
        raise ValueError(
            f"Prediction file is empty: {input_file}"
        )

    timestamp_column = find_column(
        df,
        TIMESTAMP_CANDIDATES,
        "timestamp",
    )

    anomaly_column = find_column(
        df,
        ANOMALY_CANDIDATES,
        "anomaly prediction",
    )

    score_column = None

    for candidate in SCORE_CANDIDATES:
        matching = [
            column for column in df.columns
            if str(column).lower().strip() == candidate
        ]

        if matching:
            score_column = matching[0]
            break

    df["timestamp"] = pd.to_datetime(
        df[timestamp_column],
        errors="coerce",
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            f"{bearing}: Invalid timestamps found."
        )

    df["is_anomaly"] = convert_anomaly_values(
        df[anomaly_column]
    )

    if score_column is not None:
        df["anomaly_score"] = pd.to_numeric(
            df[score_column],
            errors="coerce",
        )
    else:
        df["anomaly_score"] = np.nan

    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError(
            f"{bearing}: Duplicate timestamps found."
        )

    return df


# ---------------------------------------------------------
# ROLLING ANOMALY METRICS
# ---------------------------------------------------------

def calculate_rolling_metrics(df):

    result = df[
        ["timestamp", "is_anomaly", "anomaly_score"]
    ].copy()

    result["rolling_anomaly_rate"] = (
        result["is_anomaly"]
        .rolling(
            window=ROLLING_WINDOW,
            min_periods=ROLLING_WINDOW,
        )
        .mean()
    )

    result["rolling_anomaly_percentage"] = (
        result["rolling_anomaly_rate"] * 100
    )

    result["high_anomaly_window"] = (
        result["rolling_anomaly_rate"]
        >= ROLLING_ANOMALY_THRESHOLD
    )

    # Identify consecutive rolling windows above threshold.
    groups = (
        result["high_anomaly_window"]
        != result["high_anomaly_window"].shift()
    ).cumsum()

    result["consecutive_high_windows"] = (
        result["high_anomaly_window"]
        .groupby(groups)
        .cumsum()
    )

    result["sustained_anomaly"] = (
        result["consecutive_high_windows"]
        >= CONSECUTIVE_WINDOWS
    )

    return result


# ---------------------------------------------------------
# SUSTAINED DETECTION DATE
# ---------------------------------------------------------

def find_first_sustained_detection(rolling_df):

    detected = rolling_df[
        rolling_df["sustained_anomaly"]
    ]

    if detected.empty:
        return None

    return detected.iloc[0]["timestamp"]


# ---------------------------------------------------------
# EVALUATION SUMMARY
# ---------------------------------------------------------

def evaluate_bearing(bearing):

    print("\n" + "=" * 65)
    print(f"EVALUATING: {bearing.upper()}")
    print("=" * 65)

    df = load_predictions(bearing)

    total_records = len(df)

    baseline_records = df.iloc[:431]
    evaluation_records = df.iloc[431:]

    if len(evaluation_records) == 0:
        raise ValueError(
            f"{bearing}: No evaluation recordings found."
        )

    baseline_anomalies = int(
        baseline_records["is_anomaly"].sum()
    )

    evaluation_anomalies = int(
        evaluation_records["is_anomaly"].sum()
    )

    baseline_rate = (
        baseline_anomalies / len(baseline_records) * 100
    )

    evaluation_rate = (
        evaluation_anomalies / len(evaluation_records) * 100
    )

    rolling_df = calculate_rolling_metrics(df)

    # Sustained detection is evaluated only after the
    # baseline/evaluation boundary.
    evaluation_rolling = rolling_df.iloc[431:].copy()

    first_sustained = find_first_sustained_detection(
        evaluation_rolling
    )

    first_anomaly_rows = evaluation_records[
        evaluation_records["is_anomaly"] == 1
    ]

    first_anomaly = (
        first_anomaly_rows.iloc[0]["timestamp"]
        if not first_anomaly_rows.empty
        else None
    )

    # End-of-run analysis.
    final_df = evaluation_records.tail(
        min(FINAL_RECORDINGS, len(evaluation_records))
    )

    final_anomaly_rate = (
        final_df["is_anomaly"].mean() * 100
    )

    # Score direction: higher means more anomalous.
    # Scores are not probabilities.
    mean_baseline_score = (
        baseline_records["anomaly_score"].mean()
    )

    mean_evaluation_score = (
        evaluation_records["anomaly_score"].mean()
    )

    mean_final_score = (
        final_df["anomaly_score"].mean()
    )

    summary = {
        "bearing": bearing,
        "total_recordings": total_records,
        "baseline_recordings": len(baseline_records),
        "evaluation_recordings": len(evaluation_records),
        "baseline_anomalies": baseline_anomalies,
        "baseline_anomaly_rate_pct": round(
            baseline_rate, 2
        ),
        "evaluation_anomalies": evaluation_anomalies,
        "evaluation_anomaly_rate_pct": round(
            evaluation_rate, 2
        ),
        "final_100_anomaly_rate_pct": round(
            final_anomaly_rate, 2
        ),
        "first_anomaly_timestamp": first_anomaly,
        "first_sustained_detection_timestamp": first_sustained,
        "mean_baseline_score": mean_baseline_score,
        "mean_evaluation_score": mean_evaluation_score,
        "mean_final_100_score": mean_final_score,
    }

    # Save rolling metrics.
    rolling_file = (
        OUTPUT_DIR / f"{bearing}_rolling_metrics.csv"
    )

    rolling_df.to_csv(rolling_file, index=False)

    print(f"Total recordings:          {total_records}")
    print(f"Baseline anomaly rate:     {baseline_rate:.2f}%")
    print(f"Evaluation anomaly rate:   {evaluation_rate:.2f}%")
    print(f"Final 100 anomaly rate:    {final_anomaly_rate:.2f}%")

    print(
        "First anomalous recording: ",
        first_anomaly if first_anomaly is not None
        else "No anomalies",
    )

    print(
        "First sustained detection: ",
        first_sustained if first_sustained is not None
        else "Not detected",
    )

    print(
        f"Mean baseline score:       {mean_baseline_score:.5f}"
    )

    print(
        f"Mean evaluation score:     {mean_evaluation_score:.5f}"
    )

    print(
        f"Mean final 100 score:      {mean_final_score:.5f}"
    )

    return summary, rolling_df


# ---------------------------------------------------------
# PLOT EVALUATION
# ---------------------------------------------------------

def plot_evaluation(bearing, df, rolling_df):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    # Top: anomaly scores.
    axes[0].plot(
        df["timestamp"],
        df["anomaly_score"],
        linewidth=0.8,
        label="Anomaly score",
    )

    anomalies = df[df["is_anomaly"] == 1]

    if not anomalies.empty:
        axes[0].scatter(
            anomalies["timestamp"],
            anomalies["anomaly_score"],
            s=10,
            label="Detected anomalies",
        )

    baseline_end = df.iloc[430]["timestamp"]

    axes[0].axvline(
        baseline_end,
        linestyle="--",
        label="Baseline / evaluation boundary",
    )

    axes[0].set_title(
        f"{bearing.replace('_', ' ').title()} - "
        "Isolation Forest Evaluation"
    )

    axes[0].set_ylabel("Anomaly score")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bottom: rolling anomaly percentage.
    axes[1].plot(
        rolling_df["timestamp"],
        rolling_df["rolling_anomaly_percentage"],
        linewidth=1,
        label=f"Rolling anomaly rate ({ROLLING_WINDOW} recordings)",
    )

    axes[1].axhline(
        ROLLING_ANOMALY_THRESHOLD * 100,
        linestyle="--",
        label="Sustained detection threshold",
    )

    axes[1].axvline(
        baseline_end,
        linestyle="--",
        label="Baseline / evaluation boundary",
    )

    axes[1].set_xlabel("Timestamp")
    axes[1].set_ylabel("Anomalies (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    output_file = (
        OUTPUT_DIR / f"{bearing}_evaluation.png"
    )

    fig.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Evaluation plot saved: {output_file}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    all_summaries = []

    for bearing in BEARINGS:

        summary, rolling_df = evaluate_bearing(bearing)

        # Reload the prediction file for plotting.
        df = load_predictions(bearing)

        plot_evaluation(
            bearing,
            df,
            rolling_df,
        )

        all_summaries.append(summary)

    summary_df = pd.DataFrame(all_summaries)

    summary_file = (
        OUTPUT_DIR / "isolation_forest_evaluation_summary.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    display_columns = [
        "bearing",
        "baseline_anomaly_rate_pct",
        "evaluation_anomaly_rate_pct",
        "final_100_anomaly_rate_pct",
        "first_sustained_detection_timestamp",
    ]

    print(
        summary_df[display_columns].to_string(index=False)
    )

    print(f"\nSummary saved to: {summary_file}")
    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()
