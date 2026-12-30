
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "ml"
MODEL_DIR = PROJECT_ROOT / "ml" / "saved_models" / "isolation_forest"
OUTPUT_DIR = DATA_DIR / "predictions"
PLOT_DIR = DATA_DIR / "prediction_plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BEARINGS = [
    "bearing_1",
    "bearing_2",
    "bearing_3",
    "bearing_4"
]

FEATURES = [
    "rms_X",
    "rms_Y",
    "std_X",
    "std_Y",
    "kurtosis_X",
    "kurtosis_Y",
    "crest_factor_X",
    "crest_factor_Y",
    "peak_to_peak_X",
    "peak_to_peak_Y"
]

# Isolation Forest parameters
CONTAMINATION = 0.05
N_ESTIMATORS = 200
RANDOM_STATE = 42


# ============================================================
# HELPER: TRAIN AND EVALUATE ONE BEARING
# ============================================================

def train_bearing_model(bearing):

    print("\n" + "=" * 65)
    print(f"TRAINING MODEL: {bearing.upper()}")
    print("=" * 65)

    input_file = DATA_DIR / f"{bearing}_features.csv"

    if not input_file.exists():
        raise FileNotFoundError(f"Dataset not found: {input_file}")

    df = pd.read_csv(input_file)

    # --------------------------------------------------------
    # Validate dataset
    # --------------------------------------------------------

    required_columns = ["timestamp"] + FEATURES

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{bearing}: Missing columns: {missing_columns}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise"
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError(f"{bearing}: Missing feature values detected.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(f"{bearing}: Infinite values detected.")

    # --------------------------------------------------------
    # Chronological 20:80 split
    # --------------------------------------------------------

    split_index = int(len(df) * 0.20)

    X_train = X.iloc[:split_index]
    X_eval = X.iloc[split_index:]

    train_timestamps = df["timestamp"].iloc[:split_index]
    eval_timestamps = df["timestamp"].iloc[split_index:]

    print(f"Total recordings:       {len(df)}")
    print(f"Baseline recordings:    {len(X_train)}")
    print(f"Evaluation recordings:  {len(X_eval)}")

    print(
        f"Baseline period: "
        f"{train_timestamps.iloc[0]} to "
        f"{train_timestamps.iloc[-1]}"
    )

    print(
        f"Evaluation period: "
        f"{eval_timestamps.iloc[0]} to "
        f"{eval_timestamps.iloc[-1]}"
    )

    # --------------------------------------------------------
    # Train Isolation Forest
    # --------------------------------------------------------

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        max_samples="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train)

    # --------------------------------------------------------
    # Predict on baseline and evaluation data
    # --------------------------------------------------------

    # sklearn predictions:
    #  1  = normal
    # -1  = anomaly

    train_predictions = model.predict(X_train)
    eval_predictions = model.predict(X_eval)

    # decision_function:
    # Higher score = more normal
    # Lower score = more anomalous

    train_scores = model.decision_function(X_train)
    eval_scores = model.decision_function(X_eval)

    # Convert to anomaly scores for easier interpretation.
    # Higher score = more anomalous.

    train_anomaly_scores = -train_scores
    eval_anomaly_scores = -eval_scores

    # --------------------------------------------------------
    # Calculate anomaly statistics
    # --------------------------------------------------------

    baseline_anomalies = np.sum(train_predictions == -1)
    evaluation_anomalies = np.sum(eval_predictions == -1)

    baseline_rate = (
        baseline_anomalies / len(train_predictions)
    ) * 100

    evaluation_rate = (
        evaluation_anomalies / len(eval_predictions)
    ) * 100

    print("\nANOMALY RESULTS")
    print("-" * 45)

    print(
        f"Baseline anomalies: "
        f"{baseline_anomalies}/{len(train_predictions)} "
        f"({baseline_rate:.2f}%)"
    )

    print(
        f"Evaluation anomalies: "
        f"{evaluation_anomalies}/{len(eval_predictions)} "
        f"({evaluation_rate:.2f}%)"
    )

    print(
        f"Mean baseline anomaly score: "
        f"{np.mean(train_anomaly_scores):.5f}"
    )

    print(
        f"Mean evaluation anomaly score: "
        f"{np.mean(eval_anomaly_scores):.5f}"
    )

    # --------------------------------------------------------
    # Create prediction output
    # --------------------------------------------------------

    results = df[["timestamp"]].copy()

    results["data_split"] = [
        "baseline" if i < split_index else "evaluation"
        for i in range(len(df))
    ]

    results["anomaly_prediction"] = np.concatenate([
        train_predictions,
        eval_predictions
    ])

    results["anomaly_label"] = results[
        "anomaly_prediction"
    ].map({
        1: "Normal",
        -1: "Anomaly"
    })

    results["anomaly_score"] = np.concatenate([
        train_anomaly_scores,
        eval_anomaly_scores
    ])

    results["is_anomaly"] = (
        results["anomaly_prediction"] == -1
    )

    results["bearing_id"] = bearing

    # Save predictions
    prediction_file = OUTPUT_DIR / f"{bearing}_predictions.csv"
    results.to_csv(prediction_file, index=False)

    # --------------------------------------------------------
    # Save trained model and metadata
    # --------------------------------------------------------

    model_file = MODEL_DIR / f"{bearing}_isolation_forest.joblib"

    joblib.dump({
        "model": model,
        "features": FEATURES,
        "contamination": CONTAMINATION,
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
        "training_records": len(X_train),
        "evaluation_records": len(X_eval)
    }, model_file)

    # --------------------------------------------------------
    # Plot anomaly scores over time
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(15, 6))

    baseline_mask = results["data_split"] == "baseline"
    evaluation_mask = results["data_split"] == "evaluation"

    ax.plot(
        results.loc[baseline_mask, "timestamp"],
        results.loc[baseline_mask, "anomaly_score"],
        label="Baseline",
        linewidth=1
    )

    ax.plot(
        results.loc[evaluation_mask, "timestamp"],
        results.loc[evaluation_mask, "anomaly_score"],
        label="Evaluation",
        linewidth=1
    )

    anomaly_mask = results["is_anomaly"]

    ax.scatter(
        results.loc[anomaly_mask, "timestamp"],
        results.loc[anomaly_mask, "anomaly_score"],
        label="Detected anomalies",
        s=12
    )

    ax.axvline(
        results["timestamp"].iloc[split_index],
        linestyle="--",
        label="Baseline / Evaluation boundary"
    )

    ax.set_title(
        f"{bearing.replace('_', ' ').title()} - Isolation Forest Anomaly Scores"
    )

    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Anomaly score (higher = more anomalous)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()

    plot_file = PLOT_DIR / f"{bearing}_anomaly_scores.png"
    plt.savefig(plot_file, dpi=300)
    plt.close(fig)

    print(f"\nSaved model:      {model_file}")
    print(f"Saved predictions: {prediction_file}")
    print(f"Saved plot:       {plot_file}")

    return {
        "bearing": bearing,
        "total_records": len(df),
        "baseline_records": len(X_train),
        "evaluation_records": len(X_eval),
        "baseline_anomalies": int(baseline_anomalies),
        "baseline_anomaly_rate": round(baseline_rate, 2),
        "evaluation_anomalies": int(evaluation_anomalies),
        "evaluation_anomaly_rate": round(evaluation_rate, 2),
        "mean_baseline_score": round(
            float(np.mean(train_anomaly_scores)), 5
        ),
        "mean_evaluation_score": round(
            float(np.mean(eval_anomaly_scores)), 5
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    summaries = []

    for bearing in BEARINGS:
        summary = train_bearing_model(bearing)
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)

    summary_file = OUTPUT_DIR / "isolation_forest_summary.csv"
    summary_df.to_csv(summary_file, index=False)

    print("\n" + "=" * 65)
    print("ALL ISOLATION FOREST MODELS TRAINED")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print(f"\nSummary saved to: {summary_file}")


if __name__ == "__main__":
    main()
