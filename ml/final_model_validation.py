
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data/processed/model_diagnostics/"
    / "corrected_training_composition/"
    / "all_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data/processed/model_diagnostics/"
    / "final_model_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 50
MAX_GAP_MINUTES = 30

WARNING_RATE = 0.30
CRITICAL_RATE = 0.60

WARNING_CONSECUTIVE = 5
CRITICAL_CONSECUTIVE = 10

MODEL_NAME = "all8_retrained"


# ============================================================
# 2. LOAD PREDICTIONS
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

required = [
    "dataset",
    "sensor_id",
    "timestamp",
    "is_anomaly",
    "anomaly_score",
    "phase",
    "model",
]

missing = [
    column for column in required
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[df["model"] == MODEL_NAME].copy()

if df.empty:
    raise ValueError(
        f"No predictions found for model: {MODEL_NAME}"
    )

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

if df["timestamp"].isna().any():
    raise ValueError("Invalid timestamps found.")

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

df["is_anomaly"] = df["is_anomaly"].astype(int)

df["phase"] = df["phase"].astype(str).str.strip().str.lower()

df = df.sort_values(
    ["dataset", "sensor_id", "timestamp"]
).reset_index(drop=True)

if df.duplicated(
    ["dataset", "sensor_id", "timestamp"]
).any():
    raise ValueError("Duplicate sensor timestamps found.")

print("Loaded predictions:", len(df))
print("Model:", MODEL_NAME)


# ============================================================
# 3. VALIDATE PHASE LABELS
# ============================================================

expected_phases = {
    "set1": {"holdout", "evaluation"},
    "set2": {"calibration", "cross_dataset"},
    "set3": {"calibration", "cross_dataset"},
}

for dataset_name, allowed_phases in expected_phases.items():

    dataset_rows = df[
        df["dataset"] == dataset_name
    ]

    if dataset_rows.empty:
        raise ValueError(
            f"No predictions found for {dataset_name}"
        )

    actual_phases = set(
        dataset_rows["phase"].unique()
    )

    unexpected = actual_phases - allowed_phases

    if unexpected:
        raise ValueError(
            f"{dataset_name} has unexpected phases: "
            f"{unexpected}. "
            f"Expected only {allowed_phases}."
        )

    if dataset_name in ["set2", "set3"]:

        if "calibration" not in actual_phases:
            raise ValueError(
                f"{dataset_name} is missing calibration rows."
            )

        if "cross_dataset" not in actual_phases:
            raise ValueError(
                f"{dataset_name} is missing evaluation rows."
            )

    print(
        f"{dataset_name} phase counts:\n"
        f"{dataset_rows['phase'].value_counts().to_string()}"
    )


# ============================================================
# 4. GAP-AWARE AND PHASE-AWARE ROLLING ANALYSIS
# ============================================================

def analyse_sensor(sensor_df):

    sensor_df = sensor_df.sort_values(
        "timestamp"
    ).copy()

    sensor_df = sensor_df.reset_index(drop=True)

    # Time between consecutive recordings.
    time_gap = (
        sensor_df["timestamp"]
        .diff()
        .dt.total_seconds()
        .div(60)
    )

    # Start a new segment when:
    # 1. The recording gap exceeds MAX_GAP_MINUTES.
    # 2. The phase changes (e.g. calibration -> evaluation).
    gap_break = time_gap.gt(MAX_GAP_MINUTES).fillna(False)

    phase_break = (
        sensor_df["phase"]
        .ne(sensor_df["phase"].shift())
    )

    phase_break.iloc[0] = True

    segment_start = gap_break | phase_break

    sensor_df["segment_id"] = (
        segment_start.cumsum() - 1
    )

    sensor_df["rolling_anomaly_rate"] = np.nan
    sensor_df["consecutive_anomalies"] = 0

    # Calculate rolling values independently in each segment.
    for _, segment in sensor_df.groupby("segment_id"):

        indices = segment.index
        flags = segment["is_anomaly"]

        rolling_rate = flags.rolling(
            window=WINDOW,
            min_periods=WINDOW
        ).mean()

        consecutive = (
            flags.groupby(
                flags.eq(0).cumsum()
            ).cumsum()
        )

        sensor_df.loc[
            indices,
            "rolling_anomaly_rate"
        ] = rolling_rate.to_numpy()

        sensor_df.loc[
            indices,
            "consecutive_anomalies"
        ] = consecutive.to_numpy()

    # Assign condition status.
    sensor_df["status"] = "Insufficient Data"

    available = sensor_df[
        "rolling_anomaly_rate"
    ].notna()

    critical = (
        available
        & (
            sensor_df["rolling_anomaly_rate"]
            >= CRITICAL_RATE
        )
        & (
            sensor_df["consecutive_anomalies"]
            >= CRITICAL_CONSECUTIVE
        )
    )

    warning = (
        available
        & (
            (
                sensor_df["rolling_anomaly_rate"]
                >= WARNING_RATE
            )
            | (
                sensor_df["consecutive_anomalies"]
                >= WARNING_CONSECUTIVE
            )
        )
    )

    sensor_df.loc[
        available,
        "status"
    ] = "Healthy"

    sensor_df.loc[
        warning,
        "status"
    ] = "Warning"

    sensor_df.loc[
        critical,
        "status"
    ] = "Critical"

    return sensor_df


analysed_parts = []

for (dataset, sensor_id), group in df.groupby(
    ["dataset", "sensor_id"]
):

    analysed = analyse_sensor(group)
    analysed_parts.append(analysed)


if not analysed_parts:
    raise ValueError("No sensor groups available for analysis.")

analysed_df = pd.concat(
    analysed_parts,
    ignore_index=True
)


# ============================================================
# 5. BASELINE HOLDOUT SUMMARY
# ============================================================

# Set1 holdout is assessed separately using raw anomaly flags.
# It is not included in operational alert calculations.

holdout = analysed_df[
    (analysed_df["dataset"] == "set1")
    & (analysed_df["phase"] == "holdout")
].copy()

baseline_summary = (
    holdout.groupby(
        ["dataset", "sensor_id"]
    )
    .agg(
        recordings=("is_anomaly", "size"),
        anomalies=("is_anomaly", "sum"),
        anomaly_rate=("is_anomaly", "mean"),
    )
    .reset_index()
)

baseline_summary["anomaly_rate_percent"] = (
    baseline_summary["anomaly_rate"] * 100
)

baseline_summary = baseline_summary.drop(
    columns=["anomaly_rate"]
)


# ============================================================
# 6. SELECT OPERATIONAL EVALUATION DATA
# ============================================================

# Set1: evaluation phase only.
# Set2/Set3: cross_dataset phase only.
# Calibration and holdout are excluded.

operational_parts = []

for (dataset, sensor_id), group in analysed_df.groupby(
    ["dataset", "sensor_id"]
):

    if dataset == "set1":
        operational = group[
            group["phase"] == "evaluation"
        ].copy()

    elif dataset in ["set2", "set3"]:
        operational = group[
            group["phase"] == "cross_dataset"
        ].copy()

    else:
        continue

    if not operational.empty:
        operational_parts.append(operational)


if not operational_parts:
    raise ValueError(
        "No operational evaluation rows found."
    )

operational_df = pd.concat(
    operational_parts,
    ignore_index=True
)


# ============================================================
# 7. EARLY / MIDDLE / LATE EVALUATION SUMMARY
# ============================================================

evaluation_parts = []

for (dataset, sensor_id), group in operational_df.groupby(
    ["dataset", "sensor_id"]
):

    group = group.sort_values(
        "timestamp"
    ).copy()

    if group.empty:
        continue

    chunks = np.array_split(
        group.index.to_numpy(),
        3
    )

    for stage, indices in zip(
        ["early", "middle", "late"],
        chunks
    ):

        if len(indices) == 0:
            continue

        part = group.loc[indices]

        evaluation_parts.append({
            "dataset": dataset,
            "sensor_id": sensor_id,
            "stage": stage,
            "recordings": len(part),
            "anomalies": int(
                part["is_anomaly"].sum()
            ),
            "anomaly_rate_percent": (
                part["is_anomaly"].mean() * 100
            ),
        })


stage_summary = pd.DataFrame(evaluation_parts)


# ============================================================
# 8. FIRST WARNING / CRITICAL TIMESTAMPS
# ============================================================

alert_rows = []

for (dataset, sensor_id), group in operational_df.groupby(
    ["dataset", "sensor_id"]
):

    operational = group.sort_values(
        "timestamp"
    ).copy()

    warning_rows = operational[
        operational["status"].isin(
            ["Warning", "Critical"]
        )
    ]

    critical_rows = operational[
        operational["status"] == "Critical"
    ]

    valid_rolling_rates = operational[
        "rolling_anomaly_rate"
    ].dropna()

    alert_rows.append({
        "dataset": dataset,
        "sensor_id": sensor_id,

        "first_warning": (
            warning_rows["timestamp"].iloc[0]
            if not warning_rows.empty
            else pd.NaT
        ),

        "first_critical": (
            critical_rows["timestamp"].iloc[0]
            if not critical_rows.empty
            else pd.NaT
        ),

        "peak_rolling_rate_percent": (
            valid_rolling_rates.max() * 100
            if not valid_rolling_rates.empty
            else np.nan
        ),

        "critical_recordings": int(
            (operational["status"] == "Critical").sum()
        ),

        "warning_recordings": int(
            (operational["status"] == "Warning").sum()
        ),

        "healthy_recordings": int(
            (operational["status"] == "Healthy").sum()
        ),

        "insufficient_data_recordings": int(
            (
                operational["status"]
                == "Insufficient Data"
            ).sum()
        ),

        "segments": int(
            operational["segment_id"].nunique()
        ),
    })


alert_summary = pd.DataFrame(alert_rows)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

# Full dataset, including calibration and holdout rows,
# with phase-aware rolling calculations.
analysed_df.to_csv(
    OUTPUT_DIR / "gap_aware_predictions.csv",
    index=False
)

baseline_summary.to_csv(
    OUTPUT_DIR / "baseline_holdout_summary.csv",
    index=False
)

stage_summary.to_csv(
    OUTPUT_DIR / "stage_wise_summary.csv",
    index=False
)

alert_summary.to_csv(
    OUTPUT_DIR / "alert_summary.csv",
    index=False
)


# ============================================================
# 10. PRINT RESULTS
# ============================================================

print("\n========== BASELINE HOLDOUT ==========")

if baseline_summary.empty:
    print("No Set1 holdout rows found.")
else:
    print(
        baseline_summary.to_string(index=False)
    )


print("\n========== STAGE-WISE ANOMALY RATES ==========")

if stage_summary.empty:
    print("No operational stage results found.")
else:
    print(
        stage_summary.to_string(index=False)
    )


print("\n========== GAP-AWARE ALERT SUMMARY ==========")

if alert_summary.empty:
    print("No operational alert results found.")
else:
    print(
        alert_summary.to_string(index=False)
    )


print("\n========== VALIDATION CHECKS ==========")

print(
    "Calibration rows excluded from operational evaluation:",
    len(
        analysed_df[
            (
                analysed_df["dataset"].isin(
                    ["set2", "set3"]
                )
            )
            & (
                analysed_df["phase"] == "calibration"
            )
        ]
    )
)

print(
    "Set1 holdout rows excluded from operational evaluation:",
    len(
        analysed_df[
            (
                analysed_df["dataset"] == "set1"
            )
            & (
                analysed_df["phase"] == "holdout"
            )
        ]
    )
)

print(
    "Operational evaluation rows:",
    len(operational_df)
)

print(
    "Rolling window:",
    WINDOW
)

print(
    "Maximum recording gap:",
    MAX_GAP_MINUTES,
    "minutes"
)

print("\nValidation outputs saved to:")
print(OUTPUT_DIR)
