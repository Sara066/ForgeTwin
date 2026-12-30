
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/ims_set1_sensor_features.csv"

OUTPUT_DIR = (
    ROOT
    / "data/processed/ml_sensor_agnostic/"
    / "baseline_sensitivity/b2_temporal_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SENSOR_ID = "B2_S1"

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

# Recording numbers are 1-indexed.
REGIMES = {
    "Before_shift_1_155": (1, 155),
    "After_shift_156_510": (156, 510),
    "Later_period_511_647": (511, 647),
}

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading Set 1 features...")

df = pd.read_csv(DATA_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

sensor_df = (
    df[df["sensor_id"] == SENSOR_ID]
    .sort_values("timestamp")
    .reset_index(drop=True)
)

sensor_df["recording_number"] = range(
    1, len(sensor_df) + 1
)

# Keep first 647 recordings.
sensor_df = sensor_df.iloc[:647].copy()

# --------------------------------------------------
# CALCULATE STATISTICS
# --------------------------------------------------

results = []

for regime_name, (start, end) in REGIMES.items():

    subset = sensor_df[
        sensor_df["recording_number"].between(start, end)
    ]

    print(f"\n{regime_name}: {len(subset)} recordings")

    for feature in FEATURES:

        values = subset[feature]

        results.append({
            "regime": regime_name,
            "recordings": len(subset),
            "feature": feature,
            "mean": values.mean(),
            "std": values.std(),
            "median": values.median(),
            "p25": values.quantile(0.25),
            "p75": values.quantile(0.75),
            "min": values.min(),
            "max": values.max(),
        })

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "B2_S1_regime_statistics.csv"

results_df.to_csv(output_path, index=False)

print("\nFeature statistics:")
print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nSaved:", output_path)
print("\nAnalysis completed successfully.")
