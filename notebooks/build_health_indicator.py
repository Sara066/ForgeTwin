
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data/processed/ims_set1_features.csv"

OUTPUT_PATH = PROJECT_ROOT / "data/processed/ims_set1_health_indicator.csv"

PLOT_PATH = PROJECT_ROOT / "data/processed/ims_set1_health_indicator.png"

BASELINE_SIZE = 100
ROLLING_WINDOW = 30


# Assumed mapping of accelerometer channels to bearings.
# Verify this mapping against the dataset documentation.

BEARINGS = {
    "Bearing 1": [0, 1],
    "Bearing 2": [2, 3],
    "Bearing 3": [4, 5],
    "Bearing 4": [6, 7],
}


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

print("Loaded dataset:", df.shape)

if len(df) <= BASELINE_SIZE:
    raise ValueError("Not enough recordings for baseline calculation.")

if "timestamp" not in df.columns:
    raise ValueError("The dataset must contain a timestamp column.")

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)


# --------------------------------------------------
# 3. CALCULATE DEGRADATION SCORE
# --------------------------------------------------

def calculate_degradation_score(series, baseline):

    baseline_median = baseline.median()

    # Median Absolute Deviation
    mad = np.median(np.abs(baseline - baseline_median))

    # Convert MAD into a robust scale estimate
    robust_scale = 1.4826 * mad

    # Prevent extremely small baseline variations
    # from producing excessively large scores
    scale_floor = 0.05 * abs(baseline_median)

    scale = max(
        robust_scale,
        scale_floor,
        1e-10
    )

    # Robust deviation from baseline
    robust_z = (series - baseline_median) / scale

    # Only positive deviations contribute to degradation
    robust_z = robust_z.clip(lower=0)

    # Map deviation to a 0-100 degradation score
    score = ((robust_z - 3) / (10 - 3)) * 100

    score = score.clip(0, 100)

    return score


# --------------------------------------------------
# 4. CALCULATE CHANNEL-LEVEL SCORES
# --------------------------------------------------

for channel in range(8):

    print(f"Processing channel {channel}...")

    rms_column = f"channel_{channel}_rms"
    kurtosis_column = f"channel_{channel}_kurtosis"

    if rms_column not in df.columns or kurtosis_column not in df.columns:
        raise ValueError(
            f"Missing RMS or kurtosis column for channel {channel}"
        )

    # Smooth noisy measurements using rolling median
    smoothed_rms = (
        df[rms_column]
        .rolling(window=ROLLING_WINDOW, min_periods=1)
        .median()
    )

    smoothed_kurtosis = (
        df[kurtosis_column]
        .rolling(window=ROLLING_WINDOW, min_periods=1)
        .median()
    )

    # Use the initial recordings as the baseline
    rms_baseline = smoothed_rms.iloc[:BASELINE_SIZE]

    kurtosis_baseline = smoothed_kurtosis.iloc[:BASELINE_SIZE]

    # Calculate individual degradation scores
    rms_score = calculate_degradation_score(
        smoothed_rms,
        rms_baseline
    )

    kurtosis_score = calculate_degradation_score(
        smoothed_kurtosis,
        kurtosis_baseline
    )

    # Combine RMS and kurtosis scores
    channel_degradation = (
        rms_score + kurtosis_score
    ) / 2

    # Store results
    df[f"channel_{channel}_rms_score"] = rms_score

    df[f"channel_{channel}_kurtosis_score"] = kurtosis_score

    df[f"channel_{channel}_degradation"] = channel_degradation


# --------------------------------------------------
# 5. CALCULATE BEARING-LEVEL HEALTH
# --------------------------------------------------

for bearing, channels in BEARINGS.items():

    channel_1 = channels[0]
    channel_2 = channels[1]

    # Average degradation across the two channels
    bearing_degradation = (
        df[f"channel_{channel_1}_degradation"]
        + df[f"channel_{channel_2}_degradation"]
    ) / 2

    # Convert degradation into health
    bearing_health = 100 - bearing_degradation

    df[f"{bearing.lower().replace(' ', '_')}_degradation"] = (
        bearing_degradation
    )

    df[f"{bearing.lower().replace(' ', '_')}_health"] = (
        bearing_health
    )


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\nHealth indicator calculation completed!")

print("Saved CSV to:", OUTPUT_PATH)


# --------------------------------------------------
# 7. PRINT FINAL BEARING HEALTH SUMMARY
# --------------------------------------------------

print("\nFINAL BEARING HEALTH SUMMARY")
print("=" * 60)

for bearing in BEARINGS:

    column = f"{bearing.lower().replace(' ', '_')}_health"

    baseline_health = df[column].iloc[BASELINE_SIZE - 1]

    final_health = df[column].iloc[-1]

    print(f"\n{bearing}")

    print(f"Health at baseline end: {baseline_health:.2f}")

    print(f"Final health indicator: {final_health:.2f}")


# --------------------------------------------------
# 8. PRINT CHANNEL-LEVEL DIAGNOSTICS
# --------------------------------------------------

print("\nFINAL CHANNEL-LEVEL DEGRADATION SCORES")
print("=" * 65)

for bearing, channels in BEARINGS.items():

    print(f"\n{bearing}")

    for channel in channels:

        rms = df[f"channel_{channel}_rms_score"].iloc[-1]

        kurtosis = df[f"channel_{channel}_kurtosis_score"].iloc[-1]

        degradation = df[f"channel_{channel}_degradation"].iloc[-1]

        print(
            f"Channel {channel}: "
            f"RMS={rms:.2f}, "
            f"Kurtosis={kurtosis:.2f}, "
            f"Combined={degradation:.2f}"
        )


# --------------------------------------------------
# 9. PLOT BEARING HEALTH TRENDS
# --------------------------------------------------

plt.figure(figsize=(14, 7))

for bearing in BEARINGS:

    column = f"{bearing.lower().replace(' ', '_')}_health"

    plt.plot(
        df["timestamp"],
        df[column],
        label=bearing,
        linewidth=1.5
    )

plt.title("ForgeTwin - Bearing Health Indicators")

plt.xlabel("Time")

plt.ylabel("Relative Health Indicator (0-100)")

plt.ylim(0, 105)

plt.legend()

plt.grid(True, alpha=0.3)

plt.xticks(rotation=30)

plt.tight_layout()

# Save plot
plt.savefig(PLOT_PATH, dpi=300)

print("\nSaved health trend plot to:", PLOT_PATH)

plt.show()
