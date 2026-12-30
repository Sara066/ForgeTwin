
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT / "data/processed/ims_set1_features.csv"
)

df = pd.read_csv(INPUT_PATH, parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

BASELINE_SIZE = 100
ROLLING_WINDOW = 30

print("\nBASELINE NORMALIZATION DIAGNOSTICS")
print("=" * 75)

for channel in range(8):

    for feature in ["rms", "kurtosis"]:

        column = f"channel_{channel}_{feature}"

        smoothed = df[column].rolling(
            window=ROLLING_WINDOW,
            min_periods=1
        ).median()

        baseline = smoothed.iloc[:BASELINE_SIZE]

        median = baseline.median()
        mad = np.median(np.abs(baseline - median))

        scale = 1.4826 * mad

        if scale < 1e-10:
            scale = baseline.std()

        if pd.isna(scale) or scale < 1e-10:
            scale = 1e-10

        robust_z = (smoothed - median) / scale

        print(f"\nChannel {channel} - {feature.upper()}")
        print(f"Baseline median: {median:.6f}")
        print(f"Baseline MAD: {mad:.6f}")
        print(f"Normalization scale: {scale:.6f}")

        print(
            "Robust Z-score percentiles:",
            np.round(
                robust_z.quantile(
                    [0.50, 0.90, 0.95, 0.99, 1.00]
                ).values,
                2
            )
        )

        print(
            "Percentage above Z = 12:",
            round((robust_z > 12).mean() * 100, 2),
            "%"
        )
