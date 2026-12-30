
from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OLD_FILE = (
    PROJECT_ROOT / "data/processed/ims_set1_features.csv"
)

NEW_FILE = (
    PROJECT_ROOT / "data/processed/ims_set1_sensor_features.csv"
)


old_df = pd.read_csv(OLD_FILE)
new_df = pd.read_csv(NEW_FILE)

new_df["timestamp"] = pd.to_datetime(new_df["timestamp"])

# Map each sensor to its original channel
CHANNEL_MAP = {
    "B1_S1": 0,
    "B1_S2": 1,
    "B2_S1": 2,
    "B2_S2": 3,
    "B3_S1": 4,
    "B3_S2": 5,
    "B4_S1": 6,
    "B4_S2": 7
}

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]

all_passed = True

for sensor_id, channel in CHANNEL_MAP.items():

    sensor_df = new_df[
        new_df["sensor_id"] == sensor_id
    ].sort_values("timestamp").reset_index(drop=True)

    old_sorted = old_df.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    print(f"\nValidating {sensor_id} (Channel {channel})")

    for feature in FEATURES:

        old_column = f"channel_{channel}_{feature}"

        old_values = old_sorted[old_column].to_numpy()
        new_values = sensor_df[feature].to_numpy()

        passed = np.allclose(
            old_values,
            new_values,
            rtol=1e-7,
            atol=1e-10,
            equal_nan=True
        )

        print(f"{feature}: {'PASS' if passed else 'FAIL'}")

        if not passed:
            all_passed = False

if all_passed:
    print("\nALL FEATURE VALIDATION TESTS PASSED!")
else:
    print("\nVALIDATION FAILED. Investigate mismatched features.")
