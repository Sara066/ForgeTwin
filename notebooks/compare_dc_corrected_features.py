
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "data/processed/ml_sensor_agnostic/dc_correction"
)

OUTPUT_DIR = DATA_DIR

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

SENSORS = [
    "B1_S1",
    "B2_S1",
    "B3_S1",
    "B4_S1",
]

BASELINE_SIZE = 431


def main():

    set1 = pd.read_csv(
        DATA_DIR / "set1_dc_corrected_features.csv"
    )

    set2 = pd.read_csv(
        DATA_DIR / "set2_dc_corrected_features.csv"
    )

    results = []

    for sensor_id in SENSORS:

        baseline = (
            set1[set1["sensor_id"] == sensor_id]
            .sort_values("timestamp")
            .head(BASELINE_SIZE)
        )

        test = (
            set2[set2["sensor_id"] == sensor_id]
            .sort_values("timestamp")
        )

        print("\n" + "=" * 70)
        print(f"SENSOR: {sensor_id}")
        print("=" * 70)

        for feature in FEATURES:

            baseline_values = baseline[feature]
            test_values = test[feature]

            row = {
                "sensor_id": sensor_id,
                "feature": feature,

                "baseline_mean": baseline_values.mean(),
                "baseline_std": baseline_values.std(),
                "baseline_median": baseline_values.median(),
                "baseline_q25": baseline_values.quantile(0.25),
                "baseline_q75": baseline_values.quantile(0.75),

                "set2_mean": test_values.mean(),
                "set2_std": test_values.std(),
                "set2_median": test_values.median(),
                "set2_q25": test_values.quantile(0.25),
                "set2_q75": test_values.quantile(0.75),
            }

            results.append(row)

            print(f"\nFeature: {feature}")

            print(
                f"Set 1 baseline: "
                f"mean={row['baseline_mean']:.6f}, "
                f"median={row['baseline_median']:.6f}, "
                f"std={row['baseline_std']:.6f}"
            )

            print(
                f"Set 2: "
                f"mean={row['set2_mean']:.6f}, "
                f"median={row['set2_median']:.6f}, "
                f"std={row['set2_std']:.6f}"
            )

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR / "dc_corrected_feature_comparison.csv"
    )

    result_df.to_csv(output_file, index=False)

    print("\n" + "=" * 70)
    print("COMPARISON SAVED")
    print("=" * 70)
    print(output_file)


if __name__ == "__main__":
    main()
