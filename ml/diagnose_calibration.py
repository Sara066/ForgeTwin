
from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CALIBRATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_sensor_agnostic"
    / "final_calibrated_pipeline"
    / "normalisation_calibration.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_diagnostics"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

DATASETS = ["set1", "set2", "set3"]

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]

REQUIRED_COLUMNS = [
    "dataset",
    "sensor_id",
    "feature",
    "median",
    "final_scale",
]


# ============================================================
# LOAD AND VALIDATE CALIBRATION DATA
# ============================================================

def load_calibration():

    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(
            f"Calibration file not found:\n{CALIBRATION_FILE}"
        )

    df = pd.read_csv(CALIBRATION_FILE)

    print("\nCalibration file columns:")
    print(df.columns.tolist())

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["dataset"] = (
        df["dataset"].astype(str).str.lower()
    )

    df["sensor_id"] = (
        df["sensor_id"].astype(str)
    )

    df["feature"] = (
        df["feature"].astype(str)
    )

    df["median"] = pd.to_numeric(
        df["median"], errors="coerce"
    )

    df["final_scale"] = pd.to_numeric(
        df["final_scale"], errors="coerce"
    )

    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError(
            "Calibration file contains missing or invalid values."
        )

    if not np.isfinite(
        df[["median", "final_scale"]].to_numpy()
    ).all():
        raise ValueError(
            "Calibration file contains non-finite values."
        )

    if (df["final_scale"] <= 0).any():
        raise ValueError(
            "Found zero or negative normalization scales."
        )

    duplicates = df.duplicated(
        subset=["dataset", "sensor_id", "feature"],
        keep=False,
    )

    if duplicates.any():
        print("\nDuplicate calibration entries:")
        print(df.loc[duplicates].to_string(index=False))
        raise ValueError(
            "Duplicate dataset/sensor/feature entries found."
        )

    unexpected_datasets = (
        set(df["dataset"]) - set(DATASETS)
    )

    if unexpected_datasets:
        raise ValueError(
            f"Unexpected datasets: {unexpected_datasets}"
        )

    unexpected_features = (
        set(df["feature"]) - set(FEATURES)
    )

    if unexpected_features:
        raise ValueError(
            f"Unexpected features: {unexpected_features}"
        )

    return df


# ============================================================
# CHECK CALIBRATION COVERAGE
# ============================================================

def check_coverage(df):

    print("\n" + "=" * 65)
    print("CALIBRATION COVERAGE")
    print("=" * 65)

    for dataset in DATASETS:

        subset = df[df["dataset"] == dataset]

        sensors = sorted(
            subset["sensor_id"].unique()
        )

        print(f"\n{dataset.upper()}")
        print(f"Sensors: {len(sensors)}")
        print("Sensor IDs:", ", ".join(sensors))

        for sensor in sensors:

            sensor_data = subset[
                subset["sensor_id"] == sensor
            ]

            available = set(sensor_data["feature"])

            missing = set(FEATURES) - available

            if missing:
                print(
                    f"  WARNING: {sensor} missing {sorted(missing)}"
                )

            else:
                print(f"  {sensor}: all 5 features present")


# ============================================================
# COMPARE CALIBRATION MEDIANS
# ============================================================

def compare_medians(df):

    pivot = df.pivot(
        index=["sensor_id", "feature"],
        columns="dataset",
        values="median",
    )

    pivot = pivot.reindex(columns=DATASETS)

    pivot["set2_vs_set1_abs_diff"] = (
        pivot["set2"] - pivot["set1"]
    ).abs()

    pivot["set3_vs_set1_abs_diff"] = (
        pivot["set3"] - pivot["set1"]
    ).abs()

    # Relative difference is unstable when Set 1 median is
    # close to zero, so retain it only when the denominator
    # is meaningfully nonzero.
    pivot["set2_vs_set1_pct_diff"] = np.where(
        pivot["set1"].abs() > 1e-12,
        (
            (pivot["set2"] - pivot["set1"])
            / pivot["set1"].abs()
        ) * 100,
        np.nan,
    )

    pivot["set3_vs_set1_pct_diff"] = np.where(
        pivot["set1"].abs() > 1e-12,
        (
            (pivot["set3"] - pivot["set1"])
            / pivot["set1"].abs()
        ) * 100,
        np.nan,
    )

    result = pivot.reset_index()

    result.to_csv(
        OUTPUT_DIR / "calibration_median_comparison.csv",
        index=False,
    )

    return result


# ============================================================
# COMPARE NORMALIZATION SCALES
# ============================================================

def compare_scales(df):

    pivot = df.pivot(
        index=["sensor_id", "feature"],
        columns="dataset",
        values="final_scale",
    )

    pivot = pivot.reindex(columns=DATASETS)

    pivot["set2_vs_set1_scale_ratio"] = (
        pivot["set2"] / pivot["set1"]
    )

    pivot["set3_vs_set1_scale_ratio"] = (
        pivot["set3"] / pivot["set1"]
    )

    result = pivot.reset_index()

    result.to_csv(
        OUTPUT_DIR / "calibration_scale_comparison.csv",
        index=False,
    )

    return result


# ============================================================
# COMBINED COMPARISON
# ============================================================

def create_combined_comparison(medians, scales):

    combined = medians.merge(
        scales,
        on=["sensor_id", "feature"],
        suffixes=("_median", "_scale"),
    )

    combined.to_csv(
        OUTPUT_DIR / "calibration_full_comparison.csv",
        index=False,
    )

    return combined


# ============================================================
# PRINT RESULTS
# ============================================================

def print_feature_comparison(combined):

    for feature in FEATURES:

        subset = combined[
            combined["feature"] == feature
        ].copy()

        print("\n" + "=" * 90)
        print(f"FEATURE: {feature.upper()}")
        print("=" * 90)

        columns = [
            "sensor_id",
            "set1_median",
            "set2_median",
            "set3_median",
            "set1_scale",
            "set2_scale",
            "set3_scale",
            "set2_vs_set1_scale_ratio",
            "set3_vs_set1_scale_ratio",
        ]

        print(
            subset[columns].round(5).to_string(
                index=False
            )
        )


# ============================================================
# SUMMARY OF LARGEST SCALE DIFFERENCES
# ============================================================

def print_largest_differences(scales):

    print("\n" + "=" * 90)
    print("LARGEST NORMALIZATION SCALE DIFFERENCES")
    print("=" * 90)

    for dataset in ["set2", "set3"]:

        ratio_column = (
            f"{dataset}_vs_set1_scale_ratio"
        )

        temp = scales.copy()

        temp["absolute_log_ratio"] = np.abs(
            np.log(temp[ratio_column])
        )

        temp = temp.sort_values(
            "absolute_log_ratio",
            ascending=False,
        )

        print(f"\n{dataset.upper()} vs SET1")

        print(
            temp[
                [
                    "sensor_id",
                    "feature",
                    "set1",
                    dataset,
                    ratio_column,
                ]
            ]
            .head(10)
            .round(5)
            .to_string(index=False)
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nFORGETWIN CALIBRATION DIAGNOSTICS")
    print("=" * 65)

    df = load_calibration()

    print(f"\nTotal calibration rows: {len(df)}")

    check_coverage(df)

    medians = compare_medians(df)

    scales = compare_scales(df)

    combined = create_combined_comparison(
        medians,
        scales,
    )

    print_feature_comparison(combined)

    print_largest_differences(scales)

    print("\n" + "=" * 65)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 65)

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nGenerated files:")
    for file in sorted(OUTPUT_DIR.glob("calibration_*.csv")):
        print(f" - {file.name}")


if __name__ == "__main__":
    main()
