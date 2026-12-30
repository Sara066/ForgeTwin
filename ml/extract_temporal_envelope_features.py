
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert, periodogram

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMS_ROOT = PROJECT_ROOT / "data" / "raw" / "IMS" / "IMS"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "envelope_analysis"
    / "temporal_features"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FS = 20_000
NYQUIST = FS / 2

# Candidate frequency bands from our previous comparison.
BANDS = {
    "A": (3000, 5000),
    "C": (4500, 6500),
}

# Provisional characteristic frequencies at nominal 2000 RPM.
# Verify bearing geometry and operating speed before physical interpretation.
FAULT_FREQUENCIES = {
    "BPFO": 236.4,
    "BPFI": 296.9,
    "BSF": 139.9,
    "FTF": 14.78,
}

HARMONICS = (1, 2, 3)
FREQUENCY_TOLERANCE_HZ = 3.0

# Excludes known near-zero recordings from spectral feature extraction.
# They are still recorded in the quality report.
MIN_RAW_RMS = 0.005

# ============================================================
# DATASET CONFIGURATION
# ============================================================

DATASETS = {
    "set1": {
        "folder": IMS_ROOT / "1st_test",
        "channels": {
            "B1": 0,
            "B2": 2,
            "B3": 4,
            "B4": 6,
        },
        "documented_defects": {
            "B3": "Inner-race",
            "B4": "Roller-element",
        },
    },

    "set2": {
        "folder": IMS_ROOT / "2nd_test",
        "channels": {
            "B1": 0,
            "B2": 1,
            "B3": 2,
            "B4": 3,
        },
        "documented_defects": {
            "B1": "Outer-race",
        },
    },

    "set3": {
        "folder": IMS_ROOT / "3rd_test" / "4th_test" / "txt",
        "channels": {
            "B1": 0,
            "B2": 1,
            "B3": 2,
            "B4": 3,
        },
        "documented_defects": {
            "B3": "Outer-race",
        },
    },
}

EXCLUDED_SET2_FILES = {
    "2004.02.19.06.12.39",
    "2004.02.19.06.22.39",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_timestamp(file_path):
    """Parse timestamp from NASA IMS filename."""
    return pd.to_datetime(
        file_path.name,
        format="%Y.%m.%d.%H.%M.%S",
        errors="coerce",
    )

def read_recording(file_path):
    """Read one whitespace-separated NASA IMS recording."""
    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        engine="c",
    )

    values = data.to_numpy(dtype=np.float64)

    if values.ndim != 2:
        raise ValueError("Recording is not a 2D array.")

    if not np.isfinite(values).all():
        raise ValueError("Recording contains NaN or infinite values.")

    if values.shape[0] != 20480:
        raise ValueError(
            f"Expected 20480 samples, received {values.shape[0]}."
        )

    return values


def calculate_characteristic_energy(envelope):
    """
    Calculate relative envelope-spectrum energy around the first
    three harmonics of each provisional bearing characteristic frequency.

    Denominator: total spectral power from 10 to 1000 Hz.
    """

    centered_envelope = envelope - np.mean(envelope)

    frequencies, power = periodogram(
        centered_envelope,
        fs=FS,
        scaling="spectrum",
        window="hann",
    )

    denominator_mask = (
        (frequencies >= 10)
        & (frequencies <= 1000)
    )

    total_power = np.sum(power[denominator_mask])

    results = {}

    for fault_name, fundamental in FAULT_FREQUENCIES.items():

        harmonic_mask = np.zeros(
            len(frequencies),
            dtype=bool,
        )

        for harmonic in HARMONICS:
            target = fundamental * harmonic

            harmonic_mask |= (
                np.abs(frequencies - target)
                <= FREQUENCY_TOLERANCE_HZ
            )

        harmonic_mask &= denominator_mask

        fault_power = np.sum(power[harmonic_mask])

        if total_power > 0:
            fraction = fault_power / total_power
        else:
            fraction = np.nan

        results[f"{fault_name.lower()}_energy_fraction"] = fraction

    return results


def extract_band_features(signal, band_name, low, high):
    """Extract envelope features for one frequency band."""

    if not (0 < low < high < NYQUIST):
        raise ValueError(f"Invalid band: {low}-{high} Hz")

    sos = butter(
        N=4,
        Wn=[low, high],
        btype="bandpass",
        fs=FS,
        output="sos",
    )

    filtered = sosfiltfilt(sos, signal)

    envelope = np.abs(hilbert(filtered))

    # AC envelope RMS: removes the mean envelope level.
    envelope_ac = envelope - np.mean(envelope)
    envelope_rms = np.sqrt(np.mean(envelope_ac ** 2))

    features = {
        f"band_{band_name.lower()}_filtered_rms":
            np.sqrt(np.mean(filtered ** 2)),

        f"band_{band_name.lower()}_envelope_rms":
            envelope_rms,
    }

    energy_features = calculate_characteristic_energy(envelope)

    for feature_name, value in energy_features.items():
        features[f"band_{band_name.lower()}_{feature_name}"] = value

    return features


def extract_recording_features(signal):
    """Extract features for both candidate frequency bands."""

    results = {}

    for band_name, (low, high) in BANDS.items():
        band_features = extract_band_features(
            signal,
            band_name,
            low,
            high,
        )

        results.update(band_features)

    return results


# ============================================================
# MAIN EXTRACTION PIPELINE
# ============================================================

def main():

    all_features = []
    quality_records = []

    processed_count = 0
    skipped_count = 0

    print("=" * 65)
    print("FORGETWIN - TEMPORAL ENVELOPE FEATURE EXTRACTION")
    print("=" * 65)

    for dataset_name, config in DATASETS.items():

        folder = config["folder"]

        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

        files = sorted(
            file for file in folder.iterdir()
            if file.is_file()
            and not file.name.startswith(".")
        )

        if dataset_name == "set2":
            files = [
                file for file in files
                if file.name not in EXCLUDED_SET2_FILES
            ]

        print(f"\n{dataset_name.upper()}")
        print(f"Folder: {folder}")
        print(f"Recordings found: {len(files)}")

        for file_index, file_path in enumerate(files, start=1):

            timestamp = get_timestamp(file_path)

            if pd.isna(timestamp):
                quality_records.append({
                    "dataset": dataset_name,
                    "filename": file_path.name,
                    "timestamp": None,
                    "status": "skipped_invalid_timestamp",
                    "raw_rms": np.nan,
                    "reason": "Filename timestamp could not be parsed",
                })

                skipped_count += 1
                continue

            try:
                recording = read_recording(file_path)

                for bearing, channel in config["channels"].items():

                    if channel >= recording.shape[1]:
                        raise ValueError(
                            f"Channel {channel} missing from recording."
                        )

                    signal = recording[:, channel]

                    raw_rms = np.sqrt(np.mean(signal ** 2))
                    peak_to_peak = np.ptp(signal)
                    max_abs = np.max(np.abs(signal))

                    # Keep near-zero recordings in quality report,
                    # but do not calculate potentially misleading spectra.
                    if raw_rms < MIN_RAW_RMS:

                        quality_records.append({
                            "dataset": dataset_name,
                            "bearing": bearing,
                            "filename": file_path.name,
                            "timestamp": timestamp,
                            "status": "skipped_near_zero",
                            "raw_rms": raw_rms,
                            "peak_to_peak": peak_to_peak,
                            "max_abs": max_abs,
                            "reason": "Raw RMS below configured threshold",
                        })

                        skipped_count += 1
                        continue

                    features = extract_recording_features(signal)

                    row = {
                        "dataset": dataset_name,
                        "bearing": bearing,
                        "sensor_id": f"{bearing}_S1",
                        "timestamp": timestamp,
                        "filename": file_path.name,
                        "documented_defect": config[
                            "documented_defects"
                        ].get(bearing, "Not documented"),
                        "raw_rms": raw_rms,
                        "raw_peak_to_peak": peak_to_peak,
                        "raw_max_abs": max_abs,
                    }

                    row.update(features)

                    all_features.append(row)

                    quality_records.append({
                        "dataset": dataset_name,
                        "bearing": bearing,
                        "filename": file_path.name,
                        "timestamp": timestamp,
                        "status": "processed",
                        "raw_rms": raw_rms,
                        "peak_to_peak": peak_to_peak,
                        "max_abs": max_abs,
                        "reason": "",
                    })

                    processed_count += 1

            except Exception as error:

                quality_records.append({
                    "dataset": dataset_name,
                    "filename": file_path.name,
                    "timestamp": timestamp,
                    "status": "error",
                    "raw_rms": np.nan,
                    "reason": str(error),
                })

                skipped_count += 1

            if file_index % 250 == 0:
                print(
                    f"  Files: {file_index}/{len(files)} | "
                    f"Sensor recordings processed: {processed_count}"
                )

        print(f"Completed {dataset_name.upper()}.")

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    features_df = pd.DataFrame(all_features)
    quality_df = pd.DataFrame(quality_records)

    if not features_df.empty:
        features_df = features_df.sort_values(
            ["dataset", "bearing", "timestamp"]
        ).reset_index(drop=True)

    features_path = (
        OUTPUT_DIR / "all_temporal_envelope_features.csv"
    )

    quality_path = (
        OUTPUT_DIR / "temporal_envelope_quality_report.csv"
    )

    features_df.to_csv(features_path, index=False)
    quality_df.to_csv(quality_path, index=False)

    print("\n" + "=" * 65)
    print("EXTRACTION COMPLETE")
    print("=" * 65)

    print(f"Processed sensor recordings: {processed_count}")
    print(f"Skipped/error count: {skipped_count}")
    print(f"Feature rows: {len(features_df)}")

    print("\nRows by dataset and bearing:")

    if not features_df.empty:
        print(
            features_df.groupby(
                ["dataset", "bearing"]
            ).size().to_string()
        )

    print("\nQuality status:")
    if not quality_df.empty:
        print(quality_df["status"].value_counts().to_string())

    print(f"\nFeatures saved to:\n{features_path}")
    print(f"\nQuality report saved to:\n{quality_path}")


if __name__ == "__main__":
    main()
