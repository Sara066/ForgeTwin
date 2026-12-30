
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert, periodogram


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw" / "IMS" / "IMS"

OUTPUT = (
    ROOT
    / "data"
    / "processed"
    / "envelope_analysis"
    / "comparative_analysis"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FS = 20000
MIN_RMS = 0.01

BANDS = {
    "A_3000_5000": (3000, 5000),
    "B_3500_5500": (3500, 5500),
    "C_4500_6500": (4500, 6500),
    "D_6500_8500": (6500, 8500),
}

# Provisional characteristic frequencies.
FAULT_FREQUENCIES = {
    "BPFO": 236.4,
    "BPFI": 296.9,
    "BSF": 139.9,
    "FTF": 14.78,
}

FREQUENCY_TOLERANCE_HZ = 3.0

EXCLUDED_SET2 = {
    "2004.02.19.06.12.39",
    "2004.02.19.06.22.39",
}

# One sensor per bearing, consistently across datasets.
DATASETS = {
    "set1": {
        "folder": RAW / "1st_test",
        "channels": {
            "B1": 0,
            "B2": 2,
            "B3": 4,
            "B4": 6,
        },
        "documented_defect": {
            "B1": "Not documented",
            "B2": "Not documented",
            "B3": "Inner race",
            "B4": "Roller element",
        },
    },

    "set2": {
        "folder": RAW / "2nd_test",
        "channels": {
            "B1": 0,
            "B2": 1,
            "B3": 2,
            "B4": 3,
        },
        "documented_defect": {
            "B1": "Outer race",
            "B2": "Not documented",
            "B3": "Not documented",
            "B4": "Not documented",
        },
    },

    "set3": {
        "folder": RAW / "3rd_test" / "4th_test" / "txt",
        "channels": {
            "B1": 0,
            "B2": 1,
            "B3": 2,
            "B4": 3,
        },
        "documented_defect": {
            "B1": "Not documented",
            "B2": "Not documented",
            "B3": "Outer race",
            "B4": "Not documented",
        },
    },
}


# ============================================================
# DATA LOADING
# ============================================================

def get_recording_files(dataset_name, config):
    folder = config["folder"]

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )

    if dataset_name == "set2":
        files = [
            p for p in files
            if p.name not in EXCLUDED_SET2
            and p.stem not in EXCLUDED_SET2
        ]

    if not files:
        raise ValueError(f"No recordings found for {dataset_name}")

    return files


def load_recording(path):
    data = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    values = data.to_numpy(dtype=float)

    if values.shape[0] != 20480:
        raise ValueError(
            f"{path.name}: unexpected sample count {values.shape}"
        )

    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: non-finite values")

    return values


# ============================================================
# RECORDING SELECTION
# ============================================================

def recording_rms(signal):
    centered = signal - np.mean(signal)
    return float(np.sqrt(np.mean(centered ** 2)))


def select_stage_recording(files, channel, stage):
    """
    Select early, middle and late recordings.

    If the selected recording has near-zero amplitude,
    search for the nearest valid recording in the relevant
    direction. This is especially useful for the final
    Set 3 recordings.
    """

    n = len(files)

    if stage == "early":
        target = 0
        search_order = list(range(0, n))

    elif stage == "middle":
        target = n // 2
        search_order = sorted(
            range(n),
            key=lambda i: abs(i - target)
        )

    else:
        target = n - 1
        search_order = list(range(n - 1, -1, -1))

    # First try the selected index, then nearby alternatives.
    if stage == "early":
        search_order = sorted(
            search_order,
            key=lambda i: abs(i - target)
        )

    for index in search_order:
        path = files[index]

        try:
            data = load_recording(path)
            signal = data[:, channel]
            rms = recording_rms(signal)

            if rms >= MIN_RMS:
                return path, signal, rms

        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")

    return None, None, None


# ============================================================
# ENVELOPE ANALYSIS
# ============================================================

def get_envelope_spectrum(filtered_signal):
    envelope = np.abs(hilbert(filtered_signal))

    envelope = envelope - np.mean(envelope)

    frequencies, power = periodogram(
        envelope,
        fs=FS,
        window="hann",
        detrend=False,
        scaling="spectrum",
    )

    envelope_rms = float(
        np.sqrt(np.mean(envelope ** 2))
    )

    return frequencies, power, envelope_rms


def calculate_target_energy(frequencies, power, target):
    """
    Energy around the first three harmonics of a
    characteristic frequency, divided by total
    envelope spectral energy from 10 to 1000 Hz.
    """

    total_mask = (
        (frequencies >= 10) &
        (frequencies <= 1000)
    )

    total_energy = np.sum(power[total_mask])

    if total_energy <= 0:
        return 0.0

    target_energy = 0.0

    for harmonic in (1, 2, 3):
        center = target * harmonic

        mask = (
            (frequencies >= center - FREQUENCY_TOLERANCE_HZ) &
            (frequencies <= center + FREQUENCY_TOLERANCE_HZ)
        )

        target_energy += np.sum(power[mask])

    return float(target_energy / total_energy)


def strongest_target_peak(frequencies, power, target):
    mask = (
        (frequencies >= target - FREQUENCY_TOLERANCE_HZ) &
        (frequencies <= target + FREQUENCY_TOLERANCE_HZ)
    )

    if not np.any(mask):
        return np.nan

    indices = np.where(mask)[0]

    best = indices[
        np.argmax(power[indices])
    ]

    return float(frequencies[best])


def analyse_recording(signal, band_name, low, high):
    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=FS,
        output="sos",
    )

    filtered = sosfiltfilt(sos, signal)

    filtered_rms = float(
        np.sqrt(np.mean(filtered ** 2))
    )

    frequencies, power, envelope_rms = (
        get_envelope_spectrum(filtered)
    )

    result = {
        "band": band_name,
        "filtered_rms": filtered_rms,
        "envelope_rms": envelope_rms,
    }

    for fault_name, target in FAULT_FREQUENCIES.items():

        result[f"{fault_name}_energy_fraction"] = (
            calculate_target_energy(
                frequencies,
                power,
                target,
            )
        )

        result[f"{fault_name}_peak_hz"] = (
            strongest_target_peak(
                frequencies,
                power,
                target,
            )
        )

    return result


# ============================================================
# MAIN ANALYSIS
# ============================================================

comparison_results = []
quality_results = []

for dataset_name, config in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"PROCESSING {dataset_name.upper()}")
    print("=" * 65)

    files = get_recording_files(dataset_name, config)

    print(f"Valid filename count: {len(files)}")

    for bearing, channel in config["channels"].items():

        sensor_id = f"{bearing}_S1"

        defect = config["documented_defect"][bearing]

        print(f"\n{sensor_id} | {defect}")

        for stage in ("early", "middle", "late"):

            path, signal, rms = select_stage_recording(
                files,
                channel,
                stage,
            )

            if path is None:
                print(f"  {stage}: no valid recording found")
                continue

            peak_to_peak = float(np.ptp(signal))

            clipping_fraction = float(
                np.mean(np.abs(signal) >= 4.99)
            )

            quality_results.append({
                "dataset": dataset_name,
                "bearing": bearing,
                "sensor": sensor_id,
                "documented_defect": defect,
                "stage": stage,
                "filename": path.name,
                "raw_rms": rms,
                "peak_to_peak": peak_to_peak,
                "clipping_fraction": clipping_fraction,
            })

            print(
                f"  {stage}: {path.name} | "
                f"RMS={rms:.5f}"
            )

            for band_name, (low, high) in BANDS.items():

                metrics = analyse_recording(
                    signal,
                    band_name,
                    low,
                    high,
                )

                row = {
                    "dataset": dataset_name,
                    "bearing": bearing,
                    "sensor": sensor_id,
                    "documented_defect": defect,
                    "stage": stage,
                    "filename": path.name,
                    **metrics,
                }

                comparison_results.append(row)


# ============================================================
# SAVE OUTPUTS
# ============================================================

results_df = pd.DataFrame(comparison_results)
quality_df = pd.DataFrame(quality_results)

results_path = (
    OUTPUT / "comparative_envelope_results.csv"
)

quality_path = (
    OUTPUT / "comparative_recording_quality.csv"
)

summary_path = (
    OUTPUT / "comparative_band_summary.csv"
)

results_df.to_csv(results_path, index=False)
quality_df.to_csv(quality_path, index=False)

if not results_df.empty:

    summary_df = (
        results_df
        .groupby(
            [
                "dataset",
                "bearing",
                "documented_defect",
                "stage",
                "band",
            ],
            as_index=False,
        )
        .agg({
            "filtered_rms": "mean",
            "envelope_rms": "mean",
            "BPFO_energy_fraction": "mean",
            "BPFI_energy_fraction": "mean",
            "BSF_energy_fraction": "mean",
            "FTF_energy_fraction": "mean",
        })
    )

    summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 65)
print("COMPARATIVE ANALYSIS COMPLETE")
print("=" * 65)

print(f"\nResults: {results_path}")
print(f"Quality: {quality_path}")
print(f"Summary: {summary_path}")

print("\nNumber of analysed recordings:", len(quality_df))
print("Number of spectral comparisons:", len(results_df))

print("\nStage-wise envelope RMS:")
if not results_df.empty:
    print(
        results_df.pivot_table(
            index=["dataset", "bearing", "stage"],
            columns="band",
            values="envelope_rms",
        ).round(5).to_string()
    )
