from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert, periodogram


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "IMS" / "IMS"
OUTPUT = ROOT / "data" / "processed" / "envelope_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

FS = 20_000

# Provisional characteristic frequencies for the IMS bearing geometry.
# Treat these as approximate targets, not confirmed fault labels.
FAULT_FREQUENCIES = {
    "BPFO": 236.4,
    "BPFI": 296.9,
    "BSF": 139.9,
    "FTF": 14.78,
}

BANDS = {
    "A_3000_5000": (3000, 5000),
    "B_3500_5500": (3500, 5500),
    "C_4500_6500": (4500, 6500),
    "D_6500_8500": (6500, 8500),
}

CASES = [
    {
        "dataset": "set1",
        "bearing": "B3",
        "sensor": "B3_S1",
        "folder": RAW / "1st_test",
        "channel": 4,
    },
    {
        "dataset": "set1",
        "bearing": "B4",
        "sensor": "B4_S1",
        "folder": RAW / "1st_test",
        "channel": 6,
    },
    {
        "dataset": "set2",
        "bearing": "B1",
        "sensor": "B1_S1",
        "folder": RAW / "2nd_test",
        "channel": 0,
    },
    {
        "dataset": "set3",
        "bearing": "B3",
        "sensor": "B3_S1",
        "folder": RAW / "3rd_test" / "4th_test" / "txt",
        "channel": 2,
    },
]

EXCLUDED_SET2 = {
    "2004.02.19.06.12.39",
    "2004.02.19.06.22.39",
}

# Skip recordings whose RMS is below this value for spectral comparison.
# The recording is still included in the quality output.
MIN_RMS = 0.01

FREQUENCY_TOLERANCE_HZ = 3.0


def load_recording(path, channel):
    data = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    if channel >= data.shape[1]:
        raise ValueError(
            f"{path.name}: channel {channel} unavailable"
        )

    signal = data.iloc[:, channel].to_numpy(dtype=float)

    if len(signal) != 20480:
        raise ValueError(
            f"{path.name}: expected 20480 samples, got {len(signal)}"
        )

    if not np.isfinite(signal).all():
        raise ValueError(f"{path.name}: non-finite samples")

    return signal


def select_recordings(case):
    
    files = sorted(
        p for p in case["folder"].iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
   

    if case["dataset"] == "set2":
        files = [
            p for p in files
            if p.stem not in EXCLUDED_SET2
        ]

    if len(files) < 3:
        raise ValueError(
            f"Not enough recordings in {case['folder']}"
        )

    return {
        "early": files[0],
        "middle": files[len(files) // 2],
        "late": files[-1],
    }


def calculate_envelope_metrics(signal):
    centered = signal - np.mean(signal)

    rms = float(np.sqrt(np.mean(centered ** 2)))
    peak_to_peak = float(np.ptp(signal))

    # Approximate clipping indicator: fraction of samples close to
    # the absolute signal limit of 5 g.
    clipping_fraction = float(
        np.mean(np.abs(signal) >= 4.99)
    )

    return rms, peak_to_peak, clipping_fraction


def envelope_spectrum(filtered):
    envelope = np.abs(hilbert(filtered))
    envelope = envelope - np.mean(envelope)

    frequencies, power = periodogram(
        envelope,
        fs=FS,
        window="hann",
        detrend=False,
        scaling="spectrum",
    )

    return envelope, frequencies, power


def target_energy_fraction(frequencies, power, target):
    total_mask = (
        (frequencies >= 10) &
        (frequencies <= 1000)
    )

    total_power = np.sum(power[total_mask])

    if total_power <= 0:
        return 0.0

    target_power = 0.0

    # Include the first three harmonics.
    for harmonic in (1, 2, 3):
        center = target * harmonic

        mask = (
            (frequencies >= center - FREQUENCY_TOLERANCE_HZ) &
            (frequencies <= center + FREQUENCY_TOLERANCE_HZ)
        )

        target_power += np.sum(power[mask])

    return float(target_power / total_power)


def strongest_target_peak(frequencies, power, target):
    mask = (
        (frequencies >= target - FREQUENCY_TOLERANCE_HZ) &
        (frequencies <= target + FREQUENCY_TOLERANCE_HZ)
    )

    if not np.any(mask):
        return np.nan

    local_indices = np.where(mask)[0]
    peak_index = local_indices[
        np.argmax(power[local_indices])
    ]

    return float(frequencies[peak_index])


results = []
quality_results = []

for case in CASES:
    recordings = select_recordings(case)

    print(
        f"\nProcessing {case['dataset']} "
        f"{case['sensor']}"
    )

    for stage, path in recordings.items():
        signal = load_recording(path, case["channel"])

        rms, peak_to_peak, clipping_fraction = (
            calculate_envelope_metrics(signal)
        )

        quality_results.append({
            "dataset": case["dataset"],
            "sensor": case["sensor"],
            "stage": stage,
            "filename": path.name,
            "raw_rms": rms,
            "peak_to_peak": peak_to_peak,
            "clipping_fraction": clipping_fraction,
        })

        print(
            f"  {stage}: {path.name} | "
            f"RMS={rms:.5f} | "
            f"clipping={clipping_fraction:.4%}"
        )

        if rms < MIN_RMS:
            print("    Skipped: near-zero signal amplitude.")
            continue

        for band_name, (low, high) in BANDS.items():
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

            envelope, frequencies, power = (
                envelope_spectrum(filtered)
            )

            envelope_ac_rms = float(
                np.sqrt(np.mean(envelope ** 2))
            )

            row = {
                "dataset": case["dataset"],
                "bearing": case["bearing"],
                "sensor": case["sensor"],
                "stage": stage,
                "filename": path.name,
                "band": band_name,
                "filtered_rms": filtered_rms,
                "envelope_ac_rms": envelope_ac_rms,
            }

            for fault_name, target in FAULT_FREQUENCIES.items():
                row[f"{fault_name}_energy_fraction"] = (
                    target_energy_fraction(
                        frequencies,
                        power,
                        target,
                    )
                )

                row[f"{fault_name}_peak_hz"] = (
                    strongest_target_peak(
                        frequencies,
                        power,
                        target,
                    )
                )

            results.append(row)


results_df = pd.DataFrame(results)
quality_df = pd.DataFrame(quality_results)

results_path = OUTPUT / "candidate_band_comparison.csv"
quality_path = OUTPUT / "candidate_band_quality.csv"

results_df.to_csv(results_path, index=False)
quality_df.to_csv(quality_path, index=False)

print("\nComparison complete.")
print(f"Results: {results_path}")
print(f"Quality: {quality_path}")

if not results_df.empty:
    print("\nFiltered RMS by sensor, stage and band:")
    print(
        results_df.pivot_table(
            index=["sensor", "stage"],
            columns="band",
            values="filtered_rms",
        ).round(5).to_string()
    )

    print("\nEnvelope RMS by sensor, stage and band:")
    print(
        results_df.pivot_table(
            index=["sensor", "stage"],
            columns="band",
            values="envelope_ac_rms",
        ).round(5).to_string()
    )