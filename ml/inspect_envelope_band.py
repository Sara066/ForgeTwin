
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import welch, find_peaks


ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = ROOT / "data" / "raw" / "IMS" / "IMS"

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "envelope_analysis"
    / "spectral_inspection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Based on the IMS dataset documentation.
# 20,480 samples are recorded per channel.
FS = 20_000

# One representative sensor for each documented defect-bearing position.
TARGETS = [
    {
        "dataset": "set1",
        "folder": "1st_test",
        "sensor": "B3_S1",
        "channel": 4,
    },
    {
        "dataset": "set1",
        "folder": "1st_test",
        "sensor": "B4_S1",
        "channel": 6,
    },
    {
        "dataset": "set2",
        "folder": "2nd_test",
        "sensor": "B1_S1",
        "channel": 0,
    },
    {
        "dataset": "set3",
        "folder": "3rd_test",
        "sensor": "B3_S1",
        "channel": 2,
    },
]


def get_recording_files(folder, dataset):
    if dataset == "set3":
        folder = folder / "4th_test" / "txt"

    files = [
        p for p in folder.iterdir()
        if p.is_file()
        and re.match(r"\d{4}\.\d{2}\.\d{2}\.", p.name)
    ]

    # Exclude the two previously identified invalid Set 2 recordings.
    if dataset == "set2":
        excluded = {
            "2004.02.19.06.12.39",
            "2004.02.19.06.22.39",
        }
        files = [p for p in files if p.name not in excluded]

    return sorted(files)

def load_signal(path, channel):
    data = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    if channel >= data.shape[1]:
        raise ValueError(
            f"{path.name}: requested channel {channel}, "
            f"but file contains {data.shape[1]} columns."
        )

    signal = data.iloc[:, channel].to_numpy(dtype=float)

    if len(signal) != 20480:
        raise ValueError(
            f"{path.name}: expected 20480 samples, "
            f"got {len(signal)}."
        )

    if not np.isfinite(signal).all():
        raise ValueError(f"Non-finite values in {path.name}")

    return signal


def inspect_spectrum(signal, title, output_name):
    signal = signal - np.mean(signal)

    frequencies, power = welch(
        signal,
        fs=FS,
        nperseg=4096,
        noverlap=2048,
        scaling="density",
    )

    power_db = 10 * np.log10(power + 1e-20)

    # Identify prominent spectral peaks.
    peaks, properties = find_peaks(
        power_db,
        prominence=3,
        distance=5,
    )

    strongest = sorted(
        peaks,
        key=lambda idx: power_db[idx],
        reverse=True,
    )[:15]

    print(f"\n{title}")
    print("-" * 65)
    print("Top spectral peaks:")

    for idx in strongest:
        print(
            f"{frequencies[idx]:10.2f} Hz"
            f" | {power_db[idx]:8.2f} dB"
        )

    plt.figure(figsize=(12, 5))

    plt.plot(frequencies, power_db, linewidth=0.8)

    plt.xlim(0, FS / 2)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power spectral density (dB)")
    plt.title(title)
    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_path = OUTPUT_DIR / output_name
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"Plot saved: {output_path}")


def main():
    print("IMS ENVELOPE ANALYSIS: INITIAL SPECTRAL INSPECTION")
    print(f"Raw root: {RAW_ROOT}")
    print(f"Assumed sampling frequency: {FS} Hz")

    for target in TARGETS:

        folder = RAW_ROOT / target["folder"]

        if not folder.exists():
            raise FileNotFoundError(folder)

        files = get_recording_files(folder, target["dataset"])

        if len(files) < 3:
            raise ValueError(
                f"Not enough recordings in {folder}"
            )

        # Inspect early, middle and late recordings.
        selected = {
            "early": files[0],
            "middle": files[len(files) // 2],
            "late": files[-1],
        }

        for stage, path in selected.items():

            signal = load_signal(
                path,
                target["channel"],
            )

            title = (
                f'{target["dataset"].upper()} '
                f'{target["sensor"]} | {stage} | {path.name}'
            )

            output_name = (
                f'{target["dataset"]}_'
                f'{target["sensor"]}_{stage}.png'
            )

            inspect_spectrum(
                signal,
                title,
                output_name,
            )

    print("\nSpectral inspection completed.")
    print(f"Plots saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
