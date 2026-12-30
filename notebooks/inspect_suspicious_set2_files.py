
from pathlib import Path
import numpy as np
import pandas as pd

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Set 2 raw data directory
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "IMS" / "IMS" / "2nd_test"

# Four recordings selected for inspection
SUSPICIOUS_FILES = [
    "2004.02.19.06.12.39",
    "2004.02.19.06.22.39",
    "2004.02.19.05.42.39",
    "2004.02.19.05.02.39",
]

CHANNEL_NAMES = ["B1_S1", "B2_S1", "B3_S1", "B4_S1"]

def inspect_recording(filename):
    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"\nFile not found: {file_path}")
        return

    data = pd.read_csv(
        file_path,
        header=None,
        sep=r"\s+"
    ).astype(np.float64)

    print("\n" + "=" * 75)
    print(f"RECORDING: {filename}")
    print("=" * 75)

    print(f"Data shape: {data.shape}")

    for channel_index, channel_name in enumerate(CHANNEL_NAMES):
        signal = data.iloc[:, channel_index].to_numpy()

        print(f"\n--- {channel_name} ---")

        print(f"Unique values: {np.unique(signal).size}")
        print(f"Zero fraction: {np.mean(signal == 0):.4f}")
        print(f"Minimum: {signal.min():.6f}")
        print(f"Maximum: {signal.max():.6f}")
        print(f"Mean: {signal.mean():.6f}")
        print(f"RMS: {np.sqrt(np.mean(signal ** 2)):.6f}")
        print(f"Standard deviation: {signal.std():.6f}")

        print("\nFirst 30 samples:")
        print(signal[:30])

        print("\nLast 30 samples:")
        print(signal[-30:])

def main():
    for filename in SUSPICIOUS_FILES:
        inspect_recording(filename)

if __name__ == "__main__":
    main()
