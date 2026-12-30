
from pathlib import Path
import pandas as pd

# Path to extracted NASA IMS Set 1
DATA_DIR = Path("data/raw/IMS/IMS/1st_test")

# Get all recording files in chronological order
files = sorted(
    [f for f in DATA_DIR.rglob("*") if f.is_file()],
    key=lambda f: f.name
)

print("Total recordings:", len(files))

# Select the first recording
file_path = files[0]

print("\nSelected file:", file_path.name)
print("File size:", file_path.stat().st_size, "bytes")

# NASA IMS files are tab-separated numerical sensor readings
data = pd.read_csv(file_path, sep=r"\s+", header=None)

print("\nDataset shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())

print("\nData types:")
print(data.dtypes)

print("\nStatistical summary:")
print(data.describe())


import matplotlib.pyplot as plt
import numpy as np

# Sampling frequency: 20 kHz
sampling_rate = 20000

# Time axis in seconds
time = np.arange(len(data)) / sampling_rate

# Plot all 8 sensor channels
fig, axes = plt.subplots(4, 2, figsize=(14, 10))

for channel in range(8):
    ax = axes[channel // 2, channel % 2]

    ax.plot(time, data[channel], linewidth=0.5)
    ax.set_title(f"Sensor Channel {channel}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Vibration amplitude")
    ax.grid(True, alpha=0.3)

plt.suptitle("NASA IMS - First Bearing Recording", fontsize=15)
plt.tight_layout()
plt.show()
