
from pathlib import Path
import sys
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_extraction.sensor_features import (
    extract_recording_sensor_features
)


# Dataset paths
DATA_DIR = PROJECT_ROOT / "data/raw/IMS/IMS/1st_test"

OUTPUT_DIR = PROJECT_ROOT / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Set 1: channel-to-bearing/sensor mapping
# Each bearing has two vibration channels.

SENSOR_CHANNEL_MAP = {
    "B1": {
        "B1_S1": 0,
        "B1_S2": 1
    },
    "B2": {
        "B2_S1": 2,
        "B2_S2": 3
    },
    "B3": {
        "B3_S1": 4,
        "B3_S2": 5
    },
    "B4": {
        "B4_S1": 6,
        "B4_S2": 7
    }
}


# Find recordings
files = sorted(
    [f for f in DATA_DIR.rglob("*") if f.is_file()],
    key=lambda f: f.name
)

print("Total recordings found:", len(files))

all_features = []

# Process each recording
for index, file_path in enumerate(files, start=1):

    try:
        data = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None
        )

        # Validate expected channel count
        if data.shape[1] != 8:
            raise ValueError(
                f"Expected 8 channels, got {data.shape[1]}"
            )

        # Extract features independently for every sensor
        sensor_records = extract_recording_sensor_features(
    data=data,
    sensor_channel_map=SENSOR_CHANNEL_MAP
)

        # Add recording information
        timestamp = pd.to_datetime(
            file_path.name,
            format="%Y.%m.%d.%H.%M.%S"
        )

        for record in sensor_records:
            record["timestamp"] = timestamp
            record["filename"] = file_path.name

        all_features.extend(sensor_records)

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(files)} recordings"
            )

    except Exception as error:
        raise RuntimeError(
            f"Failed to process {file_path.name}: {error}"
        ) from error


# Create long-format dataset
feature_dataset = pd.DataFrame(all_features)

# Arrange columns
columns = [
    "timestamp",
    "filename",
    "bearing_id",
    "sensor_id",
    "source_channel",
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]

feature_dataset = feature_dataset[columns]

# Sort by bearing, sensor and timestamp
feature_dataset = feature_dataset.sort_values(
    ["bearing_id", "sensor_id", "timestamp"]
).reset_index(drop=True)


# Save
output_path = (
    OUTPUT_DIR / "ims_set1_sensor_features.csv"
)

feature_dataset.to_csv(output_path, index=False)

print("\nSensor-wise feature extraction completed!")
print("Total rows:", len(feature_dataset))
print("Total columns:", len(feature_dataset.columns))
print("Saved to:", output_path)

print("\nRows per bearing and sensor:")
print(
    feature_dataset.groupby(
        ["bearing_id", "sensor_id"]
    ).size()
)

print("\nFirst 10 rows:")
print(feature_dataset.head(10))

print("\nDataset information:")
print(feature_dataset.info())
