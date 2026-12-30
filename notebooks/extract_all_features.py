
from pathlib import Path
import sys
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_extraction.vibration_features import (
    extract_recording_features
)

# Dataset paths
DATA_DIR = PROJECT_ROOT / "data/raw/IMS/IMS/1st_test"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Get all recordings
files = sorted(
    [f for f in DATA_DIR.rglob("*") if f.is_file()],
    key=lambda f: f.name
)

print("Total recordings found:", len(files))

all_features = []

# Process recordings one at a time
for index, file_path in enumerate(files, start=1):

    try:
        # Read vibration data
        data = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None
        )

        # Extract 56 features
        features = extract_recording_features(data)

        # Convert features into a dictionary
        record = features.iloc[0].to_dict()

        # Extract timestamp from filename
        record["timestamp"] = pd.to_datetime(
            file_path.name,
            format="%Y.%m.%d.%H.%M.%S"
        )

        record["filename"] = file_path.name

        all_features.append(record)

        if index % 100 == 0:
            print(f"Processed {index}/{len(files)} recordings")

    except Exception as error:
        raise RuntimeError(
            f"Failed to process {file_path.name}: {error}"
        ) from error

# Create final feature dataset
feature_dataset = pd.DataFrame(all_features)

# Arrange timestamp and filename first
columns = ["timestamp", "filename"] + [
    col for col in feature_dataset.columns
    if col not in ["timestamp", "filename"]
]

feature_dataset = feature_dataset[columns]

# Sort chronologically
feature_dataset = feature_dataset.sort_values("timestamp")

# Save dataset
output_path = OUTPUT_DIR / "ims_set1_features.csv"
feature_dataset.to_csv(output_path, index=False)

print("\nFeature extraction completed!")
print("Total rows:", len(feature_dataset))
print("Total columns:", len(feature_dataset.columns))
print("Saved to:", output_path)

print("\nFirst 5 rows:")
print(feature_dataset.head())

print("\nDataset information:")
print(feature_dataset.info())
