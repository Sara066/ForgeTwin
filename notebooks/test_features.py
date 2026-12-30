
from pathlib import Path
import sys
import pandas as pd

# Add project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_extraction.vibration_features import (
    extract_recording_features
)

DATA_DIR = PROJECT_ROOT / "data/raw/IMS/IMS/1st_test"

files = sorted(
    [f for f in DATA_DIR.rglob("*") if f.is_file()],
    key=lambda f: f.name
)

# Load first recording
data = pd.read_csv(files[0], sep=r"\s+", header=None)

# Extract features
features = extract_recording_features(data)

print("Feature shape:", features.shape)
print("\nExtracted features:")
print(features.T)
