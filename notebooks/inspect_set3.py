
from pathlib import Path

import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SET3_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "IMS"
    / "IMS"
    / "3rd_test"
    / "4th_test"
    / "txt"
)


# --------------------------------------------------
# 2. VERIFY DIRECTORY
# --------------------------------------------------

print("=" * 60)
print("NASA IMS SET 3 - DATASET INSPECTION")
print("=" * 60)

print("\nSet 3 directory:")
print(SET3_DIR)

if not SET3_DIR.exists():
    raise FileNotFoundError(
        f"Set 3 directory not found: {SET3_DIR}"
    )


# --------------------------------------------------
# 3. IDENTIFY RECORDING FILES
# --------------------------------------------------

files = sorted(
    file
    for file in SET3_DIR.iterdir()
    if file.is_file()
)

print("\n========== FILE INFORMATION ==========")

print("Total files:", len(files))

if len(files) == 0:
    raise ValueError("No recording files found.")

print("\nFirst 5 files:")
for file in files[:5]:
    print(file.name)

print("\nLast 5 files:")
for file in files[-5:]:
    print(file.name)


# --------------------------------------------------
# 4. INSPECT SAMPLE RECORDING
# --------------------------------------------------

sample_file = files[0]

print("\n========== SAMPLE RECORDING ==========")
print("Filename:", sample_file.name)

sample_data = pd.read_csv(
    sample_file,
    header=None,
    sep=r"\s+"
)

sample_data = sample_data.astype(np.float64)

print("Shape:", sample_data.shape)
print("Number of channels:", sample_data.shape[1])
print("Samples per channel:", sample_data.shape[0])

print("Data type:", sample_data.dtypes.unique())

print(
    "Missing values:",
    sample_data.isnull().sum().sum()
)

print(
    "All values finite:",
    np.isfinite(sample_data.to_numpy()).all()
)

print("\nFirst 5 rows:")
print(sample_data.head())


# --------------------------------------------------
# 5. DESCRIPTIVE STATISTICS
# --------------------------------------------------

print("\n========== DESCRIPTIVE STATISTICS ==========")

print(sample_data.describe())


# --------------------------------------------------
# 6. VERIFY EXPECTED FORMAT
# --------------------------------------------------

print("\n========== VALIDATION ==========")

EXPECTED_FILES = 4448
EXPECTED_SAMPLES = 20480
EXPECTED_CHANNELS = 4

if len(files) == EXPECTED_FILES:
    print("PASS: Expected recording count.")
else:
    print(
        f"WARNING: Expected {EXPECTED_FILES} files, "
        f"found {len(files)}."
    )

if sample_data.shape == (
    EXPECTED_SAMPLES,
    EXPECTED_CHANNELS
):
    print("PASS: Expected sample shape (20480, 4).")
else:
    print(
        "WARNING: Unexpected sample shape:",
        sample_data.shape
    )

if sample_data.isnull().sum().sum() == 0:
    print("PASS: No missing values in sample.")
else:
    print("WARNING: Missing values found.")

if np.isfinite(sample_data.to_numpy()).all():
    print("PASS: All sample values are finite.")
else:
    print("WARNING: Non-finite values found.")

print("\n========== INSPECTION COMPLETE ==========")
