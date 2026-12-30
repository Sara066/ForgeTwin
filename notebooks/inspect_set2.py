
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT
    / "data"
    / "raw"
    / "IMS"
    / "IMS"
    / "2nd_test"
)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Set 2 folder not found: {DATA_DIR}"
    )

files = sorted(
    file for file in DATA_DIR.iterdir()
    if file.is_file()
)

print("Set 2 inspection")
print("----------------")
print("Folder:", DATA_DIR)
print("Total files:", len(files))

print("\nFirst 5 filenames:")
for file in files[:5]:
    print(file.name)

if files:
    sample = pd.read_csv(
        files[0],
        sep=r"\s+",
        header=None
    )

    print("\nFirst file:", files[0].name)
    print("Sample shape:", sample.shape)
    print("\nFirst 5 rows:")
    print(sample.head())

    print("\nData types:")
    print(sample.dtypes)
