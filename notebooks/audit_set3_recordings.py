
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SET3_DIR = (
    PROJECT_ROOT
    / "data" / "raw" / "IMS" / "IMS"
    / "3rd_test" / "4th_test" / "txt"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "interim" / "set3_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SHAPE = (20480, 4)

files = sorted(f for f in SET3_DIR.iterdir() if f.is_file())

print("Total files:", len(files))

results = []
invalid_files = []

for i, file in enumerate(files, start=1):
    try:
        timestamp = pd.to_datetime(
            file.name,
            format="%Y.%m.%d.%H.%M.%S",
            errors="raise"
        )

        data = pd.read_csv(
            file,
            header=None,
            sep=r"\s+"
        ).to_numpy(dtype=np.float64)

        correct_shape = data.shape == EXPECTED_SHAPE
        finite = np.isfinite(data).all()
        missing = np.isnan(data).sum()

        results.append({
            "filename": file.name,
            "timestamp": timestamp,
            "shape": str(data.shape),
            "correct_shape": correct_shape,
            "finite": finite,
            "missing_values": int(missing),
        })

        if not correct_shape or not finite:
            invalid_files.append(file.name)

    except Exception as exc:
        invalid_files.append(file.name)
        print(f"Problem with {file.name}: {exc}")

    if i % 500 == 0:
        print(f"Checked {i}/{len(files)} recordings")

audit = pd.DataFrame(results)

audit.to_csv(
    OUTPUT_DIR / "set3_recording_audit.csv",
    index=False
)

print("\n========== AUDIT SUMMARY ==========")
print("Successfully inspected:", len(audit))
print("Invalid files:", len(invalid_files))

if not audit.empty:
    print(
        "Correct shape:",
        audit["correct_shape"].sum(),
        "/",
        len(audit)
    )

    print(
        "All finite:",
        audit["finite"].sum(),
        "/",
        len(audit)
    )

    timestamps = audit["timestamp"].sort_values()

    gaps = timestamps.diff().dropna()

    print("\nFirst timestamp:", timestamps.iloc[0])
    print("Last timestamp:", timestamps.iloc[-1])

    print("\nRecording interval distribution:")
    print(gaps.value_counts().head(10))

    print("\nLargest recording gaps:")
    print(gaps.sort_values(ascending=False).head(10))

    print("\nDuplicate timestamps:", timestamps.duplicated().sum())

print("\nAudit saved to:", OUTPUT_DIR)
print("========== AUDIT COMPLETE ==========")
