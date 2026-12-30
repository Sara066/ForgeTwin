
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw" / "IMS" / "IMS"

RECORDINGS = [
    ("set1", "1st_test", "2003.10.22.12.06.24", 4),
    ("set1", "1st_test", "2003.11.15.18.18.46", 4),
    ("set1", "1st_test", "2003.11.25.23.39.56", 4),
    ("set2", "2nd_test", "2004.02.12.10.32.39", 0),
    ("set2", "2nd_test", "2004.02.15.20.22.39", 0),
    ("set2", "2nd_test", "2004.02.19.06.02.39", 0),
    ("set3", "3rd_test/4th_test/txt",
     "2004.03.04.09.27.46", 2),
    ("set3", "3rd_test/4th_test/txt",
     "2004.03.26.19.51.57", 2),
    ("set3", "3rd_test/4th_test/txt",
     "2004.04.18.02.42.55", 2),
]

rows = []

for dataset, folder, filename, channel in RECORDINGS:

    path = RAW / folder / filename

    data = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    signal = data.iloc[:, channel].to_numpy(dtype=float)

    rows.append({
        "dataset": dataset,
        "filename": filename,
        "channel": channel,
        "samples": len(signal),
        "mean": np.mean(signal),
        "std": np.std(signal),
        "rms": np.sqrt(np.mean(signal ** 2)),
        "peak_to_peak": np.ptp(signal),
        "min": np.min(signal),
        "max": np.max(signal),
    })

result = pd.DataFrame(rows)

print(result.to_string(index=False))

output = (
    ROOT / "data" / "processed"
    / "envelope_analysis"
    / "recording_quality_check.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output, index=False)

print(f"\nSaved: {output}")
