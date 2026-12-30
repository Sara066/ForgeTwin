
from pathlib import Path
import sys
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.condition_assessment import (
    assess_bearing,
)

PREDICTION_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "predictions"
)

all_assessments = []

for number in range(1, 5):

    bearing = f"bearing_{number}"

    file_path = (
        PREDICTION_DIR
        / f"{bearing}_predictions.csv"
    )

    df = pd.read_csv(file_path)

    assessment, metrics = assess_bearing(df)

    all_assessments.append(assessment)

    print("\n" + "=" * 60)
    print(bearing.upper())
    print("=" * 60)

    print(json.dumps(
        assessment,
        indent=4,
        default=str,
    ))

    # Save the complete time-series metrics.
    output_file = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "ml"
        / f"{bearing}_condition_metrics.csv"
    )

    metrics.to_csv(output_file, index=False)

summary = pd.DataFrame(all_assessments)

summary_file = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "condition_assessment_summary.csv"
)

summary.to_csv(summary_file, index=False)

print("\nCondition assessment completed.")
print(f"Summary saved to: {summary_file}")
