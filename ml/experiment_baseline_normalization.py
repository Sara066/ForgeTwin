"""Train on normalised Set 1 baselines, test frozen on Sets 2 and 3.
Each sensor is scaled by the median/MAD of its own first 20% of recordings."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
PATHS = {
    "set1": DATA / "ims_set1_sensor_features.csv",
    "set2": DATA / "ml_sensor_agnostic/set2_cleaned/ims_set2_cleaned_features.csv",
    "set3": DATA / "ims_set3_sensor_features.csv",
}
FEATURES = ["rms", "std", "kurtosis", "crest_factor", "peak_to_peak"]
BASELINE_FRACTION = 0.20
# Same sustained-alarm rule as evaluate_isolation_forest.py
ROLLING_WINDOW = 50
ALARM_RATE = 0.50
CONSECUTIVE_WINDOWS = 3


def first_alarm(group):
    """Describe the first sustained alarm and the time left in the run."""
    high = group["anomaly"].astype(float).rolling(ROLLING_WINDOW).mean() >= ALARM_RATE
    sustained = high.astype(int).rolling(CONSECUTIVE_WINDOWS).sum() == CONSECUTIVE_WINDOWS
    if not sustained.any():
        return "no sustained alarm"
    when = group.loc[sustained, "timestamp"].iloc[0]
    hours = (group["timestamp"].iloc[-1] - when).total_seconds() / 3600
    return f"first alarm {when}, {hours:.1f} h before run end"


def normalise(path):
    """Return the rows scaled per sensor, with an is_baseline flag."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    parts = []
    for _, group in df.groupby("sensor_id"):
        group = group.sort_values("timestamp").copy()
        n = int(len(group) * BASELINE_FRACTION)
        base = group[FEATURES].iloc[:n]
        median = base.median()
        mad = (base - median).abs().median() * 1.4826
        # Floor the scale so a very flat baseline cannot blow up the scores.
        scale = pd.concat([mad, 0.05 * median.abs()], axis=1).max(axis=1)
        group[FEATURES] = (group[FEATURES] - median) / scale.clip(lower=1e-10)
        group["is_baseline"] = [True] * n + [False] * (len(group) - n)
        parts.append(group)
    return pd.concat(parts)


runs = {name: normalise(path) for name, path in PATHS.items()}

# One pooled model, fitted on Set 1 healthy-period rows only.
model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)
model.fit(runs["set1"].loc[runs["set1"]["is_baseline"], FEATURES])

for name, df in runs.items():
    df["anomaly"] = model.predict(df[FEATURES]) == -1
    print(f"\n{name}: anomaly rate (%) by stage of the later recordings")
    for sensor, group in df[~df["is_baseline"]].groupby("sensor_id"):
        third = len(group) // 3
        early = group["anomaly"].iloc[:third].mean() * 100
        middle = group["anomaly"].iloc[third:-third].mean() * 100
        late = group["anomaly"].iloc[-third:].mean() * 100
        print(f"  {sensor}: early {early:5.1f}  middle {middle:5.1f}  late {late:5.1f} | {first_alarm(group)}")