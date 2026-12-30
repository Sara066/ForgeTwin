
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

path = (
    ROOT
    / "data/processed/model_diagnostics/"
    / "corrected_training_composition/"
    / "all_predictions.csv"
)

df = pd.read_csv(path)
df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df[
    (df["dataset"] == "set1")
    & (df["sensor_id"] == "B4_S1")
    & (df["model"] == "all8_retrained")
].copy()

df = df.sort_values("timestamp").reset_index(drop=True)

df["is_anomaly"] = (
    df["is_anomaly"].astype(str).str.lower()
    .map({"true": 1, "false": 0, "1": 1, "0": 0})
)

df["rolling_anomaly_rate"] = (
    df["is_anomaly"]
    .rolling(window=50, min_periods=50)
    .mean() * 100
)

df["rolling_anomaly_count"] = (
    df["is_anomaly"]
    .rolling(window=50, min_periods=50)
    .sum()
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(15, 8),
    sharex=True
)

axes[0].plot(
    df["timestamp"],
    df["rolling_anomaly_rate"]
)

axes[0].axhline(
    30,
    linestyle="--",
    label="Warning threshold (30%)"
)

axes[0].axhline(
    60,
    linestyle=":",
    label="Critical threshold (60%)"
)

axes[0].set_ylabel("Rolling anomaly rate (%)")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    df["timestamp"],
    df["rolling_anomaly_count"]
)

axes[1].set_ylabel("Anomalies in last 50")
axes[1].set_xlabel("Timestamp")
axes[1].grid(alpha=0.3)

plt.suptitle(
    "Set1 B4_S1 — Rolling Anomaly Behaviour"
)

plt.tight_layout()

output = (
    ROOT
    / "data/processed/model_diagnostics/"
    / "b4_rolling_anomaly_analysis.png"
)

plt.savefig(output, dpi=150)
plt.show()

print("Saved:", output)
