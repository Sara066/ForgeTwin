
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


FEATURE_NAMES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak"
]


def extract_sensor_features(signal):
    """
    Extract vibration features from one sensor's signal.

    Each sensor is processed independently.
    """

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("Signal must be one-dimensional.")

    if signal.size == 0:
        raise ValueError("Signal cannot be empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values.")

    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)
    peak_to_peak = np.ptp(signal)
    peak = np.max(np.abs(signal))

    crest_factor = peak / rms if rms != 0 else 0

    return {
        "rms": rms,
        "std": std,
        "kurtosis": kurtosis(signal),
        "crest_factor": crest_factor,
        "peak_to_peak": peak_to_peak
    }

def extract_recording_sensor_features(
    data,
    sensor_channel_map
):

    """
    Extract features independently for every configured sensor
    in one recording.

    sensor_channel_map format:

    {
        "B1": {"B1_S1": 0, "B1_S2": 1},
        "B2": {"B2_S1": 2, "B2_S2": 3}
    }

    Returns one row per sensor.
    """

    records = []

    for bearing_id, sensors in sensor_channel_map.items():

        for sensor_id, channel_index in sensors.items():

            if channel_index < 0 or channel_index >= data.shape[1]:
                raise ValueError(
                    f"Invalid channel {channel_index} "
                    f"for sensor {sensor_id}."
                )

            signal = data.iloc[:, channel_index].to_numpy()

            features = extract_sensor_features(signal)

            record = {
                "bearing_id": bearing_id,
                "sensor_id": sensor_id,
                "source_channel": channel_index,
                **features
            }

            records.append(record)

    return records
