
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


def extract_channel_features(signal):
    """
    Extract statistical features from one vibration channel.
    """

    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)
    peak_to_peak = np.ptp(signal)
    peak = np.max(np.abs(signal))

    crest_factor = peak / rms if rms != 0 else 0

    return {
        "mean": np.mean(signal),
        "rms": rms,
        "std": std,
        "kurtosis": kurtosis(signal),
        "skewness": skew(signal),
        "crest_factor": crest_factor,
        "peak_to_peak": peak_to_peak
    }


def extract_recording_features(data):
    """
    Extract features from all 8 channels of one recording.
    """

    features = {}

    for channel in range(data.shape[1]):
        channel_features = extract_channel_features(
            data.iloc[:, channel].to_numpy()
        )

        for feature_name, value in channel_features.items():
            features[f"channel_{channel}_{feature_name}"] = value

    return pd.DataFrame([features])
