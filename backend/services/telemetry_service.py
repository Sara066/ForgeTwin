
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ml.feature_extraction.sensor_features import (
    extract_sensor_features
)
from backend.services.ml_inference import MLInferenceService


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset-specific sensor/channel mappings.
SENSOR_CHANNEL_MAPS = {
    "set1": {
        "B1": {"B1_S1": 0, "B1_S2": 1},
        "B2": {"B2_S1": 2, "B2_S2": 3},
        "B3": {"B3_S1": 4, "B3_S2": 5},
        "B4": {"B4_S1": 6, "B4_S2": 7},
    },
    "set2": {
        "B1": {"B1_S1": 0},
        "B2": {"B2_S1": 1},
        "B3": {"B3_S1": 2},
        "B4": {"B4_S1": 3},
    },
    "set3": {
        "B1": {"B1_S1": 0},
        "B2": {"B2_S1": 1},
        "B3": {"B3_S1": 2},
        "B4": {"B4_S1": 3},
    },
}

FEATURE_NAMES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]


class TelemetryService:

    def __init__(self):
        self.inference_service = MLInferenceService()

    @staticmethod
    def resolve_path(relative_path: str) -> Path:
        """
        Resolve a project-relative path and prevent access outside
        the project directory.
        """
        path = (PROJECT_ROOT / relative_path).resolve()

        try:
            path.relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            raise ValueError("Path must be inside the project directory.")

        if not path.exists():
            raise FileNotFoundError(f"Path not found: {relative_path}")

        return path

    @staticmethod
    def parse_timestamp(file_path: Path):
        """
        Extract NASA IMS timestamp from filename.
        Expected format: YYYY.MM.DD.HH.MM.SS
        """
        match = re.search(
            r"\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}",
            file_path.name
        )

        if not match:
            raise ValueError(
                f"Cannot extract timestamp from {file_path.name}"
            )

        return pd.to_datetime(
            match.group(),
            format="%Y.%m.%d.%H.%M.%S"
        )

    @staticmethod
    def read_recording(file_path: Path, expected_channels: int):
        """
        Read one whitespace-separated NASA IMS recording.
        """
        data = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
            engine="python"
        )

        if data.shape[1] != expected_channels:
            raise ValueError(
                f"{file_path.name}: expected {expected_channels} "
                f"channels, found {data.shape[1]}."
            )

        values = data.to_numpy(dtype=np.float64)

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{file_path.name} contains invalid values."
            )

        if np.all(values == 0):
            raise ValueError(
                f"{file_path.name} contains an all-zero recording."
            )

        return data

    def process_recording(self, file_path: Path, dataset: str):
        """
        Extract features and run ML inference for every sensor
        in one recording.
        """
        if dataset not in SENSOR_CHANNEL_MAPS:
            raise ValueError(f"Unsupported dataset: {dataset}")

        channel_map = SENSOR_CHANNEL_MAPS[dataset]

        expected_channels = (
            8 if dataset == "set1" else 4
        )

        timestamp = self.parse_timestamp(file_path)

        data = self.read_recording(
            file_path,
            expected_channels
        )

        predictions = []

        for bearing_id, sensors in channel_map.items():

            for sensor_id, channel_index in sensors.items():

                signal = data.iloc[:, channel_index].to_numpy(
                    dtype=np.float64
                )

                features = extract_sensor_features(signal)

                # Preserve the exact five-feature order.
                model_input = {
                    "dataset": dataset,
                    "sensor_id": sensor_id,
                    **{
                        name: float(features[name])
                        for name in FEATURE_NAMES
                    }
                }

                result = self.inference_service.predict_one(
                    model_input
                )

                # Support the inference service's anomaly key.
                anomaly_flag = result.get(
                    "anomaly",
                    result.get("is_anomaly")
                )

                if anomaly_flag is None:
                    raise ValueError(
                        "Inference result has no anomaly flag."
                    )

                predictions.append({
                    "timestamp": timestamp,
                    "bearing_id": bearing_id,
                    "sensor_id": sensor_id,
                    "anomaly_score": float(
                        result["anomaly_score"]
                    ),
                    "is_anomaly": bool(anomaly_flag)
                })

        return predictions

    def process_directory(
        self,
        relative_directory: str,
        dataset: str,
        max_recordings: int = 100
    ):
        """
        Process recordings chronologically from a directory.
        """
        if dataset not in SENSOR_CHANNEL_MAPS:
            raise ValueError(f"Unsupported dataset: {dataset}")

        directory = self.resolve_path(relative_directory)

        if not directory.is_dir():
            raise ValueError("The supplied path must be a directory.")

        files = [
            path for path in directory.iterdir()
            if path.is_file()
        ]

        timestamped_files = []

        for path in files:
            try:
                timestamp = self.parse_timestamp(path)
                timestamped_files.append((timestamp, path))
            except ValueError:
                continue

        timestamped_files.sort(key=lambda item: item[0])

        selected_files = timestamped_files[:max_recordings]

        if not selected_files:
            raise ValueError("No valid NASA IMS recordings found.")

        all_predictions = []

        for _, file_path in selected_files:
            predictions = self.process_recording(
                file_path,
                dataset
            )
            all_predictions.extend(predictions)

        return pd.DataFrame(all_predictions)
