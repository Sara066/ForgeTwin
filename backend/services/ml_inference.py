
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "peak_to_peak",
]


class MLInferenceService:
    """
    Runs the existing pooled Isolation Forest model.

    Raw features are normalised using the stored, dataset-specific
    and sensor-specific baseline calibration.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
    ):
        project_root = Path(__file__).resolve().parents[2]

        self.model_path = Path(
            model_path
            or project_root
            / "ml/saved_models/final_calibrated/pooled_isolation_forest.joblib"
        )

        self.calibration_path = Path(
            calibration_path
            or project_root
            / "data/processed/ml_sensor_agnostic/final_calibrated_pipeline/normalisation_calibration.csv"
        )

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Isolation Forest model not found: {self.model_path}"
            )

        if not self.calibration_path.exists():
            raise FileNotFoundError(
                f"Calibration file not found: {self.calibration_path}"
            )

        self.model = joblib.load(self.model_path)
        self.calibration = pd.read_csv(self.calibration_path)

        self._validate_model()
        self._prepare_calibration()

    def _validate_model(self) -> None:
        model_features = list(
            getattr(self.model, "feature_names_in_", [])
        )

        if model_features != FEATURES:
            raise ValueError(
                "Model feature order does not match the expected order. "
                f"Expected: {FEATURES}, found: {model_features}"
            )

        if getattr(self.model, "n_features_in_", None) != len(FEATURES):
            raise ValueError("Unexpected number of model features.")

    def _prepare_calibration(self) -> None:
        required_columns = {
            "dataset",
            "sensor_id",
            "feature",
            "median",
            "final_scale",
        }

        missing = required_columns - set(self.calibration.columns)

        if missing:
            raise ValueError(
                f"Calibration file is missing columns: {sorted(missing)}"
            )

        self.calibration["median"] = pd.to_numeric(
            self.calibration["median"], errors="coerce"
        )

        self.calibration["final_scale"] = pd.to_numeric(
            self.calibration["final_scale"], errors="coerce"
        )

        if self.calibration.duplicated(
            ["dataset", "sensor_id", "feature"]
        ).any():
            raise ValueError("Duplicate calibration entries found.")

        if (
            not np.isfinite(self.calibration["median"]).all()
            or not np.isfinite(self.calibration["final_scale"]).all()
            or (self.calibration["final_scale"] <= 0).any()
        ):
            raise ValueError("Invalid values in calibration file.")

        self.calibration_lookup = {}

        for (dataset, sensor_id), group in self.calibration.groupby(
            ["dataset", "sensor_id"]
        ):
            values = group.set_index("feature")

            if set(values.index) != set(FEATURES):
                raise ValueError(
                    f"Incomplete calibration for {dataset}/{sensor_id}"
                )

            self.calibration_lookup[(dataset, sensor_id)] = {
                feature: {
                    "median": float(values.loc[feature, "median"]),
                    "scale": float(values.loc[feature, "final_scale"]),
                }
                for feature in FEATURES
            }

    def _normalise(
        self,
        row: pd.Series,
        dataset: str,
        sensor_id: str,
    ) -> dict[str, float]:

        calibration = self.calibration_lookup.get(
            (dataset, sensor_id)
        )

        if calibration is None:
            raise ValueError(
                f"No calibration found for dataset={dataset}, "
                f"sensor_id={sensor_id}"
            )

        normalized = {}

        for feature in FEATURES:
            raw_value = float(row[feature])

            if not np.isfinite(raw_value):
                raise ValueError(
                    f"Invalid value for feature '{feature}'."
                )

            median = calibration[feature]["median"]
            scale = calibration[feature]["scale"]

            normalized[feature] = (raw_value - median) / scale

        return normalized

    def predict_one(self, reading: dict[str, Any]) -> dict[str, Any]:
        """
        Predict the anomaly status of one sensor reading.

        Required fields:
        dataset, sensor_id, rms, std, kurtosis,
        crest_factor, peak_to_peak
        """

        required = {"dataset", "sensor_id", *FEATURES}
        missing = required - set(reading.keys())

        if missing:
            raise ValueError(
                f"Missing input fields: {sorted(missing)}"
            )

        dataset = str(reading["dataset"]).lower()
        sensor_id = str(reading["sensor_id"])

        raw_features = pd.Series({
            feature: reading[feature]
            for feature in FEATURES
        })

        normalized = self._normalise(
            raw_features,
            dataset,
            sensor_id,
        )

        model_input = pd.DataFrame(
            [normalized],
            columns=FEATURES,
        )

        anomaly_score = float(
            -self.model.decision_function(model_input)[0]
        )

        anomaly = bool(
            self.model.predict(model_input)[0] == -1
        )

        result = {
            "dataset": dataset,
            "sensor_id": sensor_id,
            "anomaly_score": anomaly_score,
            "anomaly": anomaly,
            "normalized_features": normalized,
        }

        if "timestamp" in reading:
            result["timestamp"] = reading["timestamp"]

        return result

    def predict_batch(self, readings: pd.DataFrame) -> pd.DataFrame:
        """
        Predict multiple readings.

        Each row must contain dataset, sensor_id and all five
        raw feature values.
        """

        required = {"dataset", "sensor_id", *FEATURES}
        missing = required - set(readings.columns)

        if missing:
            raise ValueError(
                f"Missing input columns: {sorted(missing)}"
            )

        results = []

        for _, row in readings.iterrows():
            results.append(self.predict_one(row.to_dict()))

        return pd.DataFrame(results)
