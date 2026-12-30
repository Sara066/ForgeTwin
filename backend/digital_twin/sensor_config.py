
from dataclasses import dataclass, field
from typing import List, Optional


# Initial implementation supports 1–3 sensors per bearing.
MIN_SENSORS = 1
MAX_SENSORS = 3


@dataclass
class SensorConfig:
    """
    Configuration for an individual vibration sensor.
    """

    sensor_id: str
    position: str
    sampling_rate_hz: float
    unit: str = "g"
    axis: Optional[str] = None
    sensor_type: str = "accelerometer"
    enabled: bool = True

    def __post_init__(self):
        if not self.sensor_id.strip():
            raise ValueError("Sensor ID cannot be empty.")

        if not self.position.strip():
            raise ValueError("Sensor position cannot be empty.")

        if self.sampling_rate_hz <= 0:
            raise ValueError("Sampling rate must be positive.")

        if self.sensor_type.lower() != "accelerometer":
            raise ValueError(
                "Initial implementation supports "
                "accelerometer sensors only."
            )


@dataclass
class BearingSensorConfig:
    """
    Configuration for all sensors attached to one bearing.
    """

    bearing_id: str
    sensors: List[SensorConfig] = field(default_factory=list)

    def __post_init__(self):
        if not self.bearing_id.strip():
            raise ValueError("Bearing ID cannot be empty.")

        sensor_count = len(self.sensors)

        if not MIN_SENSORS <= sensor_count <= MAX_SENSORS:
            raise ValueError(
                f"{self.bearing_id} must have between "
                f"{MIN_SENSORS} and {MAX_SENSORS} sensors."
            )

        sensor_ids = [sensor.sensor_id for sensor in self.sensors]

        if len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("Sensor IDs must be unique.")

    @property
    def sensor_count(self) -> int:
        return len(self.sensors)

    def get_sensor(self, sensor_id: str) -> SensorConfig:
        for sensor in self.sensors:
            if sensor.sensor_id == sensor_id:
                return sensor

        raise ValueError(
            f"Sensor {sensor_id} not found in {self.bearing_id}."
        )

    def get_active_sensors(self) -> List[SensorConfig]:
        return [
            sensor for sensor in self.sensors
            if sensor.enabled
        ]

    def summary(self) -> dict:
        return {
            "bearing_id": self.bearing_id,
            "sensor_count": self.sensor_count,
            "active_sensor_count": len(self.get_active_sensors()),
            "sensors": [
                {
                    "sensor_id": sensor.sensor_id,
                    "position": sensor.position,
                    "axis": sensor.axis,
                    "sampling_rate_hz": sensor.sampling_rate_hz,
                    "unit": sensor.unit,
                    "sensor_type": sensor.sensor_type,
                    "enabled": sensor.enabled,
                }
                for sensor in self.sensors
            ],
        }
