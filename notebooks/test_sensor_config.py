
from backend.digital_twin.sensor_config import (
    SensorConfig,
    BearingSensorConfig
)


# One-sensor configuration
bearing_1 = BearingSensorConfig(
    bearing_id="B1",
    sensors=[
        SensorConfig(
            sensor_id="B1_S1",
            position="Horizontal",
            axis="X",
            sampling_rate_hz=20000
        )
    ]
)


# Two-sensor configuration
bearing_2 = BearingSensorConfig(
    bearing_id="B2",
    sensors=[
        SensorConfig(
            sensor_id="B2_S1",
            position="Horizontal",
            axis="X",
            sampling_rate_hz=20000
        ),
        SensorConfig(
            sensor_id="B2_S2",
            position="Vertical",
            axis="Y",
            sampling_rate_hz=20000
        )
    ]
)


# Three-sensor configuration
bearing_3 = BearingSensorConfig(
    bearing_id="B3",
    sensors=[
        SensorConfig(
            sensor_id="B3_S1",
            position="Horizontal",
            axis="X",
            sampling_rate_hz=20000
        ),
        SensorConfig(
            sensor_id="B3_S2",
            position="Vertical",
            axis="Y",
            sampling_rate_hz=20000
        ),
        SensorConfig(
            sensor_id="B3_S3",
            position="Axial",
            axis="Z",
            sampling_rate_hz=20000
        )
    ]
)


for bearing in [bearing_1, bearing_2, bearing_3]:
    print(bearing.summary())
    print("-" * 50)


print("All sensor configuration tests passed!")
