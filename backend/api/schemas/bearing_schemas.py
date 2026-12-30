from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict


class SensorPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    sensor_id: str = Field(..., min_length=1)
    bearing_id: str = Field(..., min_length=1)
    anomaly_score: float
    is_anomaly: bool


class BearingAssessmentRequest(BaseModel):
    predictions: list[SensorPrediction] = Field(..., min_length=1)