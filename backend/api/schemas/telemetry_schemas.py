
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class TelemetryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: Literal["set1", "set2", "set3"]

    directory: str = Field(
        ...,
        min_length=1,
        description="Project-relative path to the NASA IMS recording directory"
    )

    max_recordings: int = Field(
        default=100,
        ge=1,
        le=5000
    )
