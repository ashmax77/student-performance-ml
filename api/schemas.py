"""Request/response schemas for the student risk API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from student_risk.data import LEAKAGE_COLUMNS
from student_risk.features import BASE_FEATURE_NAMES, FEATURE_SET_VERSION


class StudentFeatureRequest(BaseModel):
    """
    Base student attributes available at prediction time (feature set v1 inputs).

    Engineered columns are computed server-side. Grade columns G1/G2/G3 are rejected.
    """

    model_config = ConfigDict(extra="forbid")

    school: str
    sex: str
    age: int = Field(..., ge=15, le=22)
    address: str
    famsize: str
    Pstatus: str
    Medu: int = Field(..., ge=0, le=4)
    Fedu: int = Field(..., ge=0, le=4)
    Mjob: str
    Fjob: str
    reason: str
    guardian: str
    traveltime: int = Field(..., ge=1, le=4)
    studytime: int = Field(..., ge=1, le=4)
    failures: int = Field(..., ge=0, le=4)
    schoolsup: str
    famsup: str
    paid: str
    activities: str
    nursery: str
    higher: str
    internet: str
    romantic: str
    famrel: int = Field(..., ge=1, le=5)
    freetime: int = Field(..., ge=1, le=5)
    goout: int = Field(..., ge=1, le=5)
    Dalc: int = Field(..., ge=1, le=5)
    Walc: int = Field(..., ge=1, le=5)
    health: int = Field(..., ge=1, le=5)
    absences: int = Field(..., ge=0, le=93)
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional decision threshold (default 0.5; Phase 5 train-selected was 0.45).",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_leakage_columns(cls, data: object) -> object:
        if isinstance(data, dict):
            leaked = [c for c in LEAKAGE_COLUMNS if c in data]
            if leaked:
                raise ValueError(
                    f"Leakage columns are not allowed in predict requests: {leaked}"
                )
        return data

    def feature_dict(self) -> dict:
        payload = self.model_dump(exclude={"threshold"})
        missing = [name for name in BASE_FEATURE_NAMES if name not in payload]
        if missing:
            raise ValueError(f"Missing base features: {missing}")
        return {name: payload[name] for name in BASE_FEATURE_NAMES}


class PredictResponse(BaseModel):
    at_risk: bool
    predicted_class: int
    probability: float
    threshold: float
    feature_set_version: str = FEATURE_SET_VERSION


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_source: str | None = None
    model_uri: str | None = None
    registered_model: str | None = None
    alias: str | None = None
    version: str | None = None
    feature_set_version: str = FEATURE_SET_VERSION
    default_threshold: float = 0.5
