"""Request/response schemas for the student risk API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from student_risk.data import LEAKAGE_COLUMNS
from student_risk.features import BASE_FEATURE_NAMES, FEATURE_SET_VERSION

# Allowed answers for each text field. These must match the values in the
# training data; tests/test_api.py checks that they do.
SchoolCode = Literal["GP", "MS"]
SexCode = Literal["F", "M"]
AddressCode = Literal["U", "R"]
FamilySizeCode = Literal["LE3", "GT3"]
ParentStatusCode = Literal["T", "A"]
JobCode = Literal["teacher", "health", "services", "at_home", "other"]
ReasonCode = Literal["home", "reputation", "course", "other"]
GuardianCode = Literal["mother", "father", "other"]
YesNo = Literal["yes", "no"]


class StudentFeatureRequest(BaseModel):
    """
    Base student attributes available at prediction time (feature set v1 inputs).

    Engineered columns are computed server-side. Grade columns G1/G2/G3 are rejected.
    Text fields only accept the exact answers the model was trained on.
    """

    model_config = ConfigDict(extra="forbid")

    school: SchoolCode
    sex: SexCode
    age: int = Field(..., ge=15, le=22)
    address: AddressCode
    famsize: FamilySizeCode
    Pstatus: ParentStatusCode
    Medu: int = Field(..., ge=0, le=4)
    Fedu: int = Field(..., ge=0, le=4)
    Mjob: JobCode
    Fjob: JobCode
    reason: ReasonCode
    guardian: GuardianCode
    traveltime: int = Field(..., ge=1, le=4)
    studytime: int = Field(..., ge=1, le=4)
    failures: int = Field(..., ge=0, le=4)
    schoolsup: YesNo
    famsup: YesNo
    paid: YesNo
    activities: YesNo
    nursery: YesNo
    higher: YesNo
    internet: YesNo
    romantic: YesNo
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
        description=(
            "Optional decision threshold. If omitted, the champion's saved "
            "operating threshold is used."
        ),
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


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictResponse(BaseModel):
    at_risk: bool
    predicted_class: int
    probability: float
    threshold: float
    feature_set_version: str = FEATURE_SET_VERSION
    model_version: str
    requires_human_review: bool
    limitations: str
    top_contributions: list[FeatureContribution] = Field(default_factory=list)
    # Drift check against training statistics; advisory only.
    drift_checked: bool = False
    drift_flag: bool = False
    drift_features: list[str] = Field(default_factory=list)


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
    threshold_source: str | None = None
    artifact_sha256: str | None = None
    artifact_verified: bool = False
    drift_reference_loaded: bool = False
