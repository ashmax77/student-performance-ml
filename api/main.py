"""FastAPI application: load champion model at startup for serving."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from api.schemas import HealthResponse, PredictResponse, StudentFeatureRequest  # noqa: E402
from student_risk.drift import (  # noqa: E402
    DEFAULT_DRIFT_REFERENCE_PATH,
    check_row_drift,
    load_reference as load_drift_reference,
)
from student_risk.features import FEATURE_SET_VERSION  # noqa: E402
from student_risk.serving import (  # noqa: E402
    DEFAULT_JOBLIB_PATH,
    DEFAULT_MODEL_URI,
    DEFAULT_PREDICT_THRESHOLD,
    LoadedModel,
    load_champion_model,
    predict_at_risk,
)
from student_risk.tracking import DEFAULT_TRACKING_URI  # noqa: E402


def _env_path(name: str, default: Path | str | None) -> Path | None:
    raw = os.environ.get(name)
    if raw:
        return Path(raw)
    return Path(default) if default is not None else None


def load_model_from_env() -> LoadedModel:
    """Resolve model source from env vars (tests can override paths)."""
    return load_champion_model(
        model_uri=os.environ.get("STUDENT_RISK_MODEL_URI", DEFAULT_MODEL_URI),
        joblib_path=_env_path("STUDENT_RISK_JOBLIB_PATH", DEFAULT_JOBLIB_PATH),
        tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", str(DEFAULT_TRACKING_URI)),
        prefer_mlflow=os.environ.get("STUDENT_RISK_PREFER_MLFLOW", "1") not in {
            "0",
            "false",
            "False",
        },
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model_from_env()
    # Missing/unreadable reference only turns the drift check off; it never blocks serving.
    app.state.drift_reference = load_drift_reference(
        _env_path("STUDENT_RISK_DRIFT_REFERENCE", DEFAULT_DRIFT_REFERENCE_PATH)
    )
    yield
    app.state.model = None
    app.state.drift_reference = None


app = FastAPI(
    title="Student Risk Inference API",
    description=(
        "Serves the Phase 6 champion pipeline "
        "(MLflow ``student_risk_model@champion`` or joblib fallback)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def get_loaded_model() -> LoadedModel:
    model = getattr(app.state, "model", None)
    if model is None:
        raise RuntimeError("Model is not loaded. Is the application lifespan running?")
    return model


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness plus loaded model provenance (source, URI, registry alias/version)."""
    model = getattr(app.state, "model", None)
    if model is None:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            feature_set_version=FEATURE_SET_VERSION,
            default_threshold=DEFAULT_PREDICT_THRESHOLD,
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_source=model.source,
        model_uri=model.model_uri,
        registered_model=model.registered_model_name,
        alias=model.alias,
        version=model.version,
        feature_set_version=FEATURE_SET_VERSION,
        default_threshold=model.default_threshold,
        threshold_source=model.threshold_source,
        artifact_sha256=model.artifact_sha256,
        artifact_verified=model.artifact_verified,
        drift_reference_loaded=getattr(app.state, "drift_reference", None) is not None,
    )


@app.get("/meta", response_model=HealthResponse)
def meta() -> HealthResponse:
    """Alias of ``/health`` for clients that expect a dedicated meta route."""
    return health()


@app.post("/predict", response_model=PredictResponse)
def predict(request: StudentFeatureRequest) -> PredictResponse:
    """Return at-risk class + probability for one student (v1 features, no grades)."""
    loaded = get_loaded_model()
    # A threshold in the request wins; otherwise use the champion's saved threshold.
    threshold = (
        loaded.default_threshold if request.threshold is None else float(request.threshold)
    )
    try:
        result = predict_at_risk(
            loaded.pipeline,
            request.feature_dict(),
            threshold=threshold,
            model_version=loaded.resolved_model_version,
            explainer=loaded.shap_explainer,
        )
    except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
        # Feature prep / scoring input failures → 400 (serving helpers also
        # normalize rarer exceptions into ValueError for this path).
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result.update(_drift_fields(request.feature_dict()))
    return PredictResponse(**result)


def _drift_fields(features: dict) -> dict:
    """Drift check for one request; any failure leaves the check off, never the prediction."""
    reference = getattr(app.state, "drift_reference", None)
    if reference is None:
        return {"drift_checked": False, "drift_flag": False, "drift_features": []}
    try:
        report = check_row_drift(features, reference)
    except Exception:  # noqa: BLE001 - advisory check must not break /predict
        return {"drift_checked": False, "drift_flag": False, "drift_features": []}
    return {
        "drift_checked": True,
        "drift_flag": report["drift_flag"],
        "drift_features": report["features"],
    }
