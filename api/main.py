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

from api.schemas import PredictResponse, StudentFeatureRequest  # noqa: E402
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
    yield
    app.state.model = None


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


@app.post("/predict", response_model=PredictResponse)
def predict(request: StudentFeatureRequest) -> PredictResponse:
    """Return at-risk class + probability for one student (v1 features, no grades)."""
    loaded = get_loaded_model()
    threshold = (
        DEFAULT_PREDICT_THRESHOLD if request.threshold is None else float(request.threshold)
    )
    try:
        result = predict_at_risk(
            loaded.pipeline,
            request.feature_dict(),
            threshold=threshold,
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PredictResponse(**result)
