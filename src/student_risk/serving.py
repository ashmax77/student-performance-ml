"""Load the champion sklearn pipeline for HTTP serving."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .data import LEAKAGE_COLUMNS, PROJECT_ROOT
from .explain import DEFAULT_LOCAL_TOP_N, build_tree_explainer, explain_local_shap
from .features import FEATURE_SET_VERSION, prepare_feature_matrix
from .tracking import (
    DEFAULT_MODEL_ALIAS,
    DEFAULT_REGISTERED_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    configure_tracking,
)

DEFAULT_PREDICT_THRESHOLD = 0.5
REQUIRES_HUMAN_REVIEW = True
PREDICTION_LIMITATIONS = (
    "Decision-support estimate trained on 395 UCI Mathematics students without "
    "period grades (G1/G2/G3); small-sample accuracy and subgroup rates vary "
    "and must not drive automated student decisions."
)

DEFAULT_JOBLIB_PATH = PROJECT_ROOT / "models" / "student_risk_pipeline.joblib"
DEFAULT_MODEL_URI = f"models:/{DEFAULT_REGISTERED_MODEL_NAME}@{DEFAULT_MODEL_ALIAS}"
DEFAULT_CHAMPION_CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "best_params_random_forest_grid.yaml"
)


@dataclass(frozen=True)
class LoadedModel:
    """Serving-time model handle with provenance for health/meta responses."""

    pipeline: Any
    source: str
    model_uri: str
    registered_model_name: str | None = None
    alias: str | None = None
    version: str | None = None
    # Threshold used when a request does not set one, and where it came from.
    default_threshold: float = DEFAULT_PREDICT_THRESHOLD
    threshold_source: str = "fallback_default"
    # SHA-256 of the joblib file and whether it matched a trusted hash (None for MLflow loads).
    artifact_sha256: str | None = None
    artifact_verified: bool = False
    shap_explainer: Any | None = None

    @property
    def resolved_model_version(self) -> str:
        """Non-empty version label for prediction responses (MLflow version or local joblib)."""
        if self.version:
            return f"{self.source}:v{self.version}"
        return f"{self.source}:local"


def _load_from_mlflow(
    model_uri: str,
    *,
    tracking_uri: str | Path | None = None,
) -> LoadedModel:
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    configure_tracking(tracking_uri)
    pipeline = mlflow.sklearn.load_model(model_uri)

    registered_name: str | None = None
    alias: str | None = None
    version: str | None = None
    if model_uri.startswith("models:/") and "@" in model_uri:
        # models:/name@alias
        body = model_uri.removeprefix("models:/")
        registered_name, alias = body.split("@", 1)
        try:
            client = MlflowClient()
            mv = client.get_model_version_by_alias(registered_name, alias)
            version = str(mv.version)
        except Exception:
            version = None

    return LoadedModel(
        pipeline=pipeline,
        source="mlflow",
        model_uri=model_uri,
        registered_model_name=registered_name,
        alias=alias,
        version=version,
    )


def _load_from_joblib(path: Path) -> LoadedModel:
    import joblib

    from .governance import verify_artifact

    if not path.exists():
        raise FileNotFoundError(f"Joblib model not found: {path}")
    # Hash first: unpickling a tampered file can run arbitrary code.
    integrity = verify_artifact(path)
    pipeline = joblib.load(path)
    return LoadedModel(
        pipeline=pipeline,
        source="joblib",
        model_uri=str(path.resolve()),
        registered_model_name=None,
        alias=None,
        version=None,
        artifact_sha256=integrity.sha256,
        artifact_verified=integrity.verified,
    )


def load_configured_threshold(
    config_path: Path | str | None = None,
) -> tuple[float, str]:
    """
    Read the champion's saved operating threshold from its config file.

    Returns ``(threshold, source)``. If the file has no threshold, falls back to
    0.5 and says so in ``source`` so the health endpoint shows it.
    """
    from .tuning import load_operating_threshold

    path = Path(config_path) if config_path is not None else DEFAULT_CHAMPION_CONFIG_PATH
    try:
        value = load_operating_threshold(path)
    except FileNotFoundError:
        value = None
    if value is None:
        return DEFAULT_PREDICT_THRESHOLD, "fallback_default"
    return value, f"config:{path.name}"


def load_champion_model(
    *,
    model_uri: str | None = None,
    joblib_path: Path | str | None = None,
    tracking_uri: str | Path | None = None,
    prefer_mlflow: bool = True,
    config_path: Path | str | None = None,
) -> LoadedModel:
    """Load the champion pipeline and attach its saved operating threshold."""
    loaded = _load_champion_pipeline(
        model_uri=model_uri,
        joblib_path=joblib_path,
        tracking_uri=tracking_uri,
        prefer_mlflow=prefer_mlflow,
    )
    threshold, source = load_configured_threshold(config_path)
    explainer = build_tree_explainer(loaded.pipeline)
    return replace(
        loaded,
        default_threshold=threshold,
        threshold_source=source,
        shap_explainer=explainer,
    )


def _load_champion_pipeline(
    *,
    model_uri: str | None = None,
    joblib_path: Path | str | None = None,
    tracking_uri: str | Path | None = None,
    prefer_mlflow: bool = True,
) -> LoadedModel:
    """
    Load the serving pipeline from MLflow Model Registry, falling back to joblib.

    Default URI is ``models:/student_risk_model@champion``. If MLflow load fails
    (no registry / no tracking store), load ``models/student_risk_pipeline.joblib``.
    """
    uri = model_uri or DEFAULT_MODEL_URI
    path = Path(joblib_path) if joblib_path is not None else DEFAULT_JOBLIB_PATH
    errors: list[str] = []

    if prefer_mlflow:
        try:
            return _load_from_mlflow(uri, tracking_uri=tracking_uri or DEFAULT_TRACKING_URI)
        except Exception as exc:  # noqa: BLE001 — intentional fallback to joblib
            errors.append(f"mlflow({uri}): {exc}")

    try:
        return _load_from_joblib(path)
    except Exception as exc:
        errors.append(f"joblib({path}): {exc}")
        raise RuntimeError(
            "Failed to load champion model from MLflow and joblib fallback. "
            + " | ".join(errors)
        ) from exc


def build_feature_frame(features: Mapping[str, Any]) -> pd.DataFrame:
    """Build a one-row v1 feature matrix; reject grade leakage columns."""
    leaked = [c for c in LEAKAGE_COLUMNS if c in features]
    if leaked:
        raise ValueError(f"Leakage columns are not allowed: {leaked}")
    try:
        frame = pd.DataFrame([dict(features)])
        return prepare_feature_matrix(frame, version=FEATURE_SET_VERSION)
    except (KeyError, ValueError, TypeError):
        raise
    except Exception as exc:  # noqa: BLE001 — normalize odd prep failures for API 400s
        raise ValueError(f"Invalid feature payload: {exc}") from exc


def predict_at_risk(
    pipeline: Any,
    features: Mapping[str, Any],
    *,
    threshold: float = DEFAULT_PREDICT_THRESHOLD,
    model_version: str = "local",
    top_n_contributions: int = DEFAULT_LOCAL_TOP_N,
    explainer: Any | None = None,
) -> dict[str, Any]:
    """
    Score one student and apply a decision threshold to P(at_risk=1).

    Returns class, probability, threshold, model_version, human-review flag,
    limitations text, and top signed local SHAP contributions. Input/feature
    failures raise ``ValueError`` / ``TypeError`` / ``KeyError`` so HTTP handlers
    can map them to 400 instead of an unhandled 500.
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    matrix = build_feature_frame(features)
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("Loaded pipeline does not support predict_proba")
    try:
        proba = pipeline.predict_proba(matrix)
        probability = float(proba[0, 1])
    except (KeyError, ValueError, TypeError, AttributeError, IndexError):
        raise
    except Exception as exc:  # noqa: BLE001 — treat unusable request/model I/O as client-facing
        raise ValueError(f"Unable to score feature payload: {exc}") from exc
    predicted_class = int(probability >= float(threshold))
    try:
        contributions = explain_local_shap(
            pipeline,
            matrix,
            top_n=top_n_contributions,
            explainer=explainer,
        )
    except Exception:  # noqa: BLE001 — never fail scoring if local SHAP is unavailable
        contributions = []
    return {
        "at_risk": bool(predicted_class),
        "predicted_class": predicted_class,
        "probability": probability,
        "threshold": float(threshold),
        "feature_set_version": FEATURE_SET_VERSION,
        "model_version": model_version,
        "requires_human_review": REQUIRES_HUMAN_REVIEW,
        "limitations": PREDICTION_LIMITATIONS,
        "top_contributions": contributions,
    }
