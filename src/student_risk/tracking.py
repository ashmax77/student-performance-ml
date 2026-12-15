"""Official MLflow helpers for final-holdout experiment tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .data import PROJECT_ROOT
from .evaluate import (
    DEFAULT_BEST_PARAMS_PATH,
    PHASE0_RF_F1_AT_RISK,
    evaluate_tuned_holdout,
)
from .split import RANDOM_STATE, TrainTestSplit

DEFAULT_EXPERIMENT_NAME = "student_risk_final_holdout"
DEFAULT_REGISTERED_MODEL_NAME = "student_risk_model"
DEFAULT_MODEL_ALIAS = "champion"
DEFAULT_TRACKING_URI = (PROJECT_ROOT / "mlruns").resolve().as_uri()


def configure_tracking(
    tracking_uri: str | Path | None = None,
    *,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> str:
    """Point MLflow at a tracking URI (default: local ``mlruns/``) and set experiment."""
    import mlflow

    uri = (
        Path(tracking_uri).resolve().as_uri()
        if isinstance(tracking_uri, Path)
        else (tracking_uri or DEFAULT_TRACKING_URI)
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return uri


def _flatten_best_params(best_params: dict[str, Any]) -> dict[str, str]:
    """MLflow params must be strings; keep classifier__ keys readable."""
    flat: dict[str, str] = {}
    for key, value in best_params.items():
        flat[str(key)] = "None" if value is None else str(value)
    return flat


def log_final_holdout_run(
    model_name: str,
    best_params: dict[str, Any],
    metrics_row: dict[str, Any],
    *,
    tuner: str = "",
    threshold: float = 0.5,
    tuning_scoring: str = "",
    tuning_best_score: float | None = None,
    run_name: str | None = None,
    tracking_uri: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    extra_tags: dict[str, str] | None = None,
) -> str:
    """
    Start an MLflow run and log final-holdout params, metrics, and tags.

    Returns the run_id. Does not log artifacts or register models (later helpers).
    """
    import mlflow

    configure_tracking(tracking_uri, experiment_name=experiment_name)
    name = run_name or f"{model_name}_{tuner or 'untuned'}_t{threshold:.2f}"

    params = {
        "model_name": model_name,
        "tuner": tuner,
        "threshold": threshold,
        "tuning_scoring": tuning_scoring,
        "phase0_rf_f1": PHASE0_RF_F1_AT_RISK,
        **_flatten_best_params(best_params),
    }
    if tuning_best_score is not None:
        params["tuning_best_score"] = tuning_best_score

    metric_keys = (
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "phase0_rf_f1",
        "f1_minus_phase0",
    )
    metrics = {
        key: float(metrics_row[key])
        for key in metric_keys
        if key in metrics_row and metrics_row[key] == metrics_row[key]
    }

    tags = {
        "model": model_name,
        "tuner": tuner or "none",
        "threshold": f"{threshold:.4f}",
        "beats_phase0_f1": str(bool(metrics_row.get("beats_phase0_f1", False))).lower(),
        "phase": "final_holdout",
    }
    if extra_tags:
        tags.update({str(k): str(v) for k, v in extra_tags.items()})

    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        return run.info.run_id


def run_and_log_final_holdout_from_yaml(
    config_path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    threshold: float = 0.5,
    tracking_uri: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    run_name: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Load YAML best params, evaluate outer holdout, and log an MLflow tracking run.

    Returns ``(run_id, metrics_dict)``.
    """
    from .tuning import load_tune_result

    path = Path(config_path) if config_path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(path)
    model_name = str(payload["model_name"])
    best_params = dict(payload["best_params"])
    tuner = str(payload.get("tuner", ""))

    results = evaluate_tuned_holdout(
        model_name,
        best_params,
        split,
        random_state=random_state,
        tuner=tuner,
        tuning_score=(
            float(payload["best_score"]) if "best_score" in payload else None
        ),
        tuning_scoring=str(payload.get("scoring", "")),
    )
    row = results.iloc[0].to_dict()

    run_id = log_final_holdout_run(
        model_name,
        best_params,
        row,
        tuner=tuner,
        threshold=threshold,
        tuning_scoring=str(payload.get("scoring", "")),
        tuning_best_score=(
            float(payload["best_score"]) if "best_score" in payload else None
        ),
        run_name=run_name,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        extra_tags={"config_path": str(path)},
    )
    return run_id, row
