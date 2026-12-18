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
DEFAULT_MLRUNS_DIR = PROJECT_ROOT / "mlruns"
DEFAULT_TRACKING_URI = DEFAULT_MLRUNS_DIR.resolve().as_uri()
DEFAULT_MODEL_ARTIFACT_PATH = "model"


def normalize_tracking_uri(tracking_uri: str | Path | None = None) -> str:
    """
    Resolve a tracking URI for local file-store or remote backends.

    Bare filesystem paths (common on Windows CLI) become ``file:///...`` URIs
    so MLflow does not treat the drive letter as a scheme.
    """
    if tracking_uri is None:
        return DEFAULT_TRACKING_URI
    if isinstance(tracking_uri, Path):
        return tracking_uri.expanduser().resolve().as_uri()
    raw = str(tracking_uri).strip()
    if not raw:
        return DEFAULT_TRACKING_URI
    lowered = raw.lower()
    if "://" in raw or lowered.startswith("file:"):
        return raw
    return Path(raw).expanduser().resolve().as_uri()


def ensure_local_mlruns(path: Path | None = None) -> Path:
    """Create the local ``mlruns/`` directory used as the default file store."""
    target = Path(path) if path is not None else DEFAULT_MLRUNS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def configure_tracking(
    tracking_uri: str | Path | None = None,
    *,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> str:
    """Point MLflow at a tracking URI (default: local ``mlruns/``) and set experiment."""
    import mlflow

    if tracking_uri is None:
        ensure_local_mlruns()
    elif isinstance(tracking_uri, Path):
        ensure_local_mlruns(tracking_uri)
    elif isinstance(tracking_uri, str):
        raw = tracking_uri.strip()
        if raw and "://" not in raw and not raw.lower().startswith("file:"):
            ensure_local_mlruns(Path(raw))

    uri = normalize_tracking_uri(tracking_uri)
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
    provenance: dict[str, str] | None = None,
) -> str:
    """
    Start an MLflow run and log final-holdout params, metrics, and tags.

    ``provenance`` (dataset SHA-256, git commit, split-index hash) is logged as
    params, which MLflow will not let anyone overwrite later, plus a ``git_dirty`` tag.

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
    provenance = dict(provenance or {})
    git_dirty = provenance.pop("git_dirty", None)
    params.update(provenance)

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
    if git_dirty is not None:
        tags["git_dirty"] = str(git_dirty)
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
    from .governance import collect_provenance
    from .models import load_split_for_training
    from .tuning import load_tune_result

    path = Path(config_path) if config_path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(path)
    model_name = str(payload["model_name"])
    best_params = dict(payload["best_params"])
    tuner = str(payload.get("tuner", ""))

    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)
    provenance = collect_provenance(split)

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
        provenance=provenance,
    )
    return run_id, row


def _existing_paths(paths: list[Path | str | None]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        if raw is None:
            continue
        path = Path(raw)
        if path.exists() and path.is_file():
            found.append(path)
    return found


def default_report_artifact_paths(
    model_name: str,
    tuner: str,
    *,
    project_root: Path | None = None,
) -> list[Path]:
    """Key report CSVs/figures to attach when present on disk."""
    root = project_root or PROJECT_ROOT
    label = f"{model_name}_{tuner}" if tuner else model_name
    candidates = [
        root / "configs" / f"best_params_{label}.yaml",
        root / "configs" / "drift_reference.json",
        root / "reports" / "final_holdout_metrics.csv",
        root / "reports" / "threshold_selected.csv",
        root / "reports" / f"shap_importance_{label}.csv",
        root / "reports" / f"permutation_importance_{label}.csv",
        root / "reports" / "figures" / f"confusion_matrix_{label}.png",
        root / "reports" / "figures" / f"learning_curve_{label}.png",
        root / "reports" / "figures" / f"threshold_fp_tradeoff_{label}.png",
        root / "reports" / "figures" / f"shap_importance_{label}.png",
        root / "reports" / "figures" / f"permutation_importance_{label}.png",
    ]
    return _existing_paths(candidates)


def log_run_artifacts(
    run_id: str,
    *,
    pipeline: Any | None = None,
    config_path: Path | str | None = None,
    artifact_paths: list[Path | str] | None = None,
    model_artifact_path: str = "model",
    tracking_uri: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> dict[str, str]:
    """
    Attach artifacts to an existing MLflow run.

    Logs optional sklearn pipeline (MLflow model dir), best-params YAML, and
    any report files under ``artifact_paths``.
    """
    import mlflow
    import mlflow.sklearn

    configure_tracking(tracking_uri, experiment_name=experiment_name)
    logged: dict[str, str] = {}

    with mlflow.start_run(run_id=run_id):
        if config_path is not None:
            cfg = Path(config_path)
            if cfg.exists():
                mlflow.log_artifact(str(cfg), artifact_path="config")
                logged["config"] = str(cfg)

        for path in _existing_paths(list(artifact_paths or [])):
            subdir = "figures" if path.suffix.lower() == ".png" else "reports"
            if path.parent.name == "configs" or path.suffix.lower() in {".yaml", ".yml"}:
                subdir = "config"
            mlflow.log_artifact(str(path), artifact_path=subdir)
            logged[path.name] = str(path)

        if pipeline is not None:
            mlflow.sklearn.log_model(pipeline, artifact_path=model_artifact_path)
            logged["model"] = model_artifact_path

    return logged


def log_artifacts_for_final_holdout(
    run_id: str,
    model_name: str,
    best_params: dict[str, Any],
    *,
    tuner: str = "",
    config_path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    random_state: int = RANDOM_STATE,
    tracking_uri: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    include_pipeline: bool = True,
) -> dict[str, str]:
    """Fit the tuned pipeline (optional) and log model + key report artifacts."""
    from .evaluate import fit_tuned_advanced_pipeline

    pipeline = None
    if include_pipeline:
        pipeline = fit_tuned_advanced_pipeline(
            model_name,
            best_params,
            split,
            random_state=random_state,
        )

    cfg = Path(config_path) if config_path is not None else DEFAULT_BEST_PARAMS_PATH
    artifacts = default_report_artifact_paths(model_name, tuner)
    return log_run_artifacts(
        run_id,
        pipeline=pipeline,
        config_path=cfg,
        artifact_paths=artifacts,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )


def register_logged_model(
    run_id: str,
    *,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
    model_artifact_path: str = DEFAULT_MODEL_ARTIFACT_PATH,
    alias: str = DEFAULT_MODEL_ALIAS,
    tracking_uri: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> dict[str, str]:
    """
    Register the sklearn model logged under ``runs:/<run_id>/<artifact>``.

    Sets a registry alias (default ``champion``) for later serving load via
    ``models:/student_risk_model@champion``.
    """
    import mlflow
    from mlflow import MlflowClient

    configure_tracking(tracking_uri, experiment_name=experiment_name)
    model_uri = f"runs:/{run_id}/{model_artifact_path}"
    result = mlflow.register_model(model_uri, registered_model_name)
    version = str(result.version)

    client = MlflowClient()
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=alias,
        version=version,
    )
    return {
        "name": registered_model_name,
        "version": version,
        "alias": alias,
        "model_uri": f"models:/{registered_model_name}@{alias}",
        "source_run_id": run_id,
    }


def train_log_and_register_from_yaml(
    config_path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    threshold: float = 0.5,
    tracking_uri: str | Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME,
    alias: str = DEFAULT_MODEL_ALIAS,
    register: bool = True,
    run_name: str | None = None,
) -> dict[str, Any]:
    """
    End-to-end: evaluate holdout → MLflow run → artifacts → optional registry.

    Returns a dict with run_id, metrics, logged artifacts, and registry info.
    """
    from .tuning import load_tune_result

    path = Path(config_path) if config_path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(path)
    model_name = str(payload["model_name"])
    best_params = dict(payload["best_params"])
    tuner = str(payload.get("tuner", ""))

    run_id, metrics = run_and_log_final_holdout_from_yaml(
        path,
        split,
        random_state=random_state,
        threshold=threshold,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        run_name=run_name,
    )
    artifacts = log_artifacts_for_final_holdout(
        run_id,
        model_name,
        best_params,
        tuner=tuner,
        config_path=path,
        split=split,
        random_state=random_state,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )
    registry: dict[str, str] | None = None
    if register:
        registry = register_logged_model(
            run_id,
            registered_model_name=registered_model_name,
            alias=alias,
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
        )
    return {
        "run_id": run_id,
        "metrics": metrics,
        "artifacts": artifacts,
        "registry": registry,
        "tracking_uri": configure_tracking(
            tracking_uri, experiment_name=experiment_name
        ),
        "model_name": model_name,
        "tuner": tuner,
    }
