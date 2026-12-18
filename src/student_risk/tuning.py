from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    HalvingGridSearchCV,
    HalvingRandomSearchCV,
    RandomizedSearchCV,
    cross_val_score,
)

from .data import PROJECT_ROOT
from .evaluate import make_stratified_kfold
from .models import ADVANCED_MODEL_NAMES, build_advanced_pipelines
from .split import RANDOM_STATE

DEFAULT_CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

TunerName = Literal[
    "grid",
    "random",
    "halving_grid",
    "halving_random",
    "bayes",
    "optuna",
]

TUNER_NAMES: tuple[TunerName, ...] = (
    "grid",
    "random",
    "halving_grid",
    "halving_random",
    "bayes",
    "optuna",
)

SCORERS = {
    "pr_auc": make_scorer(average_precision_score, response_method="predict_proba"),
    "f1": make_scorer(f1_score, zero_division=0),
}

@dataclass(frozen=True)
class TuneResult:
    model_name: str
    tuner: str
    best_params: dict[str, Any]
    best_score: float
    scoring: str
    n_candidates: int
    cv_splits: int

PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "random_forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 8],
        "classifier__min_samples_leaf": [1, 2],
    },
    "xgboost": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [3, 5],
        "classifier__learning_rate": [0.05, 0.1],
    },
    "lightgbm": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [3, 5],
        "classifier__learning_rate": [0.05, 0.1],
    },
}

def get_param_grid(model_name: str) -> dict[str, list[Any]]:
    if model_name not in PARAM_GRIDS:
        raise KeyError(
            f"Unknown model '{model_name}'. Expected one of {ADVANCED_MODEL_NAMES}."
        )
    return dict(PARAM_GRIDS[model_name])

def get_bayes_search_spaces(model_name: str) -> dict[str, Any]:
    from skopt.space import Categorical, Integer, Real

    if model_name == "random_forest":
        return {
            "classifier__n_estimators": Integer(100, 200),
            "classifier__max_depth": Categorical([None, 8]),
            "classifier__min_samples_leaf": Integer(1, 2),
        }
    if model_name == "xgboost":
        return {
            "classifier__n_estimators": Integer(100, 200),
            "classifier__max_depth": Integer(3, 5),
            "classifier__learning_rate": Real(0.05, 0.1, prior="log-uniform"),
        }
    if model_name == "lightgbm":
        return {
            "classifier__n_estimators": Integer(100, 200),
            "classifier__max_depth": Integer(3, 5),
            "classifier__learning_rate": Real(0.05, 0.1, prior="log-uniform"),
        }
    raise KeyError(
        f"Unknown model '{model_name}'. Expected one of {ADVANCED_MODEL_NAMES}."
    )

def _resolve_scorer(scoring: str):
    if scoring not in SCORERS:
        raise KeyError(f"Unsupported scoring '{scoring}'. Use one of {tuple(SCORERS)}.")
    return SCORERS[scoring]


_SKOPT_GP_PATCHED = False


def _ensure_skopt_gp_accepts_modern_sklearn() -> None:
    """
    Older scikit-optimize builds pass ``n_jobs`` into GaussianProcessRegressor.

    Modern scikit-learn / skopt GPRs reject that kwarg. Patch ``cook_estimator``
    once so BayesSearchCV keeps working across CI/runtime versions.
    """
    global _SKOPT_GP_PATCHED
    if _SKOPT_GP_PATCHED:
        return

    import skopt.optimizer.optimizer as skopt_optimizer
    import skopt.utils as skopt_utils

    # Optimizer does ``from skopt.utils import cook_estimator``, so patching
    # utils alone leaves the bound name in optimizer.py unchanged.
    original = skopt_utils.cook_estimator

    def cook_estimator(base_estimator, space=None, **kwargs):
        filtered = dict(kwargs)
        n_jobs = filtered.pop("n_jobs", None)
        estimator = original(base_estimator, space=space, **filtered)
        if estimator is None or n_jobs is None:
            return estimator
        params = estimator.get_params(deep=False)
        if "n_jobs" in params:
            estimator.set_params(n_jobs=n_jobs)
        return estimator

    skopt_utils.cook_estimator = cook_estimator
    skopt_optimizer.cook_estimator = cook_estimator
    _SKOPT_GP_PATCHED = True


def _count_grid_candidates(param_grid: dict[str, list[Any]]) -> int:
    total = 1
    for values in param_grid.values():
        total *= len(values)
    return total

def _best_params_from_estimator(estimator) -> dict[str, Any]:
    params = getattr(estimator, "best_params_", None)
    if params is None:
        raise AttributeError("Searcher did not expose best_params_.")
    return dict(params)

def _run_sklearn_search(
    searcher,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    model_name: str,
    tuner: str,
    scoring: str,
    cv_splits: int,
    n_candidates: int,
) -> TuneResult:
    searcher.fit(features, target)
    return TuneResult(
        model_name=model_name,
        tuner=tuner,
        best_params=_best_params_from_estimator(searcher),
        best_score=float(searcher.best_score_),
        scoring=scoring,
        n_candidates=n_candidates,
        cv_splits=cv_splits,
    )

def _tune_optuna(
    pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    model_name: str,
    scoring: str,
    cv,
    n_trials: int,
    random_state: int,
) -> TuneResult:
    import optuna
    scorer = _resolve_scorer(scoring)
    param_grid = get_param_grid(model_name)

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {}
        for key, choices in param_grid.items():
            params[key] = trial.suggest_categorical(key, choices)
        candidate = clone(pipeline).set_params(**params)
        scores = cross_val_score(
            candidate,
            features,
            target,
            scoring=scorer,
            cv=cv,
            n_jobs=None,
        )
        return float(scores.mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return TuneResult(
        model_name=model_name,
        tuner="optuna",
        best_params=dict(study.best_params),
        best_score=float(study.best_value),
        scoring=scoring,
        n_candidates=n_trials,
        cv_splits=cv.get_n_splits(features, target),
    )

def tune(
    method: TunerName,
    model_name: str,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    scoring: str = "pr_auc",
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    n_iter: int = 4,
    n_trials: int = 4,
    factor: int = 2,
) -> TuneResult:
    if method not in TUNER_NAMES:
        raise ValueError(f"Unknown tuner '{method}'. Expected one of {TUNER_NAMES}.")
    if model_name not in ADVANCED_MODEL_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Expected one of {ADVANCED_MODEL_NAMES}."
        )

    pipelines = build_advanced_pipelines(features, target, random_state=random_state)
    pipeline = pipelines[model_name]
    param_grid = get_param_grid(model_name)
    cv = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    scorer = _resolve_scorer(scoring)

    if method == "grid":
        searcher = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scorer,
            cv=cv,
            n_jobs=None,
            refit=True,
        )
        return _run_sklearn_search(
            searcher,
            features,
            target,
            model_name=model_name,
            tuner=method,
            scoring=scoring,
            cv_splits=n_splits,
            n_candidates=_count_grid_candidates(param_grid),
        )

    if method == "random":
        searcher = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scorer,
            cv=cv,
            random_state=random_state,
            n_jobs=None,
            refit=True,
        )
        return _run_sklearn_search(
            searcher,
            features,
            target,
            model_name=model_name,
            tuner=method,
            scoring=scoring,
            cv_splits=n_splits,
            n_candidates=n_iter,
        )

    if method == "halving_grid":
        searcher = HalvingGridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            factor=factor,
            scoring=scorer,
            cv=cv,
            random_state=random_state,
            n_jobs=None,
            refit=True,
        )
        return _run_sklearn_search(
            searcher,
            features,
            target,
            model_name=model_name,
            tuner=method,
            scoring=scoring,
            cv_splits=n_splits,
            n_candidates=_count_grid_candidates(param_grid),
        )

    if method == "halving_random":
        searcher = HalvingRandomSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_candidates=n_iter,
            factor=factor,
            scoring=scorer,
            cv=cv,
            random_state=random_state,
            n_jobs=None,
            refit=True,
        )
        return _run_sklearn_search(
            searcher,
            features,
            target,
            model_name=model_name,
            tuner=method,
            scoring=scoring,
            cv_splits=n_splits,
            n_candidates=n_iter,
        )

    if method == "bayes":
        from skopt import BayesSearchCV

        _ensure_skopt_gp_accepts_modern_sklearn()
        searcher = BayesSearchCV(
            estimator=pipeline,
            search_spaces=get_bayes_search_spaces(model_name),
            n_iter=n_iter,
            scoring=scorer,
            cv=cv,
            random_state=random_state,
            n_jobs=None,
            refit=True,
        )
        return _run_sklearn_search(
            searcher,
            features,
            target,
            model_name=model_name,
            tuner=method,
            scoring=scoring,
            cv_splits=n_splits,
            n_candidates=n_iter,
        )

    return _tune_optuna(
        pipeline,
        features,
        target,
        model_name=model_name,
        scoring=scoring,
        cv=cv,
        n_trials=n_trials,
        random_state=random_state,
    )

def compare_tuners(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    model_names: tuple[str, ...] = ADVANCED_MODEL_NAMES,
    tuners: tuple[TunerName, ...] = TUNER_NAMES,
    scoring: str = "pr_auc",
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    n_iter: int = 4,
    n_trials: int = 4,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name in model_names:
        for tuner in tuners:
            result = tune(
                tuner,
                model_name,
                features,
                target,
                scoring=scoring,
                n_splits=n_splits,
                random_state=random_state,
                n_iter=n_iter,
                n_trials=n_trials,
            )
            rows.append(
                {
                    "model": result.model_name,
                    "tuner": result.tuner,
                    "scoring": result.scoring,
                    "best_score": result.best_score,
                    "n_candidates": result.n_candidates,
                    "cv_splits": result.cv_splits,
                    "best_params": result.best_params,
                }
            )
    return pd.DataFrame(rows)

def tune_result_to_dict(result: TuneResult) -> dict[str, Any]:
    payload = asdict(result)
    return payload

def save_tune_result(
    result: TuneResult,
    path: Path | str | None = None,
    *,
    configs_dir: Path | str | None = None,
) -> Path:
    if path is None:
        base = Path(configs_dir) if configs_dir is not None else DEFAULT_CONFIGS_DIR
        path = base / f"best_params_{result.model_name}_{result.tuner}.yaml"
    else:
        path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": result.model_name,
        "tuner": result.tuner,
        "scoring": result.scoring,
        "best_score": result.best_score,
        "n_candidates": result.n_candidates,
        "cv_splits": result.cv_splits,
        "best_params": result.best_params,
    }
    # Re-running the search rewrites this file. Keep a previously saved operating
    # threshold so it is not silently dropped; re-run threshold analysis if the
    # model itself changed.
    if path.exists():
        kept_threshold = load_operating_threshold(path)
        if kept_threshold is not None:
            payload["operating_threshold"] = kept_threshold
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return path

def load_operating_threshold(path: Path | str) -> float | None:
    """
    Return the decision threshold saved in a champion YAML, or None if absent.

    The threshold is stored next to the model parameters so the API and the
    fairness report use the same value. Values outside [0, 1] are rejected.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict) or "operating_threshold" not in payload:
        return None
    try:
        value = float(payload["operating_threshold"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"operating_threshold must be a number: {path}") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"operating_threshold must be between 0 and 1: {path}")
    return value


def write_operating_threshold(path: Path | str, threshold: float) -> Path:
    """Save the operating threshold into a champion YAML, keeping all other keys."""
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("operating_threshold must be between 0 and 1.")
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}, got {type(payload)!r}")
    payload["operating_threshold"] = round(float(threshold), 4)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return path


def load_tune_result(path: Path | str) -> dict[str, Any]:
    """Load a previously saved best-params YAML file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}, got {type(payload)!r}")
    required = {
        "model_name",
        "tuner",
        "scoring",
        "best_score",
        "best_params",
    }
    missing = required - set(payload)
    if missing:
        raise KeyError(f"YAML missing required keys {sorted(missing)}: {path}")
    return payload

def save_best_from_comparison(
    comparison: pd.DataFrame,
    *,
    configs_dir: Path | str | None = None,
    experiments_dir: Path | str | None = None,
    write_experiment_copy: bool = True,
) -> dict[str, Path]:
    if comparison.empty:
        raise ValueError("comparison table is empty; nothing to save.")
    required_cols = {
        "model",
        "tuner",
        "scoring",
        "best_score",
        "best_params",
    }
    missing = required_cols - set(comparison.columns)
    if missing:
        raise KeyError(f"comparison missing columns: {sorted(missing)}")

    winner = comparison.sort_values("best_score", ascending=False).iloc[0]
    result = TuneResult(
        model_name=str(winner["model"]),
        tuner=str(winner["tuner"]),
        best_params=dict(winner["best_params"]),
        best_score=float(winner["best_score"]),
        scoring=str(winner["scoring"]),
        n_candidates=int(winner.get("n_candidates", 0)),
        cv_splits=int(winner.get("cv_splits", 0)),
    )

    paths: dict[str, Path] = {
        "config": save_tune_result(result, configs_dir=configs_dir),
    }
    if write_experiment_copy:
        exp_dir = (
            Path(experiments_dir)
            if experiments_dir is not None
            else DEFAULT_EXPERIMENTS_DIR
        )
        paths["experiment"] = save_tune_result(
            result,
            exp_dir / f"best_params_{result.model_name}_{result.tuner}.yaml",
        )
    return paths
