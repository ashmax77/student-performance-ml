from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from .data import PROJECT_ROOT
from .models import (
    ADVANCED_MODEL_NAMES,
    PipelineLike,
    build_advanced_pipelines,
    build_baseline_pipelines,
    fit_baseline_models,
    load_split_for_training,
)
from .split import RANDOM_STATE, TrainTestSplit

PHASE0_RF_F1_AT_RISK = 0.511

N_CV_SPLITS = 5
DEFAULT_BEST_PARAMS_PATH = (
    PROJECT_ROOT / "configs" / "best_params_random_forest_grid.yaml"
)
DEFAULT_THRESHOLD_GRID = tuple(round(t, 2) for t in np.linspace(0.05, 0.95, 19))
DEFAULT_CV_SCORING = {
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
    "pr_auc": make_scorer(average_precision_score, response_method="predict_proba"),
}

def make_stratified_kfold(
    *,
    n_splits: int = N_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

def cross_validate_pipeline(
    pipeline: Any,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    cv: StratifiedKFold | None = None,
    scoring: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cv = cv or make_stratified_kfold()
    scoring = scoring or DEFAULT_CV_SCORING
    return cross_validate(
        clone(pipeline),
        features,
        target,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=None,
    )

def summarize_cv_scores(cv_results: dict[str, Any]) -> dict[str, float]:
    return {
        metric.removeprefix("test_"): float(values.mean())
        for metric, values in cv_results.items()
        if metric.startswith("test_")
    }

def cross_validate_baseline_models(
    features: pd.DataFrame | None = None,
    target: pd.Series | None = None,
    *,
    use_holdout_train_only: bool = True,
    use_smote: bool = False,
    random_state: int = RANDOM_STATE,
    n_splits: int = N_CV_SPLITS,
    scoring: dict[str, Any] | None = None,
    smote_k_neighbors: int = 5,
) -> pd.DataFrame:
    if features is None or target is None:
        if features is not None or target is not None:
            raise ValueError("Pass both features and target, or neither.")
        loaded_features, loaded_target, split = load_split_for_training(
            random_state=random_state
        )
        if use_holdout_train_only:
            features, target = split.X_train, split.y_train
        else:
            features, target = loaded_features, loaded_target

    cv = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    pipelines = build_baseline_pipelines(
        features,
        random_state=random_state,
        use_smote=use_smote,
        smote_k_neighbors=smote_k_neighbors,
    )

    rows: list[dict[str, float | str]] = []
    for name, pipeline in pipelines.items():
        cv_results = cross_validate_pipeline(
            pipeline,
            features,
            target,
            cv=cv,
            scoring=scoring,
        )
        summary = summarize_cv_scores(cv_results)
        rows.append(
            {
                "model": name,
                "imbalance": "smote" if use_smote else "class_weight",
                **summary,
            }
        )

    return pd.DataFrame(rows).set_index("model")

def compute_classification_metrics(
    y_true: pd.Series,
    y_pred,
    y_proba,
) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }

def evaluate_holdout_models(
    split: TrainTestSplit | None = None,
    *,
    use_smote: bool = False,
    random_state: int = RANDOM_STATE,
    smote_k_neighbors: int = 5,
) -> pd.DataFrame:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    fitted = fit_baseline_models(
        split,
        random_state=random_state,
        use_smote=use_smote,
        smote_k_neighbors=smote_k_neighbors,
    )

    rows: list[dict[str, float | str]] = []
    for name, pipeline in fitted.items():
        predictions = pipeline.predict(split.X_test)
        probabilities = pipeline.predict_proba(split.X_test)[:, 1]
        metrics = compute_classification_metrics(split.y_test, predictions, probabilities)
        rows.append(
            {
                "model": name,
                "imbalance": "smote" if use_smote else "class_weight",
                **metrics,
            }
        )
    return pd.DataFrame(rows).set_index("model")

def add_phase0_comparison(
    results: pd.DataFrame,
    *,
    baseline_f1: float = PHASE0_RF_F1_AT_RISK,
) -> pd.DataFrame:
    compared = results.copy()
    compared["phase0_rf_f1"] = baseline_f1
    compared["f1_minus_phase0"] = compared["f1"] - baseline_f1
    compared["beats_phase0_f1"] = compared["f1"] > baseline_f1
    return compared

def run_baseline_experiment(
    *,
    include_smote: bool = True,
    n_splits: int = N_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame]:
    _, _, split = load_split_for_training(random_state=random_state)
    tables: dict[str, pd.DataFrame] = {}

    cv_weight = cross_validate_baseline_models(
        split.X_train,
        split.y_train,
        use_smote=False,
        n_splits=n_splits,
        random_state=random_state,
    )
    holdout_weight = evaluate_holdout_models(
        split,
        use_smote=False,
        random_state=random_state,
    )
    tables["cv_class_weight"] = add_phase0_comparison(cv_weight)
    tables["holdout_class_weight"] = add_phase0_comparison(holdout_weight)

    if include_smote:
        cv_smote = cross_validate_baseline_models(
            split.X_train,
            split.y_train,
            use_smote=True,
            n_splits=n_splits,
            random_state=random_state,
        )
        holdout_smote = evaluate_holdout_models(
            split,
            use_smote=True,
            random_state=random_state,
        )
        tables["cv_smote"] = add_phase0_comparison(cv_smote)
        tables["holdout_smote"] = add_phase0_comparison(holdout_smote)

    return tables

def fit_tuned_advanced_pipeline(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
) -> PipelineLike:
    if model_name not in ADVANCED_MODEL_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Expected one of {ADVANCED_MODEL_NAMES}."
        )
    if not isinstance(best_params, dict) or not best_params:
        raise ValueError("best_params must be a non-empty mapping.")

    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipelines = build_advanced_pipelines(
        split.X_train,
        split.y_train,
        random_state=random_state,
    )
    pipeline = pipelines[model_name].set_params(**best_params)
    pipeline.fit(split.X_train, split.y_train)
    return pipeline

def evaluate_tuned_holdout(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    tuner: str | None = None,
    tuning_score: float | None = None,
    tuning_scoring: str | None = None,
) -> pd.DataFrame:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipeline = fit_tuned_advanced_pipeline(
        model_name,
        best_params,
        split,
        random_state=random_state,
    )
    predictions = pipeline.predict(split.X_test)
    probabilities = pipeline.predict_proba(split.X_test)[:, 1]
    metrics = compute_classification_metrics(split.y_test, predictions, probabilities)

    row: dict[str, Any] = {
        "model": model_name,
        "tuner": tuner if tuner is not None else "",
        "tuning_scoring": tuning_scoring if tuning_scoring is not None else "",
        "tuning_best_score": (
            float(tuning_score) if tuning_score is not None else float("nan")
        ),
        **metrics,
    }
    results = pd.DataFrame([row]).set_index("model")
    return add_phase0_comparison(results)

def evaluate_final_holdout_from_yaml(
    path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    from .tuning import load_tune_result

    config_path = Path(path) if path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(config_path)
    return evaluate_tuned_holdout(
        str(payload["model_name"]),
        dict(payload["best_params"]),
        split,
        random_state=random_state,
        tuner=str(payload.get("tuner", "")),
        tuning_score=(
            float(payload["best_score"]) if "best_score" in payload else None
        ),
        tuning_scoring=str(payload.get("scoring", "")),
    )

def compute_threshold_curve(
    y_true: pd.Series,
    y_proba,
    *,
    thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(y_proba, dtype=float)
    if y.ndim != 1 or proba.ndim != 1:
        raise ValueError("y_true and y_proba must be 1-d.")
    if len(y) != len(proba):
        raise ValueError("y_true and y_proba must have the same length.")

    grid = (
        DEFAULT_THRESHOLD_GRID
        if thresholds is None
        else tuple(float(t) for t in thresholds)
    )
    n_neg = int((y == 0).sum())
    rows: list[dict[str, float | int]] = []
    for threshold in grid:
        pred = (proba >= threshold).astype(int)
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "predicted_positive_rate": float(pred.mean()),
                "false_positives": fp,
                "false_positive_rate": float(fp / n_neg) if n_neg else 0.0,
                "true_negatives": tn,
            }
        )
    return pd.DataFrame(rows)

def select_operating_threshold(
    curve: pd.DataFrame,
    *,
    objective: str = "f1",
) -> dict[str, float | int]:
    if curve.empty:
        raise ValueError("threshold curve is empty.")
    if objective not in curve.columns:
        raise KeyError(f"objective '{objective}' not in curve columns {list(curve.columns)}")

    ranked = curve.sort_values(
        [objective, "threshold"],
        ascending=[False, True],
        kind="mergesort",
    )
    best = ranked.iloc[0]
    return {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "false_positives": int(best["false_positives"]),
        "false_positive_rate": float(best["false_positive_rate"]),
        "predicted_positive_rate": float(best["predicted_positive_rate"]),
        "objective": objective,
        "objective_value": float(best[objective]),
    }

def metrics_at_threshold(
    y_true: pd.Series,
    y_proba,
    threshold: float,
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(y_proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    n_neg = int((y == 0).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    base = compute_classification_metrics(y_true, pred, proba)
    base["threshold"] = float(threshold)
    base["false_positives"] = float(fp)
    base["false_positive_rate"] = float(fp / n_neg) if n_neg else 0.0
    base["predicted_positive_rate"] = float(pred.mean())
    return base

def analyze_thresholds_for_tuned_model(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
    objective: str = "f1",
    tuner: str | None = None,
) -> dict[str, Any]:

    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipeline = fit_tuned_advanced_pipeline(
        model_name,
        best_params,
        split,
        random_state=random_state,
    )
    train_proba = pipeline.predict_proba(split.X_train)[:, 1]
    test_proba = pipeline.predict_proba(split.X_test)[:, 1]

    train_curve = compute_threshold_curve(
        split.y_train, train_proba, thresholds=thresholds
    )
    test_curve = compute_threshold_curve(
        split.y_test, test_proba, thresholds=thresholds
    )
    selection = select_operating_threshold(train_curve, objective=objective)
    selected_threshold = float(selection["threshold"])

    test_at_selected = metrics_at_threshold(
        split.y_test, test_proba, selected_threshold
    )
    default_at_half = metrics_at_threshold(split.y_test, test_proba, 0.5)

    comparison = pd.DataFrame(
        [
            {
                "model": model_name,
                "tuner": tuner if tuner is not None else "",
                "selection_split": "train",
                "selection_objective": objective,
                **test_at_selected,
            }
        ]
    ).set_index("model")
    comparison = add_phase0_comparison(comparison)

    return {
        "model_name": model_name,
        "tuner": tuner if tuner is not None else "",
        "train_curve": train_curve,
        "test_curve": test_curve,
        "selection": selection,
        "test_at_selected": test_at_selected,
        "test_at_0_5": default_at_half,
        "comparison": comparison,
    }

def analyze_thresholds_from_yaml(
    path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
    objective: str = "f1",
) -> dict[str, Any]:
    from .tuning import load_tune_result

    config_path = Path(path) if path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(config_path)
    return analyze_thresholds_for_tuned_model(
        str(payload["model_name"]),
        dict(payload["best_params"]),
        split,
        random_state=random_state,
        thresholds=thresholds,
        objective=objective,
        tuner=str(payload.get("tuner", "")),
    )
