from __future__ import annotations
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from .models import build_baseline_pipelines, load_split_for_training
from .split import RANDOM_STATE

N_CV_SPLITS = 5
DEFAULT_CV_SCORING = {
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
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
