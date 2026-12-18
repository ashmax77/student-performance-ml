from __future__ import annotations
from typing import Any, Iterable
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import get_engineered_features_and_target
from .preprocess import build_preprocessor
from .split import RANDOM_STATE, TrainTestSplit, stratified_train_test_split

BASELINE_MODEL_NAMES = (
    "dummy",
    "logistic_regression",
    "random_forest",
)

SMOTE_MODEL_NAMES = (
    "logistic_regression_smote",
    "random_forest_smote",
)

ADVANCED_MODEL_NAMES = (
    "xgboost",
    "lightgbm",
    "random_forest",
)

PipelineLike = Pipeline | ImbPipeline


def compute_scale_pos_weight(target: pd.Series) -> float:
    n_pos = int((target == 1).sum())
    n_neg = int((target == 0).sum())
    if n_pos <= 0 or n_neg <= 0:
        return 1.0
    return float(n_neg) / float(n_pos)

def get_baseline_classifiers(
    *,
    random_state: int = RANDOM_STATE,
    class_weight: str | dict | None = "balanced",
) -> dict[str, Any]:
    return {
        "dummy": DummyClassifier(strategy="most_frequent", random_state=random_state),
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
            class_weight=class_weight,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight=class_weight,
        ),
    }

def get_smote_classifiers(
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    return {
        "logistic_regression_smote": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
            class_weight=None,
        ),
        "random_forest_smote": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight=None,
        ),
    }

def get_advanced_classifiers(
    *,
    random_state: int = RANDOM_STATE,
    scale_pos_weight: float = 1.0,
) -> dict[str, Any]:
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "xgboost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary",
            is_unbalance=True,
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
            # Avoid OpenMP access-violation crashes seen on some Windows builds.
            force_col_wise=True,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight="balanced",
        ),
    }

def build_model_pipeline(
    classifier: Any,
    features_for_schema: pd.DataFrame,
    *,
    use_smote: bool = False,
    random_state: int = RANDOM_STATE,
    smote_k_neighbors: int = 5,
) -> PipelineLike:
    preprocessor = build_preprocessor(features_for_schema)
    if use_smote:
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "smote",
                    SMOTE(
                        random_state=random_state,
                        k_neighbors=smote_k_neighbors,
                    ),
                ),
                ("classifier", classifier),
            ]
        )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

def build_baseline_pipelines(
    features_for_schema: pd.DataFrame,
    *,
    random_state: int = RANDOM_STATE,
    use_smote: bool = False,
    smote_k_neighbors: int = 5,
) -> dict[str, PipelineLike]:
    if use_smote:
        classifiers = get_smote_classifiers(random_state=random_state)
        return {
            name: build_model_pipeline(
                classifier,
                features_for_schema,
                use_smote=True,
                random_state=random_state,
                smote_k_neighbors=smote_k_neighbors,
            )
            for name, classifier in classifiers.items()
        }

    classifiers = get_baseline_classifiers(random_state=random_state)
    return {
        name: build_model_pipeline(
            classifier,
            features_for_schema,
            use_smote=False,
            random_state=random_state,
        )
        for name, classifier in classifiers.items()
    }

def load_split_for_training(
    *,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series, TrainTestSplit]:
    features, target = get_engineered_features_and_target()
    split = stratified_train_test_split(
        features,
        target,
        random_state=random_state,
    )
    return features, target, split

def fit_baseline_models(
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    use_smote: bool = False,
    smote_k_neighbors: int = 5,
) -> dict[str, PipelineLike]:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipelines = build_baseline_pipelines(
        split.X_train,
        random_state=random_state,
        use_smote=use_smote,
        smote_k_neighbors=smote_k_neighbors,
    )
    fitted: dict[str, PipelineLike] = {}
    for name, pipeline in pipelines.items():
        pipeline.fit(split.X_train, split.y_train)
        fitted[name] = pipeline
    return fitted

def build_advanced_pipelines(
    features_for_schema: pd.DataFrame,
    target_for_weights: pd.Series,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, PipelineLike]:
    scale_pos_weight = compute_scale_pos_weight(target_for_weights)
    classifiers = get_advanced_classifiers(
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
    )
    return {
        name: build_model_pipeline(
            classifier,
            features_for_schema,
            use_smote=False,
            random_state=random_state,
        )
        for name, classifier in classifiers.items()
    }

def fit_advanced_models(
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    model_names: Iterable[str] | None = None,
) -> dict[str, PipelineLike]:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipelines = build_advanced_pipelines(
        split.X_train,
        split.y_train,
        random_state=random_state,
    )
    selected = tuple(model_names) if model_names is not None else ADVANCED_MODEL_NAMES
    unknown = [name for name in selected if name not in pipelines]
    if unknown:
        raise ValueError(f"Unknown advanced model(s): {unknown}")
    fitted: dict[str, PipelineLike] = {}
    for name in selected:
        pipeline = pipelines[name]
        pipeline.fit(split.X_train, split.y_train)
        fitted[name] = pipeline
    return fitted
