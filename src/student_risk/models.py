from __future__ import annotations
from typing import Any
import pandas as pd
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

def get_baseline_classifiers(
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    return {
        "dummy": DummyClassifier(strategy="most_frequent", random_state=random_state),
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
            class_weight="balanced",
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
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features_for_schema)),
            ("classifier", classifier),
        ]
    )

def build_baseline_pipelines(
    features_for_schema: pd.DataFrame,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    classifiers = get_baseline_classifiers(random_state=random_state)
    return {
        name: build_model_pipeline(classifier, features_for_schema)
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
) -> dict[str, Pipeline]:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipelines = build_baseline_pipelines(split.X_train, random_state=random_state)
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in pipelines.items():
        pipeline.fit(split.X_train, split.y_train)
        fitted[name] = pipeline
    return fitted
