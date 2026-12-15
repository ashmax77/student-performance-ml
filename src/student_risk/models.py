from __future__ import annotations
from typing import Any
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

PipelineLike = Pipeline | ImbPipeline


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
