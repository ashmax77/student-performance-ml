from __future__ import annotations
from typing import Sequence
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def get_feature_column_groups(
    features: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    numeric_features = features.select_dtypes(include="number").columns.tolist()
    categorical_features = features.select_dtypes(exclude="number").columns.tolist()
    return numeric_features, categorical_features

def build_preprocessor(
    features: pd.DataFrame,
    *,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
) -> ColumnTransformer:
    if numeric_features is None or categorical_features is None:
        inferred_numeric, inferred_categorical = get_feature_column_groups(features)
        numeric_features = (
            list(numeric_features) if numeric_features is not None else inferred_numeric
        )
        categorical_features = (
            list(categorical_features)
            if categorical_features is not None
            else inferred_categorical
        )
    else:
        numeric_features = list(numeric_features)
        categorical_features = list(categorical_features)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

def fit_preprocessor(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
) -> ColumnTransformer:
    preprocessor.fit(X_train)
    return preprocessor
