from __future__ import annotations
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split
from .data import get_features_and_target

RANDOM_STATE = 42
TEST_SIZE = 0.2

class TrainTestSplit(NamedTuple):
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

def stratified_train_test_split(
    features: pd.DataFrame | None = None,
    target: pd.Series | None = None,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> TrainTestSplit:

    if features is None or target is None:
        if features is not None or target is not None:
            raise ValueError("Pass both features and target, or neither.")
        features, target = get_features_and_target()

    if len(features) != len(target):
        raise ValueError("features and target must have the same number of rows.")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    return TrainTestSplit(X_train, X_test, y_train, y_test)
