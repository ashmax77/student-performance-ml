from __future__ import annotations
from pathlib import Path
import pandas as pd
from .data import LEAKAGE_COLUMNS, get_features_and_target

FEATURE_SET_VERSION = "v1"
HIGH_ABSENCES_THRESHOLD = 10

ENGINEERED_FEATURE_NAMES: tuple[str, ...] = (
    "parent_edu_mean",
    "alcohol_weekly",
    "study_freetime_ratio",
    "study_goout_ratio",
    "high_absences",
    "has_failures",
)

BASE_FEATURE_NAMES: tuple[str, ...] = (
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
)

FEATURE_NAMES_V1: tuple[str, ...] = BASE_FEATURE_NAMES + ENGINEERED_FEATURE_NAMES

def add_engineered_features(features: pd.DataFrame) -> pd.DataFrame:
    required = {"Medu", "Fedu", "Dalc", "Walc", "studytime", "freetime", "goout", "absences", "failures"}
    missing = required - set(features.columns)
    if missing:
        raise KeyError(f"Missing columns required for feature engineering: {sorted(missing)}")
    if set(LEAKAGE_COLUMNS) & set(features.columns):
        raise ValueError("Grade leakage columns must not be present during feature engineering.")

    out = features.copy()
    out["parent_edu_mean"] = (out["Medu"] + out["Fedu"]) / 2.0
    out["alcohol_weekly"] = out["Dalc"] + out["Walc"]
    out["study_freetime_ratio"] = out["studytime"] / (out["freetime"] + 1)
    out["study_goout_ratio"] = out["studytime"] / (out["goout"] + 1)
    out["high_absences"] = (out["absences"] >= HIGH_ABSENCES_THRESHOLD).astype(int)
    out["has_failures"] = (out["failures"] > 0).astype(int)
    return out

def get_versioned_feature_names(version: str = FEATURE_SET_VERSION) -> tuple[str, ...]:
    if version == "v1":
        return FEATURE_NAMES_V1
    raise ValueError(f"Unknown feature set version: {version}")

def prepare_feature_matrix(
    features: pd.DataFrame | None = None,
    *,
    version: str = FEATURE_SET_VERSION,
) -> pd.DataFrame:
    if features is None:
        features, _ = get_features_and_target()

    engineered = add_engineered_features(features)
    expected = get_versioned_feature_names(version)
    missing = [name for name in expected if name not in engineered.columns]
    if missing:
        raise KeyError(f"Feature matrix missing expected columns for {version}: {missing}")
    return engineered.loc[:, list(expected)]

def get_engineered_features_and_target(
    data_path: Path | str | None = None,
    *,
    version: str = FEATURE_SET_VERSION,
) -> tuple[pd.DataFrame, pd.Series]:
    features, target = get_features_and_target(data_path)
    return prepare_feature_matrix(features, version=version), target
