from __future__ import annotations
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "student-mat.csv"

TARGET_COLUMN = "at_risk"
LEAKAGE_COLUMNS = ("G1", "G2", "G3")
AT_RISK_GRADE_THRESHOLD = 10

def load_raw_student_mat(data_path: Path | str | None = None) -> pd.DataFrame:
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Student Mathematics dataset not found: {path}")
    return pd.read_csv(path, sep=";")

def add_at_risk_target(
    frame: pd.DataFrame,
    *,
    grade_column: str = "G3",
    threshold: int = AT_RISK_GRADE_THRESHOLD,
) -> pd.DataFrame:
    if grade_column not in frame.columns:
        raise KeyError(f"Required grade column missing: {grade_column}")
    result = frame.copy()
    result[TARGET_COLUMN] = (result[grade_column] < threshold).astype(int)
    return result

def drop_leakage_columns(frame: pd.DataFrame) -> pd.DataFrame:
    present = [column for column in LEAKAGE_COLUMNS if column in frame.columns]
    return frame.drop(columns=present)

def prepare_modeling_frame(data_path: Path | str | None = None) -> pd.DataFrame:
    labeled = add_at_risk_target(load_raw_student_mat(data_path))
    return drop_leakage_columns(labeled)

def get_features_and_target(
    data_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    frame = prepare_modeling_frame(data_path)
    features = frame.drop(columns=[TARGET_COLUMN])
    target = frame[TARGET_COLUMN]
    return features, target
