"""Training reference statistics and drift checks for incoming data.

``build_reference`` summarizes the training features once (numeric means/spread/range,
category frequencies, missingness). ``check_row_drift`` compares one API request
against it; ``check_batch_drift`` compares a batch (e.g. a week of requests).
Drift flags are advisory: they say "this input looks unlike the training data",
not "the prediction is wrong".
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT
from .features import BASE_FEATURE_NAMES, FEATURE_SET_VERSION

DEFAULT_DRIFT_REFERENCE_PATH = PROJECT_ROOT / "configs" / "drift_reference.json"
REFERENCE_SCHEMA_VERSION = 1

ROW_Z_LIMIT = 3.0  # |z| above this flags a numeric value as unusual
# Features with this many distinct training values or fewer (1-5 ratings, 0-4 levels)
# are checked by range only: a rare but valid rating such as 5 is not "drift".
ORDINAL_MAX_UNIQUE = 6
ROW_MIN_CATEGORY_FREQ = 0.02  # categories rarer than this in training are flagged
BATCH_MIN_ROWS = 30
BATCH_Z_LIMIT = 3.0  # shift of the batch mean, in standard errors
BATCH_MAX_FREQ_SHIFT = 0.25  # total variation distance between category frequencies
BATCH_MAX_MISSING_SHIFT = 0.10


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def build_reference(
    features: pd.DataFrame,
    *,
    columns: tuple[str, ...] = BASE_FEATURE_NAMES,
    feature_set_version: str = FEATURE_SET_VERSION,
) -> dict[str, Any]:
    """Per-feature training statistics (aggregates only, no student rows)."""
    missing = [c for c in columns if c not in features.columns]
    if missing:
        raise KeyError(f"Reference columns missing from features: {missing}")
    numeric: dict[str, dict[str, float]] = {}
    categorical: dict[str, dict[str, Any]] = {}
    for column in columns:
        series = features[column]
        miss = float(series.isna().mean())
        if _is_numeric(series):
            clean = series.dropna().astype(float)
            numeric[column] = {
                "mean": float(clean.mean()),
                "std": float(clean.std(ddof=0)),
                "min": float(clean.min()),
                "max": float(clean.max()),
                "n_unique": int(clean.nunique()),
                "missing_rate": miss,
            }
        else:
            freq = series.dropna().astype(str).value_counts(normalize=True)
            categorical[column] = {
                "frequencies": {str(k): float(v) for k, v in freq.items()},
                "missing_rate": miss,
            }
    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "feature_set_version": feature_set_version,
        "n_rows": int(len(features)),
        "numeric": numeric,
        "categorical": categorical,
    }


def save_reference(reference: dict[str, Any], path: Path | str | None = None) -> Path:
    target = Path(path) if path is not None else DEFAULT_DRIFT_REFERENCE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def load_reference(path: Path | str | None = None) -> dict[str, Any] | None:
    """Load the saved reference, or ``None`` if the file is absent or unreadable."""
    target = Path(path) if path is not None else DEFAULT_DRIFT_REFERENCE_PATH
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "numeric" not in data or "categorical" not in data:
        return None
    return data


def check_row_drift(
    row: dict[str, Any] | pd.Series,
    reference: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare one request with the training reference.

    Flags a numeric value outside the training min/max, and (for wide-range features
    only) one more than ``ROW_Z_LIMIT`` standard deviations from the mean. Small-scale
    ordinal features are checked by range only. Flags a category unseen or very rare
    in training.
    """
    values = dict(row)
    flagged: list[dict[str, Any]] = []
    for name, stats in reference["numeric"].items():
        if name not in values or values[name] is None or pd.isna(values[name]):
            continue
        x = float(values[name])
        std = float(stats["std"])
        z = (x - stats["mean"]) / std if std > 0 else (0.0 if x == stats["mean"] else math.inf)
        out_of_range = x < stats["min"] or x > stats["max"]
        # References saved before n_unique existed fall back to the z rule for every feature.
        is_ordinal = int(stats.get("n_unique", ORDINAL_MAX_UNIQUE + 1)) <= ORDINAL_MAX_UNIQUE
        unusual_z = abs(z) > ROW_Z_LIMIT and not is_ordinal
        if out_of_range or unusual_z:
            flagged.append(
                {
                    "feature": name,
                    "reason": "outside training range" if out_of_range else f"|z|>{ROW_Z_LIMIT:g}",
                    "value": x,
                    "z": None if math.isinf(z) else round(float(z), 2),
                }
            )
    for name, stats in reference["categorical"].items():
        if name not in values or values[name] is None or pd.isna(values[name]):
            continue
        freq = float(stats["frequencies"].get(str(values[name]), 0.0))
        if freq < ROW_MIN_CATEGORY_FREQ:
            flagged.append(
                {
                    "feature": name,
                    "reason": "unseen category" if freq == 0 else "rare category",
                    "value": str(values[name]),
                    "z": None,
                }
            )
    return {
        "drift_flag": bool(flagged),
        "features": [f["feature"] for f in flagged],
        "details": flagged,
    }


def check_batch_drift(
    frame: pd.DataFrame,
    reference: dict[str, Any],
    *,
    min_rows: int = BATCH_MIN_ROWS,
) -> pd.DataFrame:
    """
    Per-feature drift table for a batch of requests.

    Numeric: batch mean vs training mean in standard errors. Categorical: total
    variation distance between frequencies. Both: change in missingness. A batch
    smaller than ``min_rows`` is rejected because the statistics would be noise.
    """
    if len(frame) < min_rows:
        raise ValueError(f"Batch drift needs at least {min_rows} rows, got {len(frame)}")
    rows: list[dict[str, Any]] = []
    for name, stats in reference["numeric"].items():
        if name not in frame.columns:
            continue
        col = pd.to_numeric(frame[name], errors="coerce")
        miss = float(col.isna().mean())
        clean = col.dropna()
        std = float(stats["std"])
        if clean.empty:
            score, shifted = float("nan"), False
        else:
            se = std / math.sqrt(len(clean)) if std > 0 else 0.0
            diff = float(clean.mean()) - stats["mean"]
            score = diff / se if se > 0 else (0.0 if diff == 0 else math.inf)
            shifted = abs(score) > BATCH_Z_LIMIT
        miss_shift = abs(miss - stats["missing_rate"])
        rows.append(
            {
                "feature": name,
                "kind": "numeric",
                "score": score,
                "missing_shift": miss_shift,
                "drifted": bool(shifted or miss_shift > BATCH_MAX_MISSING_SHIFT),
            }
        )
    for name, stats in reference["categorical"].items():
        if name not in frame.columns:
            continue
        col = frame[name]
        miss = float(col.isna().mean())
        freq = col.dropna().astype(str).value_counts(normalize=True)
        cats = set(stats["frequencies"]) | set(freq.index)
        tvd = 0.5 * sum(
            abs(float(freq.get(c, 0.0)) - float(stats["frequencies"].get(c, 0.0))) for c in cats
        )
        miss_shift = abs(miss - stats["missing_rate"])
        rows.append(
            {
                "feature": name,
                "kind": "categorical",
                "score": float(tvd),
                "missing_shift": miss_shift,
                "drifted": bool(tvd > BATCH_MAX_FREQ_SHIFT or miss_shift > BATCH_MAX_MISSING_SHIFT),
            }
        )
    return pd.DataFrame(rows)


def row_drift_flag_rate(frame: pd.DataFrame, reference: dict[str, Any]) -> float:
    """Share of rows in ``frame`` that ``check_row_drift`` flags."""
    if frame.empty:
        return float("nan")
    flags = [check_row_drift(row, reference)["drift_flag"] for _, row in frame.iterrows()]
    return float(np.mean(flags))
