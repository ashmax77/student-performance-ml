"""Slice metrics and calibration helpers for the champion pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import PROJECT_ROOT
from .evaluate import (
    DEFAULT_BEST_PARAMS_PATH,
    DEFAULT_FIGURES_DIR,
    fit_tuned_advanced_pipeline,
    metrics_at_threshold,
)
from .models import load_split_for_training
from .split import RANDOM_STATE, TrainTestSplit

DEFAULT_SLICE_COLUMNS = ("sex", "address", "school")
DEFAULT_OPERATING_THRESHOLD = 0.45


def _binary_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    out = {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "predicted_positive_rate": float(np.mean(y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_true.nunique() > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        out["roc_auc"] = float("nan")
    return out


def slice_metrics_table(
    features: pd.DataFrame,
    y_true: pd.Series,
    y_proba: np.ndarray,
    *,
    slice_columns: Iterable[str] = DEFAULT_SLICE_COLUMNS,
    threshold: float = DEFAULT_OPERATING_THRESHOLD,
) -> pd.DataFrame:
    """Per-group precision/recall/F1 at a fixed operating threshold."""
    feat = features.reset_index(drop=True)
    target = y_true.reset_index(drop=True)
    proba = np.asarray(y_proba, dtype=float)
    y_pred = (proba >= float(threshold)).astype(int)
    rows: list[dict[str, Any]] = []
    overall = _binary_metrics(target, y_pred, proba)
    rows.append(
        {
            "slice_column": "overall",
            "slice_value": "all",
            "threshold": float(threshold),
            **overall,
        }
    )
    for column in slice_columns:
        if column not in feat.columns:
            raise KeyError(f"Slice column missing from features: {column}")
        for value, group in feat.groupby(column, dropna=False):
            idx = group.index.to_numpy()
            metrics = _binary_metrics(target.iloc[idx], y_pred[idx], proba[idx])
            rows.append(
                {
                    "slice_column": column,
                    "slice_value": str(value),
                    "threshold": float(threshold),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _validate_binary_proba_inputs(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure labels/probabilities align and probabilities lie in ``[0, 1]``."""
    labels = np.asarray(y_true)
    proba = np.asarray(y_proba, dtype=float)
    if labels.shape[0] != proba.shape[0]:
        raise ValueError(
            f"y_true and y_proba length mismatch: {labels.shape[0]} vs {proba.shape[0]}"
        )
    if proba.ndim != 1:
        raise ValueError(f"y_proba must be 1-d, got shape {proba.shape}")
    if np.any(~np.isfinite(proba)):
        raise ValueError("y_proba contains non-finite values")
    if np.any(proba < 0.0) or np.any(proba > 1.0):
        raise ValueError("y_proba values must be probabilities in [0, 1]")
    return labels, proba


def calibration_reliability_table(
    y_true: pd.Series,
    y_proba: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, float]:
    """Binned reliability table + Brier score."""
    labels, proba = _validate_binary_proba_inputs(y_true, y_proba)
    frac_pos, mean_pred = calibration_curve(
        labels,
        proba,
        n_bins=n_bins,
        strategy="quantile",
    )
    table = pd.DataFrame(
        {
            "bin": np.arange(1, len(frac_pos) + 1),
            "mean_predicted_probability": mean_pred,
            "fraction_positives": frac_pos,
            "abs_gap": np.abs(mean_pred - frac_pos),
        }
    )
    brier = float(brier_score_loss(labels, proba))
    return table, brier


def plot_calibration_figure(
    y_true: pd.Series,
    y_proba: np.ndarray,
    *,
    output_path: Path,
    n_bins: int = 10,
    title: str = "Calibration curve (outer test)",
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, proba = _validate_binary_proba_inputs(y_true, y_proba)
    frac_pos, mean_pred = calibration_curve(
        labels, proba, n_bins=n_bins, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9aa5b1", label="Perfect")
    ax.plot(mean_pred, frac_pos, marker="o", color="#0f766e", label="Model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_fairness_and_calibration_from_yaml(
    config_path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    threshold: float | None = None,
    slice_columns: Iterable[str] = DEFAULT_SLICE_COLUMNS,
    n_bins: int = 10,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Fit champion YAML on train; score fairness slices + calibration on test.

    If ``threshold`` is None, the operating threshold saved in the YAML is used
    (falling back to 0.45 only when the YAML has none).
    """
    from .tuning import load_operating_threshold, load_tune_result

    path = Path(config_path) if config_path is not None else DEFAULT_BEST_PARAMS_PATH
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)
    payload = load_tune_result(path)
    if threshold is None:
        saved = load_operating_threshold(path)
        threshold = saved if saved is not None else DEFAULT_OPERATING_THRESHOLD
    pipeline = fit_tuned_advanced_pipeline(
        str(payload["model_name"]),
        dict(payload["best_params"]),
        split,
        random_state=random_state,
    )
    proba = pipeline.predict_proba(split.X_test)[:, 1]
    slices = slice_metrics_table(
        split.X_test,
        split.y_test,
        proba,
        slice_columns=slice_columns,
        threshold=threshold,
    )
    reliability, brier = calibration_reliability_table(
        split.y_test, proba, n_bins=n_bins
    )
    at_threshold = metrics_at_threshold(split.y_test, proba, threshold)
    return {
        "model_name": str(payload["model_name"]),
        "tuner": str(payload.get("tuner", "")),
        "config_path": path,
        "threshold": float(threshold),
        "test_metrics_at_threshold": at_threshold,
        "slices": slices,
        "reliability": reliability,
        "brier_score": brier,
        "y_test": split.y_test,
        "proba": proba,
    }


DEFAULT_SLICE_REPORT = PROJECT_ROOT / "reports" / "fairness_slices.csv"
DEFAULT_CALIBRATION_REPORT = PROJECT_ROOT / "reports" / "calibration_reliability.csv"
DEFAULT_CALIBRATION_FIGURE = DEFAULT_FIGURES_DIR / "calibration_curve_champion.png"
