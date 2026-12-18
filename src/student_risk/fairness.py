"""Slice metrics and calibration helpers for the champion pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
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
DEFAULT_N_BOOTSTRAP = 1000
# Slices below these sizes are flagged unstable in the fairness report.
MIN_STABLE_SLICE_N = 30
MIN_STABLE_SLICE_POSITIVES = 10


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


def bootstrap_f1_pr_auc_ci(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    *,
    threshold: float,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    confidence: float = 0.95,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """
    Percentile bootstrap confidence intervals for F1 (at ``threshold``) and PR-AUC.

    Students are resampled with replacement ``n_boot`` times. A resample with no
    at-risk students has no PR-AUC, so it is skipped for PR-AUC; if fewer than half
    the resamples are usable the PR-AUC bounds are NaN. F1 is 0 for a resample with
    no true or predicted at-risk students.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    labels, proba = _validate_binary_proba_inputs(y_true, y_proba)
    labels = labels.astype(int)
    n = labels.shape[0]
    nan_out = {
        "f1_ci_low": float("nan"),
        "f1_ci_high": float("nan"),
        "pr_auc": float("nan"),
        "pr_auc_ci_low": float("nan"),
        "pr_auc_ci_high": float("nan"),
    }
    if n == 0:
        return nan_out
    preds = (proba >= float(threshold)).astype(int)
    rng = np.random.default_rng(random_state)
    f1s: list[float] = []
    aucs: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yt, yp, pb = labels[idx], preds[idx], proba[idx]
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
        if yt.sum() > 0:
            aucs.append(float(average_precision_score(yt, pb)))
    tail = (1.0 - confidence) / 2.0 * 100.0
    out = dict(nan_out)
    if f1s:
        out["f1_ci_low"], out["f1_ci_high"] = (
            float(v) for v in np.percentile(f1s, [tail, 100.0 - tail])
        )
    if labels.sum() > 0:
        out["pr_auc"] = float(average_precision_score(labels, proba))
    if len(aucs) >= max(10, int(0.5 * n_boot)):
        out["pr_auc_ci_low"], out["pr_auc_ci_high"] = (
            float(v) for v in np.percentile(aucs, [tail, 100.0 - tail])
        )
    return out


def slice_metrics_table(
    features: pd.DataFrame,
    y_true: pd.Series,
    y_proba: np.ndarray,
    *,
    slice_columns: Iterable[str] = DEFAULT_SLICE_COLUMNS,
    threshold: float = DEFAULT_OPERATING_THRESHOLD,
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    min_n: int = MIN_STABLE_SLICE_N,
    min_positives: int = MIN_STABLE_SLICE_POSITIVES,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Per-group precision/recall/F1 at a fixed operating threshold, with bootstrap CIs.

    Adds 95% bootstrap intervals for F1 and PR-AUC, ``n_positive``, and a
    ``stable`` flag. A slice is unstable (``stable=False``, ``stability_note`` set)
    when it has fewer than ``min_n`` students or fewer than ``min_positives``
    at-risk students; read its metrics as anecdotes, not findings.
    """
    feat = features.reset_index(drop=True)
    target = y_true.reset_index(drop=True)
    proba = np.asarray(y_proba, dtype=float)
    y_pred = (proba >= float(threshold)).astype(int)

    def _row(column: str, value: str, idx: np.ndarray) -> dict[str, Any]:
        group_y = target.iloc[idx]
        metrics = _binary_metrics(group_y, y_pred[idx], proba[idx])
        ci = bootstrap_f1_pr_auc_ci(
            group_y.to_numpy(),
            proba[idx],
            threshold=threshold,
            n_boot=n_boot,
            random_state=random_state,
        )
        n_positive = int(group_y.sum())
        reasons = []
        if metrics["n"] < min_n:
            reasons.append(f"n={metrics['n']} < {min_n}")
        if n_positive < min_positives:
            reasons.append(f"at-risk={n_positive} < {min_positives}")
        return {
            "slice_column": column,
            "slice_value": value,
            "threshold": float(threshold),
            **metrics,
            "n_positive": n_positive,
            **ci,
            "stable": not reasons,
            "stability_note": "; ".join(reasons) if reasons else "ok",
        }

    rows: list[dict[str, Any]] = [_row("overall", "all", np.arange(len(target)))]
    for column in slice_columns:
        if column not in feat.columns:
            raise KeyError(f"Slice column missing from features: {column}")
        for value, group in feat.groupby(column, dropna=False):
            rows.append(_row(column, str(value), group.index.to_numpy()))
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


def plot_slice_ci_figure(
    slices: pd.DataFrame,
    *,
    output_path: Path,
    title: str = "F1 by slice with 95% bootstrap interval (outer test)",
) -> Path:
    """Forest plot: F1 per slice with its bootstrap interval; unstable slices are hollow."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    required = {"slice_column", "slice_value", "n", "f1", "f1_ci_low", "f1_ci_high", "stable"}
    missing = required - set(slices.columns)
    if missing:
        raise ValueError(f"slices table missing columns: {sorted(missing)}")

    table = slices.reset_index(drop=True)
    ys = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(table) + 1.6))
    for y, row in zip(ys, table.itertuples()):
        color = "#0f766e" if row.stable else "#b45309"
        ax.plot([row.f1_ci_low, row.f1_ci_high], [y, y], color=color, linewidth=2)
        ax.plot(
            row.f1,
            y,
            marker="o",
            markersize=8,
            color=color,
            markerfacecolor=color if row.stable else "white",
        )
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [
            f"{r.slice_column}={r.slice_value} (n={int(r.n)})"
            + ("" if r.stable else " unstable")
            for r in table.itertuples()
        ]
    )
    overall = table[table["slice_column"] == "overall"]
    if not overall.empty:
        ax.axvline(float(overall.iloc[0]["f1"]), color="#9aa5b1", linestyle="--", linewidth=1)
    ax.axvline(0.511, color="#6b7280", linestyle=":", linewidth=1)
    ax.text(0.511, ys.max() + 0.7, "Phase 0 RF F1", fontsize=8, ha="center", color="#6b7280")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (dot) with 95% bootstrap interval")
    ax.set_title(title)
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
    n_boot: int = DEFAULT_N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Fit champion YAML on train; score fairness slices + calibration on test.

    If ``threshold`` is None, the operating threshold saved in the YAML is used
    (falling back to 0.45 only when the YAML has none). ``n_boot`` sets the number
    of bootstrap resamples behind the slice confidence intervals.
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
        n_boot=n_boot,
        random_state=random_state,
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
DEFAULT_SLICE_CI_FIGURE = DEFAULT_FIGURES_DIR / "fairness_slice_f1_ci.png"
