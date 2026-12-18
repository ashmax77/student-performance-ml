from __future__ import annotations
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .data import PROJECT_ROOT
from .evaluate import (
    DEFAULT_BEST_PARAMS_PATH,
    fit_tuned_advanced_pipeline,
)
from .models import PipelineLike, load_split_for_training
from .split import RANDOM_STATE, TrainTestSplit

DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_SHAP_MAX_SAMPLES = 80
DEFAULT_PERM_N_REPEATS = 10
DEFAULT_TOP_N = 20
DEFAULT_LOCAL_TOP_N = 5

def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def transform_features(
    pipeline: PipelineLike,
    features: pd.DataFrame,
) -> tuple[np.ndarray, list[str]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)
    names = list(preprocessor.get_feature_names_out())
    return transformed, names

def _positive_class_shap_matrix(shap_output: Any) -> np.ndarray:
    if isinstance(shap_output, list):
        matrix = shap_output[1] if len(shap_output) > 1 else shap_output[0]
        return np.asarray(matrix, dtype=float)

    values = getattr(shap_output, "values", shap_output)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        return arr[:, :, -1]
    raise ValueError(f"Unsupported SHAP value shape: {arr.shape}")

def compute_shap_importance(
    pipeline: PipelineLike,
    features: pd.DataFrame,
    *,
    max_samples: int = DEFAULT_SHAP_MAX_SAMPLES,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    import shap

    classifier = pipeline.named_steps["classifier"]
    n = min(int(max_samples), len(features))
    if n <= 0:
        raise ValueError("features must be non-empty for SHAP.")
    sample = features.sample(n=n, random_state=random_state) if len(features) > n else features
    matrix, names = transform_features(pipeline, sample)

    explainer = shap.TreeExplainer(classifier)
    raw = explainer.shap_values(matrix)
    shap_matrix = _positive_class_shap_matrix(raw)
    if shap_matrix.shape[1] != len(names):
        raise ValueError(
            f"SHAP feature dim {shap_matrix.shape[1]} != names {len(names)}"
        )

    mean_abs = np.abs(shap_matrix).mean(axis=0)
    importance = (
        pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    return importance, shap_matrix, names


def build_tree_explainer(pipeline: PipelineLike) -> Any | None:
    """Build a ``shap.TreeExplainer`` for tree classifiers, or ``None`` if unsupported."""
    try:
        import shap

        classifier = pipeline.named_steps["classifier"]
        return shap.TreeExplainer(classifier)
    except Exception:  # noqa: BLE001 - non-tree or missing optional shap
        return None


def explain_local_shap(
    pipeline: PipelineLike,
    features: pd.DataFrame,
    *,
    top_n: int = DEFAULT_LOCAL_TOP_N,
    explainer: Any | None = None,
) -> list[dict[str, Any]]:
    """
    Return the top ``top_n`` signed positive-class SHAP contributions for one student.

    Positive values push P(at_risk=1) up; negative values push it down.
    """
    if len(features) != 1:
        raise ValueError(f"Local explanation expects 1 row, got {len(features)}")
    if int(top_n) < 1:
        raise ValueError("top_n must be >= 1")

    import shap

    matrix, names = transform_features(pipeline, features)
    active_explainer = (
        explainer
        if explainer is not None
        else shap.TreeExplainer(pipeline.named_steps["classifier"])
    )
    raw = active_explainer.shap_values(matrix)
    shap_row = _positive_class_shap_matrix(raw)[0]
    if shap_row.shape[0] != len(names):
        raise ValueError(f"SHAP feature dim {shap_row.shape[0]} != names {len(names)}")

    ranked = sorted(
        (
            (name.split("__", 1)[-1], float(val))
            for name, val in zip(names, shap_row)
        ),
        key=lambda item: (-abs(item[1]), item[0]),
    )[: int(top_n)]

    return [
        {
            "feature": feature,
            "shap_value": round(value, 6),
            "direction": "increases_risk" if value >= 0 else "decreases_risk",
        }
        for feature, value in ranked
    ]

def compute_permutation_importance_table(
    pipeline: PipelineLike,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    n_repeats: int = DEFAULT_PERM_N_REPEATS,
    scoring: str = "average_precision",
    random_state: int = RANDOM_STATE,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    result = permutation_importance(
        pipeline,
        features,
        target,
        n_repeats=n_repeats,
        scoring=scoring,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    frame = pd.DataFrame(
        {
            "feature": list(features.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return frame.sort_values(
        "importance_mean", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

def plot_importance_bars(
    frame: pd.DataFrame,
    *,
    value_col: str,
    title: str,
    output_path: Path,
    top_n: int = DEFAULT_TOP_N,
    xlabel: str | None = None,
) -> Path:
    plot_frame = frame.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.35 * len(plot_frame))))
    ax.barh(plot_frame["feature"], plot_frame[value_col], color="#4C78A8")
    ax.set_xlabel(xlabel or value_col)
    ax.set_title(title)
    fig.tight_layout()
    _ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path

def explain_tuned_model(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    shap_max_samples: int = DEFAULT_SHAP_MAX_SAMPLES,
    perm_n_repeats: int = DEFAULT_PERM_N_REPEATS,
    scoring: str = "average_precision",
    figures_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
    write_outputs: bool = True,
    top_n: int = DEFAULT_TOP_N,
    tuner: str | None = None,
) -> dict[str, Any]:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipeline = fit_tuned_advanced_pipeline(
        model_name,
        best_params,
        split,
        random_state=random_state,
    )

    shap_importance, shap_matrix, shap_feature_names = compute_shap_importance(
        pipeline,
        split.X_test,
        max_samples=shap_max_samples,
        random_state=random_state,
    )
    perm_importance = compute_permutation_importance_table(
        pipeline,
        split.X_test,
        split.y_test,
        n_repeats=perm_n_repeats,
        scoring=scoring,
        random_state=random_state,
    )

    result: dict[str, Any] = {
        "model_name": model_name,
        "tuner": tuner if tuner is not None else "",
        "pipeline": pipeline,
        "shap_importance": shap_importance,
        "permutation_importance": perm_importance,
        "shap_matrix": shap_matrix,
        "shap_feature_names": shap_feature_names,
        "paths": {},
    }

    if write_outputs:
        fig_dir = _ensure_dir(
            Path(figures_dir) if figures_dir is not None else DEFAULT_FIGURES_DIR
        )
        rep_dir = _ensure_dir(
            Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
        )
        label = f"{model_name}" + (f"_{tuner}" if tuner else "")
        shap_csv = rep_dir / f"shap_importance_{label}.csv"
        perm_csv = rep_dir / f"permutation_importance_{label}.csv"
        shap_png = fig_dir / f"shap_importance_{label}.png"
        perm_png = fig_dir / f"permutation_importance_{label}.png"

        shap_importance.to_csv(shap_csv, index=False)
        perm_importance.to_csv(perm_csv, index=False)
        plot_importance_bars(
            shap_importance,
            value_col="mean_abs_shap",
            title=f"SHAP mean |value| — {model_name}",
            output_path=shap_png,
            top_n=top_n,
            xlabel="mean |SHAP|",
        )
        plot_importance_bars(
            perm_importance,
            value_col="importance_mean",
            title=f"Permutation importance ({scoring}) — {model_name}",
            output_path=perm_png,
            top_n=top_n,
            xlabel=f"mean {scoring} drop",
        )
        result["paths"] = {
            "shap_csv": shap_csv,
            "permutation_csv": perm_csv,
            "shap_figure": shap_png,
            "permutation_figure": perm_png,
        }

    return result

def explain_from_yaml(
    path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    from .tuning import load_tune_result

    config_path = Path(path) if path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(config_path)
    return explain_tuned_model(
        str(payload["model_name"]),
        dict(payload["best_params"]),
        split,
        tuner=str(payload.get("tuner", "")),
        **kwargs,
    )
