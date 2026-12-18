from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
)

from .data import PROJECT_ROOT
from .models import (
    ADVANCED_MODEL_NAMES,
    PipelineLike,
    build_advanced_pipelines,
    build_baseline_pipelines,
    fit_baseline_models,
    load_split_for_training,
)
from .split import RANDOM_STATE, TrainTestSplit

PHASE0_RF_F1_AT_RISK = 0.511

N_CV_SPLITS = 5
DEFAULT_BEST_PARAMS_PATH = (
    PROJECT_ROOT / "configs" / "best_params_random_forest_grid.yaml"
)
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_THRESHOLD_GRID = tuple(round(t, 2) for t in np.linspace(0.05, 0.95, 19))
# Finer grid (0.01 steps) for catch-target selection, so cut-offs like 0.36 can be found.
FINE_THRESHOLD_GRID = tuple(round(float(t), 2) for t in np.arange(0.01, 0.991, 0.01))
DEFAULT_CV_SCORING = {
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
    "pr_auc": make_scorer(average_precision_score, response_method="predict_proba"),
}

def make_stratified_kfold(
    *,
    n_splits: int = N_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

def cross_validate_pipeline(
    pipeline: Any,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    cv: StratifiedKFold | None = None,
    scoring: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cv = cv or make_stratified_kfold()
    scoring = scoring or DEFAULT_CV_SCORING
    return cross_validate(
        clone(pipeline),
        features,
        target,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=None,
    )

def summarize_cv_scores(cv_results: dict[str, Any]) -> dict[str, float]:
    return {
        metric.removeprefix("test_"): float(values.mean())
        for metric, values in cv_results.items()
        if metric.startswith("test_")
    }

def cross_validate_baseline_models(
    features: pd.DataFrame | None = None,
    target: pd.Series | None = None,
    *,
    use_holdout_train_only: bool = True,
    use_smote: bool = False,
    random_state: int = RANDOM_STATE,
    n_splits: int = N_CV_SPLITS,
    scoring: dict[str, Any] | None = None,
    smote_k_neighbors: int = 5,
) -> pd.DataFrame:
    if features is None or target is None:
        if features is not None or target is not None:
            raise ValueError("Pass both features and target, or neither.")
        loaded_features, loaded_target, split = load_split_for_training(
            random_state=random_state
        )
        if use_holdout_train_only:
            features, target = split.X_train, split.y_train
        else:
            features, target = loaded_features, loaded_target

    cv = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    pipelines = build_baseline_pipelines(
        features,
        random_state=random_state,
        use_smote=use_smote,
        smote_k_neighbors=smote_k_neighbors,
    )

    rows: list[dict[str, float | str]] = []
    for name, pipeline in pipelines.items():
        cv_results = cross_validate_pipeline(
            pipeline,
            features,
            target,
            cv=cv,
            scoring=scoring,
        )
        summary = summarize_cv_scores(cv_results)
        rows.append(
            {
                "model": name,
                "imbalance": "smote" if use_smote else "class_weight",
                **summary,
            }
        )

    return pd.DataFrame(rows).set_index("model")

def compute_classification_metrics(
    y_true: pd.Series,
    y_pred,
    y_proba,
) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }

def evaluate_holdout_models(
    split: TrainTestSplit | None = None,
    *,
    use_smote: bool = False,
    random_state: int = RANDOM_STATE,
    smote_k_neighbors: int = 5,
) -> pd.DataFrame:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    fitted = fit_baseline_models(
        split,
        random_state=random_state,
        use_smote=use_smote,
        smote_k_neighbors=smote_k_neighbors,
    )

    rows: list[dict[str, float | str]] = []
    for name, pipeline in fitted.items():
        predictions = pipeline.predict(split.X_test)
        probabilities = pipeline.predict_proba(split.X_test)[:, 1]
        metrics = compute_classification_metrics(split.y_test, predictions, probabilities)
        rows.append(
            {
                "model": name,
                "imbalance": "smote" if use_smote else "class_weight",
                **metrics,
            }
        )
    return pd.DataFrame(rows).set_index("model")

def add_phase0_comparison(
    results: pd.DataFrame,
    *,
    baseline_f1: float = PHASE0_RF_F1_AT_RISK,
) -> pd.DataFrame:
    compared = results.copy()
    compared["phase0_rf_f1"] = baseline_f1
    compared["f1_minus_phase0"] = compared["f1"] - baseline_f1
    compared["beats_phase0_f1"] = compared["f1"] > baseline_f1
    return compared

def run_baseline_experiment(
    *,
    include_smote: bool = True,
    n_splits: int = N_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame]:
    _, _, split = load_split_for_training(random_state=random_state)
    tables: dict[str, pd.DataFrame] = {}

    cv_weight = cross_validate_baseline_models(
        split.X_train,
        split.y_train,
        use_smote=False,
        n_splits=n_splits,
        random_state=random_state,
    )
    holdout_weight = evaluate_holdout_models(
        split,
        use_smote=False,
        random_state=random_state,
    )
    tables["cv_class_weight"] = add_phase0_comparison(cv_weight)
    tables["holdout_class_weight"] = add_phase0_comparison(holdout_weight)

    if include_smote:
        cv_smote = cross_validate_baseline_models(
            split.X_train,
            split.y_train,
            use_smote=True,
            n_splits=n_splits,
            random_state=random_state,
        )
        holdout_smote = evaluate_holdout_models(
            split,
            use_smote=True,
            random_state=random_state,
        )
        tables["cv_smote"] = add_phase0_comparison(cv_smote)
        tables["holdout_smote"] = add_phase0_comparison(holdout_smote)

    return tables

def fit_tuned_advanced_pipeline(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
) -> PipelineLike:
    if model_name not in ADVANCED_MODEL_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Expected one of {ADVANCED_MODEL_NAMES}."
        )
    if not isinstance(best_params, dict) or not best_params:
        raise ValueError("best_params must be a non-empty mapping.")

    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipelines = build_advanced_pipelines(
        split.X_train,
        split.y_train,
        random_state=random_state,
    )
    pipeline = pipelines[model_name].set_params(**best_params)
    pipeline.fit(split.X_train, split.y_train)
    return pipeline

def evaluate_tuned_holdout(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    tuner: str | None = None,
    tuning_score: float | None = None,
    tuning_scoring: str | None = None,
) -> pd.DataFrame:
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipeline = fit_tuned_advanced_pipeline(
        model_name,
        best_params,
        split,
        random_state=random_state,
    )
    predictions = pipeline.predict(split.X_test)
    probabilities = pipeline.predict_proba(split.X_test)[:, 1]
    metrics = compute_classification_metrics(split.y_test, predictions, probabilities)

    row: dict[str, Any] = {
        "model": model_name,
        "tuner": tuner if tuner is not None else "",
        "tuning_scoring": tuning_scoring if tuning_scoring is not None else "",
        "tuning_best_score": (
            float(tuning_score) if tuning_score is not None else float("nan")
        ),
        **metrics,
    }
    results = pd.DataFrame([row]).set_index("model")
    return add_phase0_comparison(results)

def evaluate_final_holdout_from_yaml(
    path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    from .tuning import load_tune_result

    config_path = Path(path) if path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(config_path)
    return evaluate_tuned_holdout(
        str(payload["model_name"]),
        dict(payload["best_params"]),
        split,
        random_state=random_state,
        tuner=str(payload.get("tuner", "")),
        tuning_score=(
            float(payload["best_score"]) if "best_score" in payload else None
        ),
        tuning_scoring=str(payload.get("scoring", "")),
    )

def compute_threshold_curve(
    y_true: pd.Series,
    y_proba,
    *,
    thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(y_proba, dtype=float)
    if y.ndim != 1 or proba.ndim != 1:
        raise ValueError("y_true and y_proba must be 1-d.")
    if len(y) != len(proba):
        raise ValueError("y_true and y_proba must have the same length.")

    grid = (
        DEFAULT_THRESHOLD_GRID
        if thresholds is None
        else tuple(float(t) for t in thresholds)
    )
    n_neg = int((y == 0).sum())
    rows: list[dict[str, float | int]] = []
    for threshold in grid:
        pred = (proba >= threshold).astype(int)
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "predicted_positive_rate": float(pred.mean()),
                "false_positives": fp,
                "false_positive_rate": float(fp / n_neg) if n_neg else 0.0,
                "true_negatives": tn,
            }
        )
    return pd.DataFrame(rows)

def select_operating_threshold(
    curve: pd.DataFrame,
    *,
    objective: str = "f1",
) -> dict[str, float | int]:
    if curve.empty:
        raise ValueError("threshold curve is empty.")
    if objective not in curve.columns:
        raise KeyError(f"objective '{objective}' not in curve columns {list(curve.columns)}")

    ranked = curve.sort_values(
        [objective, "threshold"],
        ascending=[False, True],
        kind="mergesort",
    )
    best = ranked.iloc[0]
    return {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "false_positives": int(best["false_positives"]),
        "false_positive_rate": float(best["false_positive_rate"]),
        "predicted_positive_rate": float(best["predicted_positive_rate"]),
        "objective": objective,
        "objective_value": float(best[objective]),
    }

def select_threshold_for_catch_target(
    curve: pd.DataFrame,
    target: float,
    *,
    n_positive: int,
) -> dict[str, float | int | str]:
    """
    Pick the cut-off that catches at least ``target`` share of at-risk students.

    Among cut-offs that reach the target, take the highest one, because a higher
    cut-off flags fewer students for the same catch rate.
    """
    if not 0.0 < target <= 1.0:
        raise ValueError("catch target must be in (0, 1].")
    if n_positive <= 0:
        raise ValueError("n_positive must be positive.")
    reaching = curve[curve["recall"] >= target - 1e-9]
    if reaching.empty:
        raise ValueError(f"No threshold on the grid reaches a catch rate of {target}.")
    best = reaching.sort_values(
        ["threshold"], ascending=False, kind="mergesort"
    ).iloc[0]
    caught_count = int(round(float(best["recall"]) * n_positive))
    fp = int(best["false_positives"])
    return {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
        "caught": caught_count,
        "false_positives": fp,
        "false_alarms_per_catch": float(fp / caught_count) if caught_count else float("nan"),
        "false_positive_rate": float(best["false_positive_rate"]),
        "predicted_positive_rate": float(best["predicted_positive_rate"]),
        "objective": f"catch_target_{target:.2f}",
        "objective_value": float(best["recall"]),
    }


def metrics_at_threshold(
    y_true: pd.Series,
    y_proba,
    threshold: float,
) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(y_proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    n_neg = int((y == 0).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    base = compute_classification_metrics(y_true, pred, proba)
    base["threshold"] = float(threshold)
    base["false_positives"] = float(fp)
    base["false_positive_rate"] = float(fp / n_neg) if n_neg else 0.0
    base["predicted_positive_rate"] = float(pred.mean())
    return base

def out_of_fold_train_proba(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    n_splits: int = N_CV_SPLITS,
) -> np.ndarray:
    """
    Honest probabilities for every training student.

    Each training student is scored by a model that was NOT trained on that
    student: the training set is split into ``n_splits`` folds, a model is
    trained on the other folds and scores the held-out fold, and this repeats
    until every student has been scored once. The outer test set is never used.
    """
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    pipeline = build_advanced_pipelines(
        split.X_train,
        split.y_train,
        random_state=random_state,
    )[model_name].set_params(**best_params)
    cv = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    proba = cross_val_predict(
        pipeline,
        split.X_train,
        split.y_train,
        cv=cv,
        method="predict_proba",
    )
    return np.asarray(proba[:, 1], dtype=float)


def analyze_thresholds_for_tuned_model(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
    objective: str = "f1",
    tuner: str | None = None,
    catch_target: float | None = None,
) -> dict[str, Any]:
    """
    Pick the cut-off on out-of-fold training predictions, then score the test set once.

    The cut-off is chosen from ``train_curve``, which uses out-of-fold probabilities
    (each training student scored by a model that did not see them). If
    ``catch_target`` is given, the cut-off is the highest one that catches at least
    that share of at-risk training students; otherwise ``objective`` is maximized.
    The in-sample curve is kept as ``train_in_sample_curve`` for comparison only.
    """

    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)
    if catch_target is not None and thresholds is None:
        thresholds = FINE_THRESHOLD_GRID

    pipeline = fit_tuned_advanced_pipeline(
        model_name,
        best_params,
        split,
        random_state=random_state,
    )
    in_sample_proba = pipeline.predict_proba(split.X_train)[:, 1]
    oof_train_proba = out_of_fold_train_proba(
        model_name,
        best_params,
        split,
        random_state=random_state,
    )
    test_proba = pipeline.predict_proba(split.X_test)[:, 1]

    train_curve = compute_threshold_curve(
        split.y_train, oof_train_proba, thresholds=thresholds
    )
    train_in_sample_curve = compute_threshold_curve(
        split.y_train, in_sample_proba, thresholds=thresholds
    )
    test_curve = compute_threshold_curve(
        split.y_test, test_proba, thresholds=thresholds
    )
    if catch_target is not None:
        selection = select_threshold_for_catch_target(
            train_curve,
            catch_target,
            n_positive=int(split.y_train.sum()),
        )
    else:
        selection = select_operating_threshold(train_curve, objective=objective)
    selected_threshold = float(selection["threshold"])

    test_at_selected = metrics_at_threshold(
        split.y_test, test_proba, selected_threshold
    )
    default_at_half = metrics_at_threshold(split.y_test, test_proba, 0.5)

    comparison = pd.DataFrame(
        [
            {
                "model": model_name,
                "tuner": tuner if tuner is not None else "",
                "selection_split": "train_out_of_fold",
                "selection_objective": str(selection["objective"]),
                **test_at_selected,
            }
        ]
    ).set_index("model")
    comparison = add_phase0_comparison(comparison)

    return {
        "model_name": model_name,
        "tuner": tuner if tuner is not None else "",
        "train_curve": train_curve,
        "train_in_sample_curve": train_in_sample_curve,
        "test_curve": test_curve,
        "selection": selection,
        "test_at_selected": test_at_selected,
        "test_at_0_5": default_at_half,
        "comparison": comparison,
    }

def analyze_thresholds_from_yaml(
    path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    thresholds: tuple[float, ...] | list[float] | np.ndarray | None = None,
    objective: str = "f1",
    catch_target: float | None = None,
) -> dict[str, Any]:
    from .tuning import load_tune_result

    config_path = Path(path) if path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(config_path)
    return analyze_thresholds_for_tuned_model(
        str(payload["model_name"]),
        dict(payload["best_params"]),
        split,
        random_state=random_state,
        thresholds=thresholds,
        objective=objective,
        tuner=str(payload.get("tuner", "")),
        catch_target=catch_target,
    )


def _ensure_figures_dir(figures_dir: Path) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


def plot_confusion_matrix_figure(
    y_true: pd.Series,
    y_pred,
    *,
    output_path: Path,
    title: str = "Confusion matrix (outer test)",
    labels: tuple[str, str] = ("Not at risk", "At risk"),
) -> Path:
    """Write a confusion-matrix PNG for binary holdout predictions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(labels))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title)
    fig.tight_layout()
    _ensure_figures_dir(output_path.parent)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_learning_curve_figure(
    pipeline: PipelineLike,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    output_path: Path,
    scoring: str = "f1",
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    title: str = "Learning curve (train holdout CV)",
) -> Path:
    """
    Learning curve on the **train holdout only** (stratified CV).

    Uses an unfitted clone so the outer test set is never touched.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cv = make_stratified_kfold(n_splits=n_splits, random_state=random_state)
    scorer = (
        make_scorer(f1_score, zero_division=0)
        if scoring == "f1"
        else make_scorer(average_precision_score, response_method="predict_proba")
    )
    train_sizes, train_scores, valid_scores = learning_curve(
        clone(pipeline),
        features,
        target,
        cv=cv,
        scoring=scorer,
        train_sizes=np.linspace(0.3, 1.0, 5),
        n_jobs=None,
        shuffle=True,
        random_state=random_state,
    )
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    valid_mean = valid_scores.mean(axis=1)
    valid_std = valid_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
        color="#4C78A8",
    )
    ax.fill_between(
        train_sizes,
        valid_mean - valid_std,
        valid_mean + valid_std,
        alpha=0.15,
        color="#F58518",
    )
    ax.plot(train_sizes, train_mean, "o-", color="#4C78A8", label="Train")
    ax.plot(train_sizes, valid_mean, "o-", color="#F58518", label="CV validation")
    ax.set_xlabel("Training examples")
    ax.set_ylabel(scoring)
    ax.set_title(title)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best")
    fig.tight_layout()
    _ensure_figures_dir(output_path.parent)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_threshold_fp_figure(
    curve: pd.DataFrame,
    *,
    output_path: Path,
    title: str = "Threshold sweep — false positives vs cut-off",
    selected_threshold: float | None = None,
) -> Path:
    """Plot false positives (and F1) against decision threshold."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(
        curve["threshold"],
        curve["false_positives"],
        "o-",
        color="#E45756",
        label="False positives",
    )
    ax1.set_xlabel("Decision threshold")
    ax1.set_ylabel("False positives", color="#E45756")
    ax1.tick_params(axis="y", labelcolor="#E45756")

    ax2 = ax1.twinx()
    ax2.plot(curve["threshold"], curve["f1"], "s--", color="#4C78A8", label="F1")
    ax2.set_ylabel("F1", color="#4C78A8")
    ax2.tick_params(axis="y", labelcolor="#4C78A8")
    ax2.set_ylim(0.0, 1.05)

    if selected_threshold is not None:
        ax1.axvline(
            selected_threshold,
            color="#54A24B",
            linestyle=":",
            label=f"Selected ({selected_threshold:.2f})",
        )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    ax1.set_title(title)
    fig.tight_layout()
    _ensure_figures_dir(output_path.parent)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_final_evaluation_figures(
    model_name: str,
    best_params: dict[str, Any],
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    figures_dir: Path | str | None = None,
    tuner: str | None = None,
    threshold: float = 0.5,
    learning_scoring: str = "f1",
    n_splits: int = 3,
) -> dict[str, Path]:
    """
    Confusion matrix (outer test) + learning curve (train CV) for the tuned model.
    """
    if split is None:
        _, _, split = load_split_for_training(random_state=random_state)

    fig_dir = _ensure_figures_dir(
        Path(figures_dir) if figures_dir is not None else DEFAULT_FIGURES_DIR
    )
    label = f"{model_name}" + (f"_{tuner}" if tuner else "")

    # Unfitted pipeline for learning curves (train holdout only).
    unfitted = build_advanced_pipelines(
        split.X_train,
        split.y_train,
        random_state=random_state,
    )[model_name].set_params(**best_params)
    learning_path = plot_learning_curve_figure(
        unfitted,
        split.X_train,
        split.y_train,
        output_path=fig_dir / f"learning_curve_{label}.png",
        scoring=learning_scoring,
        n_splits=n_splits,
        random_state=random_state,
        title=f"Learning curve ({learning_scoring}) — {model_name}",
    )

    fitted = fit_tuned_advanced_pipeline(
        model_name,
        best_params,
        split,
        random_state=random_state,
    )
    proba = fitted.predict_proba(split.X_test)[:, 1]
    preds = (proba >= threshold).astype(int)
    cm_path = plot_confusion_matrix_figure(
        split.y_test,
        preds,
        output_path=fig_dir / f"confusion_matrix_{label}.png",
        title=f"Confusion matrix @ {threshold:.2f} — {model_name} (outer test)",
    )
    return {
        "confusion_matrix": cm_path,
        "learning_curve": learning_path,
    }


def save_final_evaluation_figures_from_yaml(
    path: Path | str | None = None,
    split: TrainTestSplit | None = None,
    *,
    random_state: int = RANDOM_STATE,
    figures_dir: Path | str | None = None,
    threshold: float = 0.5,
    learning_scoring: str = "f1",
    n_splits: int = 3,
    include_threshold_fp_plot: bool = True,
) -> dict[str, Path]:
    """Load best-params YAML and write evaluation figures under reports/figures/."""
    from .tuning import load_tune_result

    config_path = Path(path) if path is not None else DEFAULT_BEST_PARAMS_PATH
    payload = load_tune_result(config_path)
    model_name = str(payload["model_name"])
    best_params = dict(payload["best_params"])
    tuner = str(payload.get("tuner", ""))

    paths = save_final_evaluation_figures(
        model_name,
        best_params,
        split,
        random_state=random_state,
        figures_dir=figures_dir,
        tuner=tuner,
        threshold=threshold,
        learning_scoring=learning_scoring,
        n_splits=n_splits,
    )

    if include_threshold_fp_plot:
        analysis = analyze_thresholds_for_tuned_model(
            model_name,
            best_params,
            split,
            random_state=random_state,
            tuner=tuner,
        )
        fig_dir = _ensure_figures_dir(
            Path(figures_dir) if figures_dir is not None else DEFAULT_FIGURES_DIR
        )
        label = f"{model_name}" + (f"_{tuner}" if tuner else "")
        paths["threshold_fp"] = plot_threshold_fp_figure(
            analysis["train_curve"],
            output_path=fig_dir / f"threshold_fp_tradeoff_{label}.png",
            title=f"Out-of-fold train threshold sweep — FP vs cut-off ({model_name})",
            selected_threshold=float(analysis["selection"]["threshold"]),
        )
    return paths
