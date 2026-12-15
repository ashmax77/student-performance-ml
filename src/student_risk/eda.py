from __future__ import annotations
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .data import PROJECT_ROOT, TARGET_COLUMN, get_features_and_target, prepare_modeling_frame

DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

def _ensure_figures_dir(figures_dir: Path) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir

def plot_target_balance(frame: pd.DataFrame, figures_dir: Path) -> Path:
    counts = frame[TARGET_COLUMN].value_counts().sort_index()
    proportions = frame[TARGET_COLUMN].value_counts(normalize=True).sort_index()
    labels = ["Not at risk (0)", "At risk (1)"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, counts.to_numpy(), color=["#4C78A8", "#F58518"])
    axes[0].set_title("Target counts")
    axes[0].set_ylabel("Students")

    axes[1].bar(labels, proportions.to_numpy(), color=["#4C78A8", "#F58518"])
    axes[1].set_title("Target proportions")
    axes[1].set_ylabel("Share")
    axes[1].set_ylim(0, 1)

    fig.suptitle("At-risk class balance")
    fig.tight_layout()
    output_path = figures_dir / "target_balance.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path

def plot_missingness(frame: pd.DataFrame, figures_dir: Path) -> Path:
    missing = frame.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(missing.index.astype(str), missing.to_numpy(), color="#4C78A8")
    ax.set_title("Missing values by column")
    ax.set_ylabel("Missing count")
    ax.tick_params(axis="x", rotation=90)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    output_path = figures_dir / "missingness.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path

def plot_numeric_correlations(features: pd.DataFrame, target: pd.Series, figures_dir: Path) -> Path:
    numeric = features.select_dtypes(include="number").copy()
    numeric[TARGET_COLUMN] = target.to_numpy()
    corr = numeric.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, ax=ax, cmap="vlag", center=0, annot=False, square=True)
    ax.set_title("Numeric feature correlations (with at_risk)")
    fig.tight_layout()
    output_path = figures_dir / "numeric_correlations.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path

def plot_numeric_outliers(features: pd.DataFrame, figures_dir: Path) -> Path:
    numeric = features.select_dtypes(include="number")
    melted = numeric.melt(var_name="feature", value_name="value")

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(data=melted, x="feature", y="value", ax=ax, color="#4C78A8")
    ax.set_title("Numeric feature distributions (outlier view)")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    output_path = figures_dir / "numeric_outliers.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path

def run_eda(figures_dir: Path | str | None = None) -> list[Path]:
    output_dir = _ensure_figures_dir(Path(figures_dir) if figures_dir else DEFAULT_FIGURES_DIR)
    frame = prepare_modeling_frame()
    features, target = get_features_and_target()

    saved = [
        plot_target_balance(frame, output_dir),
        plot_missingness(frame, output_dir),
        plot_numeric_correlations(features, target, output_dir),
        plot_numeric_outliers(features, output_dir),
    ]
    return saved
