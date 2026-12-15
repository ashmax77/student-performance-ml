from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.models import ADVANCED_MODEL_NAMES, load_split_for_training
from student_risk.tuning import (
    TUNER_NAMES,
    compare_tuners,
    save_best_from_comparison,
)

REPORTS_DIR = PROJECT_ROOT / "reports"


def _parse_csv_choices(raw: str, allowed: tuple[str, ...], label: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError(f"{label} list is empty.")
    unknown = [name for name in values if name not in allowed]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown {label}(s) {unknown}. Expected subset of {allowed}."
        )
    return values


def _print_comparison(frame) -> None:
    display = frame.drop(columns=["best_params"], errors="ignore").copy()
    display = display.sort_values("best_score", ascending=False)
    print()
    print("=" * 72)
    print("Hyperparameter search comparison (train holdout CV only)")
    print("=" * 72)
    print(display.round(4).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare tuners on advanced models using the stratified train holdout only. "
            "Never touches the outer test set."
        )
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(ADVANCED_MODEL_NAMES),
        help=f"Comma-separated models (default: all of {ADVANCED_MODEL_NAMES}).",
    )
    parser.add_argument(
        "--tuners",
        type=str,
        default=",".join(TUNER_NAMES),
        help=f"Comma-separated tuners (default: all of {TUNER_NAMES}).",
    )
    parser.add_argument(
        "--scoring",
        choices=("pr_auc", "f1"),
        default="pr_auc",
        help="Inner CV objective (default: pr_auc).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=3,
        help="Stratified K-Fold splits on the train holdout (default: 3).",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=4,
        help="Candidate budget for random / halving_random / bayes (default: 4).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=4,
        help="Optuna trial budget (default: 4).",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Write comparison table under reports/tuner_comparison.csv.",
    )
    parser.add_argument(
        "--save-best",
        action="store_true",
        help="Persist the overall winner to configs/ (and a copy under experiments/).",
    )
    args = parser.parse_args()

    models = _parse_csv_choices(args.models, ADVANCED_MODEL_NAMES, "model")
    tuners = _parse_csv_choices(args.tuners, TUNER_NAMES, "tuner")

    _, _, split = load_split_for_training()
    print(
        f"Tuning on train holdout only "
        f"(n={len(split.X_train)}; outer test n={len(split.X_test)} untouched)."
    )
    print(f"Models={models}  Tuners={tuners}  scoring={args.scoring}")

    comparison = compare_tuners(
        split.X_train,
        split.y_train,
        model_names=models,
        tuners=tuners,
        scoring=args.scoring,
        n_splits=args.n_splits,
        n_iter=args.n_iter,
        n_trials=args.n_trials,
    )
    _print_comparison(comparison)

    winner = comparison.sort_values("best_score", ascending=False).iloc[0]
    print()
    print(
        f"Winner: {winner['model']} + {winner['tuner']} "
        f"({args.scoring}={float(winner['best_score']):.4f})"
    )
    print(f"Best params: {dict(winner['best_params'])}")

    if args.save_csv:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        # Serialize best_params as a string for CSV readability.
        export = comparison.copy()
        export["best_params"] = export["best_params"].map(repr)
        path = REPORTS_DIR / "tuner_comparison.csv"
        export.to_csv(path, index=False)
        print(f"Wrote {path.relative_to(PROJECT_ROOT)}")

    if args.save_best:
        paths = save_best_from_comparison(comparison)
        for label, path in paths.items():
            print(f"Wrote {label}: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
