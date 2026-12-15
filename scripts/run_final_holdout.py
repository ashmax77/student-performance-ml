from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import (
    DEFAULT_BEST_PARAMS_PATH,
    PHASE0_RF_F1_AT_RISK,
    evaluate_final_holdout_from_yaml,
    save_final_evaluation_figures_from_yaml,
)

REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Load best-params YAML, refit on the stratified train holdout, "
            "and score the untouched outer test set vs Phase 0 RF F1."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BEST_PARAMS_PATH,
        help=f"Best-params YAML path (default: {DEFAULT_BEST_PARAMS_PATH.name}).",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Write reports/final_holdout_metrics.csv.",
    )
    parser.add_argument(
        "--save-figures",
        action="store_true",
        help=(
            "Write confusion matrix, learning curve, and threshold FP tradeoff "
            "PNGs under reports/figures/."
        ),
    )
    args = parser.parse_args()

    config_path = args.config
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()

    print(f"Config: {config_path.relative_to(PROJECT_ROOT)}")
    print(f"Phase 0 Random Forest at-risk F1 baseline: {PHASE0_RF_F1_AT_RISK}")
    print("Refit on train holdout only; metrics use the outer test set once.")

    results = evaluate_final_holdout_from_yaml(config_path)
    print()
    print("=" * 72)
    print("Final holdout metrics (tuned advanced model)")
    print("=" * 72)
    print(results.round(4).to_string())

    row = results.iloc[0]
    delta = float(row["f1_minus_phase0"])
    verdict = "beats" if bool(row["beats_phase0_f1"]) else "does not beat"
    print()
    print(
        f"Holdout F1={float(row['f1']):.4f} {verdict} Phase 0 "
        f"({PHASE0_RF_F1_AT_RISK}); delta={delta:+.4f}."
    )

    if args.save_csv:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path = REPORTS_DIR / "final_holdout_metrics.csv"
        results.to_csv(path)
        print(f"Wrote {path.relative_to(PROJECT_ROOT)}")

    if args.save_figures:
        paths = save_final_evaluation_figures_from_yaml(config_path)
        for label, path in paths.items():
            print(f"Wrote {label}: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
