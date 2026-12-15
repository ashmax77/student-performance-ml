from __future__ import annotations
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import PHASE0_RF_F1_AT_RISK, run_baseline_experiment

REPORTS_DIR = PROJECT_ROOT / "reports"

def _print_table(title: str, frame) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)
    print(frame.round(3).to_string())

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baseline CV/holdout metrics vs Phase 0 Random Forest F1."
    )
    parser.add_argument(
        "--no-smote",
        action="store_true",
        help="Skip SMOTE imbalance variants.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Stratified K-Fold splits for CV on the train holdout (default: 5).",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Write comparison tables under reports/.",
    )
    args = parser.parse_args()

    tables = run_baseline_experiment(
        include_smote=not args.no_smote,
        n_splits=args.n_splits,
    )

    print(f"Phase 0 Random Forest at-risk F1 baseline: {PHASE0_RF_F1_AT_RISK}")
    print("Positive deltas (f1_minus_phase0 > 0) beat the documented Phase 0 holdout F1.")
    print("CV metrics are means on the outer train holdout; holdout metrics use the untouched test set.")

    title_map = {
        "cv_class_weight": "CV (train holdout) — class_weight balanced",
        "holdout_class_weight": "Holdout test — class_weight balanced",
        "cv_smote": "CV (train holdout) — SMOTE (imblearn, fold-train only)",
        "holdout_smote": "Holdout test — SMOTE (fit on train only)",
    }
    for key, frame in tables.items():
        _print_table(title_map.get(key, key), frame)

    if args.save_csv:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        for key, frame in tables.items():
            path = REPORTS_DIR / f"baseline_{key}.csv"
            frame.to_csv(path)
            print(f"Wrote {path.relative_to(PROJECT_ROOT)}")

if __name__ == "__main__":
    main()
