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
    analyze_thresholds_from_yaml,
)
from student_risk.tuning import write_operating_threshold

REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Leak-safe threshold analysis: select operating threshold on "
            "out-of-fold train probabilities, report outer-test metrics vs Phase 0 RF F1."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BEST_PARAMS_PATH,
        help=f"Best-params YAML path (default: {DEFAULT_BEST_PARAMS_PATH.name}).",
    )
    parser.add_argument(
        "--objective",
        choices=("f1", "precision", "recall"),
        default="f1",
        help="Train-curve objective for threshold selection (default: f1).",
    )
    parser.add_argument(
        "--catch-target",
        type=float,
        default=None,
        help=(
            "Pick the highest cut-off that catches at least this share of at-risk "
            "training students (e.g. 0.70). Overrides --objective."
        ),
    )
    parser.add_argument(
        "--save-threshold",
        action="store_true",
        help="Write the selected threshold into the champion YAML (needs --catch-target).",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Write threshold curves and selected operating point under reports/.",
    )
    args = parser.parse_args()
    if args.save_threshold and args.catch_target is None:
        parser.error("--save-threshold needs --catch-target so the saved value has a stated rule.")

    config_path = args.config
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()

    print(f"Config: {config_path.relative_to(PROJECT_ROOT)}")
    if args.catch_target is not None:
        print(
            f"Selection rule: highest cut-off catching >= {args.catch_target:.0%} of "
            "at-risk students (out-of-fold train predictions only)"
        )
    else:
        print(
            f"Selection objective: {args.objective} "
            "(chosen on out-of-fold train predictions only)"
        )
    print(f"Phase 0 Random Forest at-risk F1 baseline: {PHASE0_RF_F1_AT_RISK}")

    result = analyze_thresholds_from_yaml(
        config_path,
        objective=args.objective,
        catch_target=args.catch_target,
    )
    selection = result["selection"]
    comparison = result["comparison"]
    test_at_half = result["test_at_0_5"]

    print()
    print("=" * 72)
    print("Train-selected operating threshold")
    print("=" * 72)
    print(
        f"threshold={selection['threshold']:.2f}  "
        f"train_{selection['objective']}={float(selection['objective_value']):.4f}  "
        f"train_f1={float(selection['f1']):.4f}  "
        f"train_fp={int(selection['false_positives'])}  "
        f"train_fpr={float(selection['false_positive_rate']):.4f}"
    )
    if args.catch_target is not None:
        print(
            f"train_caught={int(selection['caught'])}  "
            f"false_alarms_per_catch={float(selection['false_alarms_per_catch']):.2f}  "
            f"predicted_positive_rate={float(selection['predicted_positive_rate']):.3f}"
        )
        if args.save_threshold:
            write_operating_threshold(config_path, float(selection["threshold"]))
            print(f"Saved operating_threshold={selection['threshold']:.2f} to {config_path.name}")

    print()
    print("=" * 72)
    print("Outer test at selected threshold vs default 0.50")
    print("=" * 72)
    print(comparison.round(4).to_string())
    print()
    print(
        f"Test @0.50: f1={float(test_at_half['f1']):.4f}  "
        f"precision={float(test_at_half['precision']):.4f}  "
        f"recall={float(test_at_half['recall']):.4f}  "
        f"fp={int(test_at_half['false_positives'])}"
    )

    row = comparison.iloc[0]
    delta = float(row["f1_minus_phase0"])
    verdict = "beats" if bool(row["beats_phase0_f1"]) else "does not beat"
    print()
    print(
        f"Test F1@selected={float(row['f1']):.4f} {verdict} Phase 0 "
        f"({PHASE0_RF_F1_AT_RISK}); delta={delta:+.4f}."
    )

    if args.save_csv:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        paths = {
            "threshold_curve_train.csv": result["train_curve"],
            "threshold_curve_test.csv": result["test_curve"],
            "threshold_selected.csv": comparison,
        }
        for name, frame in paths.items():
            path = REPORTS_DIR / name
            frame.to_csv(path, index=(name == "threshold_selected.csv"))
            print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
