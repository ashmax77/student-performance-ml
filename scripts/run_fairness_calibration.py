"""Fairness slices + calibration curve for the champion YAML on the outer test set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import DEFAULT_BEST_PARAMS_PATH  # noqa: E402
from student_risk.fairness import (  # noqa: E402
    DEFAULT_CALIBRATION_FIGURE,
    DEFAULT_CALIBRATION_REPORT,
    DEFAULT_SLICE_REPORT,
    evaluate_fairness_and_calibration_from_yaml,
    plot_calibration_figure,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BEST_PARAMS_PATH,
        help=f"Champion YAML (default: {DEFAULT_BEST_PARAMS_PATH.name}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Operating threshold for slice metrics. Default: the threshold saved "
            "in the champion YAML."
        ),
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Write fairness/calibration CSVs under reports/.",
    )
    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Write calibration curve PNG under reports/figures/.",
    )
    args = parser.parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()

    result = evaluate_fairness_and_calibration_from_yaml(
        config_path,
        threshold=args.threshold,
    )
    print(f"Model: {result['model_name']} ({result['tuner']})")
    print(f"Threshold: {result['threshold']:.2f}")
    print(f"Brier score: {result['brier_score']:.4f}")
    print()
    print(result["slices"].round(4).to_string(index=False))

    if args.save_csv:
        DEFAULT_SLICE_REPORT.parent.mkdir(parents=True, exist_ok=True)
        result["slices"].to_csv(DEFAULT_SLICE_REPORT, index=False)
        result["reliability"].to_csv(DEFAULT_CALIBRATION_REPORT, index=False)
        print(f"Wrote {DEFAULT_SLICE_REPORT.relative_to(PROJECT_ROOT)}")
        print(f"Wrote {DEFAULT_CALIBRATION_REPORT.relative_to(PROJECT_ROOT)}")

    if args.save_figures:
        path = plot_calibration_figure(
            result["y_test"],
            result["proba"],
            output_path=DEFAULT_CALIBRATION_FIGURE,
            title=(
                f"Calibration — {result['model_name']} "
                f"(Brier={result['brier_score']:.3f})"
            ),
        )
        print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
