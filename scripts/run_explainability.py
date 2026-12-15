from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import DEFAULT_BEST_PARAMS_PATH
from student_risk.explain import explain_from_yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "SHAP (TreeExplainer) + permutation importance for the tuned "
            "best-params model on the outer test holdout."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BEST_PARAMS_PATH,
        help=f"Best-params YAML path (default: {DEFAULT_BEST_PARAMS_PATH.name}).",
    )
    parser.add_argument(
        "--shap-max-samples",
        type=int,
        default=80,
        help="Max test rows for SHAP (default: 80).",
    )
    parser.add_argument(
        "--perm-n-repeats",
        type=int,
        default=10,
        help="Permutation importance repeats (default: 10).",
    )
    parser.add_argument(
        "--scoring",
        default="average_precision",
        help="Scoring for permutation importance (default: average_precision).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Top features in bar charts (default: 20).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Skip writing CSV/PNG outputs.",
    )
    args = parser.parse_args()

    config_path = args.config
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()

    print(f"Config: {config_path.relative_to(PROJECT_ROOT)}")
    print("Refit on train; explain on outer test holdout.")

    result = explain_from_yaml(
        config_path,
        shap_max_samples=args.shap_max_samples,
        perm_n_repeats=args.perm_n_repeats,
        scoring=args.scoring,
        top_n=args.top_n,
        write_outputs=not args.no_write,
    )

    print()
    print("=" * 72)
    print(f"Top SHAP features — {result['model_name']}")
    print("=" * 72)
    print(result["shap_importance"].head(10).round(5).to_string(index=False))

    print()
    print("=" * 72)
    print(f"Top permutation features — {result['model_name']}")
    print("=" * 72)
    print(result["permutation_importance"].head(10).round(5).to_string(index=False))

    if result["paths"]:
        print()
        for label, path in result["paths"].items():
            print(f"Wrote {label}: {Path(path).relative_to(PROJECT_ROOT)}")

if __name__ == "__main__":
    main()
