from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import DEFAULT_BEST_PARAMS_PATH, PHASE0_RF_F1_AT_RISK
from student_risk.tracking import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_MODEL_ALIAS,
    DEFAULT_REGISTERED_MODEL_NAME,
    DEFAULT_TRACKING_URI,
    train_log_and_register_from_yaml,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Final holdout evaluation with official MLflow tracking, artifact "
            "logging, and Model Registry registration."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BEST_PARAMS_PATH,
        help=f"Best-params YAML (default: {DEFAULT_BEST_PARAMS_PATH.name}).",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=DEFAULT_TRACKING_URI,
        help="MLflow tracking URI (default: local mlruns/).",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_EXPERIMENT_NAME,
        help=f"Experiment name (default: {DEFAULT_EXPERIMENT_NAME}).",
    )
    parser.add_argument(
        "--registered-model",
        type=str,
        default=DEFAULT_REGISTERED_MODEL_NAME,
        help=f"Registry model name (default: {DEFAULT_REGISTERED_MODEL_NAME}).",
    )
    parser.add_argument(
        "--alias",
        type=str,
        default=DEFAULT_MODEL_ALIAS,
        help=f"Registry alias (default: {DEFAULT_MODEL_ALIAS}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold tag for the logged run (default: 0.5).",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Skip Model Registry registration.",
    )
    args = parser.parse_args()

    config_path = args.config
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()

    print(f"Config: {config_path.relative_to(PROJECT_ROOT)}")
    print(f"Tracking URI: {args.tracking_uri}")
    print(f"Phase 0 RF F1 baseline: {PHASE0_RF_F1_AT_RISK}")

    result = train_log_and_register_from_yaml(
        config_path,
        threshold=args.threshold,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        registered_model_name=args.registered_model,
        alias=args.alias,
        register=not args.no_register,
    )

    metrics = result["metrics"]
    print()
    print("=" * 72)
    print("Logged final-holdout metrics")
    print("=" * 72)
    for key in ("precision", "recall", "f1", "roc_auc", "pr_auc", "f1_minus_phase0"):
        if key in metrics:
            print(f"  {key}: {float(metrics[key]):.4f}")
    print(f"run_id: {result['run_id']}")
    print(f"artifacts: {len(result['artifacts'])} files/dirs logged")
    if result["registry"]:
        reg = result["registry"]
        print(
            f"registry: {reg['name']} v{reg['version']} "
            f"alias={reg['alias']} ({reg['model_uri']})"
        )
    else:
        print("registry: skipped")
    print()
    print("Browse locally with: mlflow ui --backend-store-uri mlruns")


if __name__ == "__main__":
    main()
