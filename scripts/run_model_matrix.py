"""Compare advanced models on the train holdout, then score outer-test thresholds."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import joblib
import pandas as pd

# Mitigate native-thread crashes on some Windows OpenMP builds.
os.environ.setdefault("OMP_NUM_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import (  # noqa: E402
    PHASE0_RF_F1_AT_RISK,
    analyze_thresholds_from_yaml,
    evaluate_final_holdout_from_yaml,
    fit_tuned_advanced_pipeline,
)
from student_risk.models import ADVANCED_MODEL_NAMES, load_split_for_training  # noqa: E402
from student_risk.tuning import (  # noqa: E402
    TuneResult,
    compare_tuners,
    save_tune_result,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_JOBLIB = MODELS_DIR / "student_risk_pipeline.joblib"


def _save_best_per_model(comparison: pd.DataFrame) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for model_name, group in comparison.groupby("model"):
        winner = group.sort_values("best_score", ascending=False).iloc[0]
        result = TuneResult(
            model_name=str(winner["model"]),
            tuner=str(winner["tuner"]),
            best_params=dict(winner["best_params"]),
            best_score=float(winner["best_score"]),
            scoring=str(winner["scoring"]),
            n_candidates=int(winner.get("n_candidates", 0)),
            cv_splits=int(winner.get("cv_splits", 0)),
        )
        paths[str(model_name)] = save_tune_result(result, configs_dir=CONFIGS_DIR)
    return paths


def _threshold_test_f1(config_path: Path) -> dict:
    result = analyze_thresholds_from_yaml(config_path, objective="f1")
    row = dict(result["test_at_selected"])
    row["threshold"] = float(result["selection"]["threshold"])
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--n-trials", type=int, default=12)
    parser.add_argument("--tuners", type=str, default="grid,optuna")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(ADVANCED_MODEL_NAMES),
        help=f"Comma-separated models (default: {ADVANCED_MODEL_NAMES}).",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Write joblib champion when a non-RF model wins selected-threshold F1.",
    )
    parser.add_argument(
        "--skip-failed-models",
        action="store_true",
        default=True,
        help="Continue if a model/tuner pair crashes (default: on).",
    )
    args = parser.parse_args()
    tuners = tuple(t.strip() for t in args.tuners.split(",") if t.strip())
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    unknown = [m for m in models if m not in ADVANCED_MODEL_NAMES]
    if unknown:
        raise SystemExit(f"Unknown models {unknown}; expected subset of {ADVANCED_MODEL_NAMES}")

    _, _, split = load_split_for_training()
    print(
        f"Matrix on train n={len(split.X_train)}; "
        f"outer test n={len(split.X_test)} untouched."
    )
    print(f"Models={models} Tuners={tuners}")

    from student_risk.tuning import tune

    rows: list[dict] = []
    for model_name in models:
        for tuner in tuners:
            try:
                result = tune(
                    tuner,
                    model_name,
                    split.X_train,
                    split.y_train,
                    scoring="pr_auc",
                    n_splits=args.n_splits,
                    n_iter=args.n_iter,
                    n_trials=args.n_trials,
                )
            except Exception as exc:  # noqa: BLE001 — host-native crashes (e.g. LightGBM)
                print(f"SKIP {model_name}+{tuner}: {exc}")
                if not args.skip_failed_models:
                    raise
                continue
            rows.append(
                {
                    "model": result.model_name,
                    "tuner": result.tuner,
                    "scoring": result.scoring,
                    "best_score": result.best_score,
                    "n_candidates": result.n_candidates,
                    "cv_splits": result.cv_splits,
                    "best_params": result.best_params,
                }
            )
    if not rows:
        raise SystemExit("No successful model/tuner runs.")
    comparison = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    export = comparison.copy()
    export["best_params"] = export["best_params"].map(repr)
    comparison_path = REPORTS_DIR / "tuner_comparison.csv"
    export.to_csv(comparison_path, index=False)
    print(f"Wrote {comparison_path.relative_to(PROJECT_ROOT)}")

    yaml_paths = _save_best_per_model(comparison)
    for model_name, path in yaml_paths.items():
        print(f"Best {model_name}: {path.relative_to(PROJECT_ROOT)}")

    summary_rows: list[dict] = []
    for model_name, config_path in yaml_paths.items():
        holdout = evaluate_final_holdout_from_yaml(config_path, split)
        holdout_row = holdout.iloc[0].to_dict()
        selected = _threshold_test_f1(config_path)
        summary_rows.append(
            {
                "model": model_name,
                "tuner": holdout_row.get("tuner"),
                "config": config_path.relative_to(PROJECT_ROOT).as_posix(),
                "cv_pr_auc": float(
                    comparison.loc[comparison["model"] == model_name, "best_score"].max()
                ),
                "test_f1_at_0_5": float(holdout_row["f1"]),
                "test_pr_auc": float(holdout_row["pr_auc"]),
                "selected_threshold": float(selected["threshold"]),
                "test_f1_at_selected": float(selected["f1"]),
                "test_precision_at_selected": float(selected["precision"]),
                "test_recall_at_selected": float(selected["recall"]),
                "phase0_rf_f1": PHASE0_RF_F1_AT_RISK,
                "beats_phase0_at_selected": bool(
                    float(selected["f1"]) > PHASE0_RF_F1_AT_RISK
                ),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["test_f1_at_selected", "test_pr_auc"],
        ascending=False,
    )
    summary_path = REPORTS_DIR / "bakeoff_holdout_summary.csv"
    summary.to_csv(summary_path, index=False)
    print()
    print(summary.to_string(index=False))
    print(f"Wrote {summary_path.relative_to(PROJECT_ROOT)}")

    champion = summary.iloc[0]
    print()
    print(
        f"Champion by train-selected test F1: {champion['model']} "
        f"(F1={champion['test_f1_at_selected']:.4f} @ t={champion['selected_threshold']:.2f})"
    )

    if args.promote and champion["model"] != "random_forest":
        config_path = PROJECT_ROOT / str(champion["config"])
        from student_risk.tuning import load_tune_result

        payload = load_tune_result(config_path)
        pipeline = fit_tuned_advanced_pipeline(
            str(payload["model_name"]),
            dict(payload["best_params"]),
            split,
        )
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, DEFAULT_JOBLIB)
        # Record the new file's hash so serving can verify it before loading.
        from student_risk.governance import write_sha256_sidecar

        write_sha256_sidecar(DEFAULT_JOBLIB)
        print(f"Promoted joblib → {DEFAULT_JOBLIB.relative_to(PROJECT_ROOT)} (+ .sha256)")
    elif champion["model"] == "random_forest":
        print("RF remains champion; joblib left unchanged.")


if __name__ == "__main__":
    main()
