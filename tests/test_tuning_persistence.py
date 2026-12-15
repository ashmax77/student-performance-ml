from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from student_risk.tuning import (
    TuneResult,
    load_tune_result,
    save_best_from_comparison,
    save_tune_result,
)

class TuningPersistenceTests(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        result = TuneResult(
            model_name="xgboost",
            tuner="optuna",
            best_params={
                "classifier__n_estimators": 200,
                "classifier__max_depth": 5,
                "classifier__learning_rate": 0.1,
            },
            best_score=0.62,
            scoring="pr_auc",
            n_candidates=8,
            cv_splits=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = save_tune_result(result, Path(tmp) / "best.yaml")
            loaded = load_tune_result(path)
            self.assertEqual(loaded["model_name"], "xgboost")
            self.assertEqual(loaded["tuner"], "optuna")
            self.assertEqual(loaded["best_params"], result.best_params)
            self.assertAlmostEqual(loaded["best_score"], 0.62)

    def test_save_best_from_comparison_picks_winner(self):
        comparison = pd.DataFrame(
            [
                {
                    "model": "random_forest",
                    "tuner": "grid",
                    "scoring": "pr_auc",
                    "best_score": 0.5,
                    "n_candidates": 4,
                    "cv_splits": 3,
                    "best_params": {"classifier__n_estimators": 100},
                },
                {
                    "model": "lightgbm",
                    "tuner": "optuna",
                    "scoring": "pr_auc",
                    "best_score": 0.7,
                    "n_candidates": 6,
                    "cv_splits": 3,
                    "best_params": {"classifier__learning_rate": 0.05},
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            configs = Path(tmp) / "configs"
            experiments = Path(tmp) / "experiments"
            paths = save_best_from_comparison(
                comparison,
                configs_dir=configs,
                experiments_dir=experiments,
            )
            loaded = load_tune_result(paths["config"])
            self.assertEqual(loaded["model_name"], "lightgbm")
            self.assertEqual(loaded["tuner"], "optuna")
            self.assertTrue(paths["experiment"].exists())

if __name__ == "__main__":
    unittest.main()
