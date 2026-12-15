from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.models import ADVANCED_MODEL_NAMES, load_split_for_training
from student_risk.tuning import (
    TUNER_NAMES,
    TuneResult,
    get_bayes_search_spaces,
    get_param_grid,
    tune,
)

class TuningFacadeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()

    def test_shared_spaces_cover_advanced_models(self):
        self.assertEqual(
            TUNER_NAMES,
            ("grid", "random", "halving_grid", "halving_random", "bayes", "optuna"),
        )
        for model_name in ADVANCED_MODEL_NAMES:
            grid = get_param_grid(model_name)
            bayes = get_bayes_search_spaces(model_name)
            self.assertTrue(grid)
            self.assertEqual(set(grid), set(bayes))
            self.assertTrue(all(key.startswith("classifier__") for key in grid))

    def test_each_tuner_runs_on_train_holdout_only(self):
        X_train, y_train = self.split.X_train, self.split.y_train
        for method in TUNER_NAMES:
            with self.subTest(tuner=method):
                result = tune(
                    method,
                    "random_forest",
                    X_train,
                    y_train,
                    scoring="pr_auc",
                    n_splits=3,
                    n_iter=2,
                    n_trials=2,
                )
                self.assertIsInstance(result, TuneResult)
                self.assertEqual(result.model_name, "random_forest")
                self.assertEqual(result.tuner, method)
                self.assertEqual(result.scoring, "pr_auc")
                self.assertGreaterEqual(result.best_score, 0.0)
                self.assertLessEqual(result.best_score, 1.0)
                self.assertTrue(result.best_params)
                self.assertTrue(
                    all(str(k).startswith("classifier__") for k in result.best_params)
                )

    def test_tune_rejects_unknown_model_or_tuner(self):
        with self.assertRaises(ValueError):
            tune("grid", "not_a_model", self.split.X_train, self.split.y_train)
        with self.assertRaises(ValueError):
            tune("not_a_tuner", "random_forest", self.split.X_train, self.split.y_train)

if __name__ == "__main__":
    unittest.main()
