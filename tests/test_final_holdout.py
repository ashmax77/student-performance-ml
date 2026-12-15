from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import (
    DEFAULT_BEST_PARAMS_PATH,
    PHASE0_RF_F1_AT_RISK,
    evaluate_final_holdout_from_yaml,
    evaluate_tuned_holdout,
    fit_tuned_advanced_pipeline,
)
from student_risk.models import load_split_for_training

class FinalHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()

    def test_default_config_exists(self):
        self.assertTrue(DEFAULT_BEST_PARAMS_PATH.exists())

    def test_fit_tuned_pipeline_predicts_on_test(self):
        params = {
            "classifier__n_estimators": 50,
            "classifier__max_depth": 4,
            "classifier__min_samples_leaf": 2,
        }
        pipeline = fit_tuned_advanced_pipeline(
            "random_forest",
            params,
            self.split,
        )
        preds = pipeline.predict(self.split.X_test)
        self.assertEqual(len(preds), len(self.split.y_test))

    def test_evaluate_tuned_holdout_phase0_columns(self):
        params = {
            "classifier__n_estimators": 50,
            "classifier__max_depth": 4,
            "classifier__min_samples_leaf": 2,
        }
        results = evaluate_tuned_holdout(
            "random_forest",
            params,
            self.split,
            tuner="grid",
            tuning_score=0.55,
            tuning_scoring="pr_auc",
        )
        self.assertEqual(list(results.index), ["random_forest"])
        for col in (
            "f1",
            "precision",
            "recall",
            "roc_auc",
            "pr_auc",
            "phase0_rf_f1",
            "f1_minus_phase0",
            "beats_phase0_f1",
            "tuner",
            "tuning_scoring",
            "tuning_best_score",
        ):
            self.assertIn(col, results.columns)
        self.assertEqual(results.loc["random_forest", "phase0_rf_f1"], PHASE0_RF_F1_AT_RISK)
        self.assertAlmostEqual(
            results.loc["random_forest", "f1_minus_phase0"],
            results.loc["random_forest", "f1"] - PHASE0_RF_F1_AT_RISK,
        )
        self.assertEqual(results.loc["random_forest", "tuner"], "grid")

    def test_evaluate_final_holdout_from_yaml_roundtrip(self):
        payload = {
            "model_name": "random_forest",
            "tuner": "grid",
            "scoring": "pr_auc",
            "best_score": 0.55,
            "n_candidates": 4,
            "cv_splits": 3,
            "best_params": {
                "classifier__n_estimators": 50,
                "classifier__max_depth": 4,
                "classifier__min_samples_leaf": 2,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.yaml"
            with path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(payload, handle)
            results = evaluate_final_holdout_from_yaml(path, self.split)
            self.assertEqual(list(results.index), ["random_forest"])
            self.assertEqual(results.loc["random_forest", "tuner"], "grid")
            self.assertIn("f1_minus_phase0", results.columns)

    def test_evaluate_final_holdout_from_default_repo_config(self):
        results = evaluate_final_holdout_from_yaml(split=self.split)
        self.assertEqual(list(results.index), ["random_forest"])
        self.assertTrue(0.0 <= float(results.loc["random_forest", "f1"]) <= 1.0)

if __name__ == "__main__":
    unittest.main()
