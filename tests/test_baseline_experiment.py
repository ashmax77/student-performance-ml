from __future__ import annotations
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import (
    PHASE0_RF_F1_AT_RISK,
    add_phase0_comparison,
    evaluate_holdout_models,
    run_baseline_experiment,
)
from student_risk.models import load_split_for_training

class BaselineExperimentTests(unittest.TestCase):
    def test_phase0_constant(self):
        self.assertEqual(PHASE0_RF_F1_AT_RISK, 0.511)

    def test_add_phase0_comparison_columns(self):
        import pandas as pd

        frame = pd.DataFrame({"f1": [0.4, 0.6]}, index=["a", "b"])
        compared = add_phase0_comparison(frame)
        self.assertTrue((compared["phase0_rf_f1"] == 0.511).all())
        self.assertAlmostEqual(compared.loc["a", "f1_minus_phase0"], 0.4 - 0.511)
        self.assertFalse(bool(compared.loc["a", "beats_phase0_f1"]))
        self.assertTrue(bool(compared.loc["b", "beats_phase0_f1"]))

    def test_holdout_evaluation_shape(self):
        _, _, split = load_split_for_training()
        results = evaluate_holdout_models(split, use_smote=False)
        self.assertEqual(set(results.index), {"dummy", "logistic_regression", "random_forest"})
        for col in ("f1", "precision", "recall", "roc_auc", "pr_auc"):
            self.assertIn(col, results.columns)

    def test_run_baseline_experiment_keys(self):
        tables = run_baseline_experiment(include_smote=True, n_splits=3)
        self.assertIn("cv_class_weight", tables)
        self.assertIn("holdout_class_weight", tables)
        self.assertIn("cv_smote", tables)
        self.assertIn("holdout_smote", tables)
        self.assertIn("f1_minus_phase0", tables["holdout_class_weight"].columns)

if __name__ == "__main__":
    unittest.main()
