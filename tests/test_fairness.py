from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import DEFAULT_BEST_PARAMS_PATH
from student_risk.fairness import (
    calibration_reliability_table,
    evaluate_fairness_and_calibration_from_yaml,
    plot_calibration_figure,
    slice_metrics_table,
)
from student_risk.models import load_split_for_training


class FairnessCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()

    def test_slice_metrics_includes_overall_and_sex(self):
        rng = np.random.default_rng(0)
        proba = rng.uniform(0.1, 0.9, size=len(self.split.y_test))
        table = slice_metrics_table(
            self.split.X_test,
            self.split.y_test,
            proba,
            slice_columns=("sex",),
            threshold=0.45,
        )
        self.assertIn("overall", set(table["slice_column"]))
        self.assertIn("sex", set(table["slice_column"]))
        self.assertGreaterEqual(len(table), 3)

    def test_calibration_table_and_figure(self):
        rng = np.random.default_rng(1)
        proba = rng.uniform(0.05, 0.95, size=len(self.split.y_test))
        table, brier = calibration_reliability_table(self.split.y_test, proba, n_bins=5)
        self.assertGreater(len(table), 0)
        self.assertGreaterEqual(brier, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_calibration_figure(
                self.split.y_test,
                proba,
                output_path=Path(tmp) / "cal.png",
                n_bins=5,
            )
            self.assertTrue(path.exists())

    def test_evaluate_from_champion_yaml(self):
        if not DEFAULT_BEST_PARAMS_PATH.exists():
            self.skipTest("champion YAML missing")
        result = evaluate_fairness_and_calibration_from_yaml(
            DEFAULT_BEST_PARAMS_PATH,
            self.split,
            threshold=0.45,
        )
        self.assertEqual(result["model_name"], "random_forest")
        self.assertIn("f1", result["slices"].columns)
        self.assertGreater(result["brier_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
