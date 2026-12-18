from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Resolve repo root by locating a known marker so depth changes don't break imports.
_HERE = Path(__file__).resolve()
PROJECT_ROOT = next(
    (
        candidate
        for candidate in (_HERE.parents[i] for i in range(1, min(5, len(_HERE.parents))))
        if (candidate / "src" / "student_risk").is_dir()
        and (candidate / "requirements.txt").is_file()
    ),
    _HERE.parents[1],
)
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# pyrefly: ignore[missing-import]
from student_risk.evaluate import DEFAULT_BEST_PARAMS_PATH
# pyrefly: ignore[missing-import]
from student_risk.fairness import (
    bootstrap_f1_pr_auc_ci,
    calibration_reliability_table,
    evaluate_fairness_and_calibration_from_yaml,
    plot_calibration_figure,
    plot_slice_ci_figure,
    slice_metrics_table,
)
# pyrefly: ignore[missing-import]
from student_risk.models import load_split_for_training
# pyrefly: ignore[missing-import]
from student_risk.tuning import load_operating_threshold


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
            n_boot=100,
        )
        self.assertIn("overall", set(table["slice_column"]))
        self.assertIn("sex", set(table["slice_column"]))
        self.assertGreaterEqual(len(table), 3)

    def test_bootstrap_ci_brackets_point_estimate_and_is_reproducible(self):
        rng = np.random.default_rng(2)
        y = self.split.y_test.to_numpy()
        proba = np.clip(0.3 * y + rng.uniform(0.0, 0.7, size=len(y)), 0, 1)
        first = bootstrap_f1_pr_auc_ci(y, proba, threshold=0.4, n_boot=300)
        second = bootstrap_f1_pr_auc_ci(y, proba, threshold=0.4, n_boot=300)
        self.assertEqual(first, second)
        self.assertLess(first["f1_ci_low"], first["f1_ci_high"])
        self.assertLessEqual(first["pr_auc_ci_low"], first["pr_auc"])
        self.assertGreaterEqual(first["pr_auc_ci_high"], first["pr_auc"])

    def test_small_slices_are_marked_unstable(self):
        rng = np.random.default_rng(3)
        proba = rng.uniform(0.1, 0.9, size=len(self.split.y_test))
        table = slice_metrics_table(
            self.split.X_test,
            self.split.y_test,
            proba,
            slice_columns=("school",),
            threshold=0.4,
            n_boot=100,
        )
        for col in ("f1_ci_low", "f1_ci_high", "pr_auc_ci_low", "pr_auc_ci_high", "stable"):
            self.assertIn(col, table.columns)
        small = table[(table["slice_column"] == "school") & (table["n"] < 30)]
        self.assertFalse(small.empty)
        self.assertFalse(small["stable"].any())
        overall = table[table["slice_column"] == "overall"].iloc[0]
        self.assertTrue(overall["stable"])

    def test_slice_ci_figure_is_written(self):
        rng = np.random.default_rng(4)
        proba = rng.uniform(0.1, 0.9, size=len(self.split.y_test))
        table = slice_metrics_table(
            self.split.X_test, self.split.y_test, proba,
            slice_columns=("sex", "school"), threshold=0.4, n_boot=100,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_slice_ci_figure(table, output_path=Path(tmp) / "ci.png")
            self.assertTrue(path.exists())
        with self.assertRaises(ValueError):
            plot_slice_ci_figure(table.drop(columns=["f1_ci_low"]), output_path=Path("x.png"))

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

    def test_calibration_rejects_out_of_range_proba(self):
        y = self.split.y_test.iloc[:10]
        with self.assertRaises(ValueError):
            calibration_reliability_table(y, np.linspace(-0.1, 1.1, num=10))

    def test_calibration_rejects_length_mismatch(self):
        y = self.split.y_test.iloc[:10]
        with self.assertRaises(ValueError):
            calibration_reliability_table(y, np.linspace(0.1, 0.9, num=5))

    def test_evaluate_from_champion_yaml(self):
        if not DEFAULT_BEST_PARAMS_PATH.exists():
            self.skipTest(f"champion YAML missing: {DEFAULT_BEST_PARAMS_PATH}")
        result = evaluate_fairness_and_calibration_from_yaml(
            DEFAULT_BEST_PARAMS_PATH,
            self.split,
            threshold=0.45,
            n_boot=100,
        )
        self.assertEqual(result["model_name"], "random_forest")
        self.assertIn("f1", result["slices"].columns)
        self.assertIn("f1_ci_low", result["slices"].columns)
        self.assertGreater(result["brier_score"], 0.0)

    def test_evaluate_uses_saved_threshold_by_default(self):
        if not DEFAULT_BEST_PARAMS_PATH.exists():
            self.skipTest(f"champion YAML missing: {DEFAULT_BEST_PARAMS_PATH}")
        saved = load_operating_threshold(DEFAULT_BEST_PARAMS_PATH)
        if saved is None:
            self.skipTest("champion YAML has no operating_threshold")
        result = evaluate_fairness_and_calibration_from_yaml(
            DEFAULT_BEST_PARAMS_PATH, self.split, n_boot=100
        )
        self.assertEqual(result["threshold"], saved)

    def test_bootstrap_rejects_bad_confidence(self):
        with self.assertRaises(ValueError):
            bootstrap_f1_pr_auc_ci([0, 1, 1], np.array([0.2, 0.6, 0.8]), threshold=0.5, confidence=1.5)

    def test_single_class_slice_has_nan_pr_auc_interval(self):
        out = bootstrap_f1_pr_auc_ci(
            [0, 0, 0, 0], np.array([0.1, 0.2, 0.3, 0.4]), threshold=0.5, n_boot=100
        )
        self.assertTrue(np.isnan(out["pr_auc"]))
        self.assertTrue(np.isnan(out["pr_auc_ci_low"]))


if __name__ == "__main__":
    unittest.main()
