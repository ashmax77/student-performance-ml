from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import (
    PHASE0_RF_F1_AT_RISK,
    analyze_thresholds_from_yaml,
    compute_threshold_curve,
    metrics_at_threshold,
    select_operating_threshold,
)
from student_risk.models import load_split_for_training

class ThresholdAnalysisTests(unittest.TestCase):
    def test_compute_threshold_curve_monotonic_fp_trend(self):
        y_true = pd.Series([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        curve = compute_threshold_curve(
            y_true,
            y_proba,
            thresholds=(0.3, 0.5, 0.7),
        )
        self.assertEqual(list(curve["threshold"]), [0.3, 0.5, 0.7])
        # Higher threshold → fewer or equal false positives
        fps = curve["false_positives"].tolist()
        self.assertEqual(fps, sorted(fps, reverse=True))

    def test_select_operating_threshold_max_f1(self):
        curve = pd.DataFrame(
            [
                {"threshold": 0.3, "precision": 0.4, "recall": 0.9, "f1": 0.55,
                 "false_positives": 5, "false_positive_rate": 0.5,
                 "predicted_positive_rate": 0.6},
                {"threshold": 0.5, "precision": 0.7, "recall": 0.7, "f1": 0.70,
                 "false_positives": 2, "false_positive_rate": 0.2,
                 "predicted_positive_rate": 0.4},
                {"threshold": 0.7, "precision": 0.9, "recall": 0.4, "f1": 0.55,
                 "false_positives": 1, "false_positive_rate": 0.1,
                 "predicted_positive_rate": 0.2},
            ]
        )
        selected = select_operating_threshold(curve, objective="f1")
        self.assertEqual(selected["threshold"], 0.5)
        self.assertAlmostEqual(float(selected["f1"]), 0.70)

    def test_metrics_at_threshold_matches_manual(self):
        y_true = pd.Series([0, 0, 1, 1])
        y_proba = np.array([0.2, 0.6, 0.4, 0.9])
        metrics = metrics_at_threshold(y_true, y_proba, 0.5)
        # preds: [0, 1, 0, 1] → TP=1 FP=1 FN=1 TN=1 → precision=0.5 recall=0.5 f1=0.5
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertEqual(metrics["false_positives"], 1.0)

    def test_analyze_thresholds_from_yaml_selects_on_train(self):
        _, _, split = load_split_for_training()
        result = analyze_thresholds_from_yaml(split=split)
        self.assertIn("train_curve", result)
        self.assertIn("test_curve", result)
        self.assertIn("selection", result)
        self.assertIn("comparison", result)
        self.assertEqual(len(result["train_curve"]), 19)
        self.assertEqual(result["selection"]["objective"], "f1")
        comparison = result["comparison"]
        self.assertEqual(list(comparison.index), ["random_forest"])
        self.assertEqual(comparison.loc["random_forest", "phase0_rf_f1"], PHASE0_RF_F1_AT_RISK)
        self.assertIn("f1_minus_phase0", comparison.columns)
        # Selected threshold must appear in the train curve
        self.assertIn(
            result["selection"]["threshold"],
            set(result["train_curve"]["threshold"]),
        )

if __name__ == "__main__":
    unittest.main()
