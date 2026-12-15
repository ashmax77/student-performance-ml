"""Tests for confusion matrix + learning curve figure writers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import (
    DEFAULT_BEST_PARAMS_PATH,
    save_final_evaluation_figures_from_yaml,
)
from student_risk.models import load_split_for_training


class EvaluationFiguresTests(unittest.TestCase):
    def test_save_final_evaluation_figures_from_yaml(self):
        _, _, split = load_split_for_training()
        with tempfile.TemporaryDirectory() as tmp:
            figures_dir = Path(tmp) / "figures"
            paths = save_final_evaluation_figures_from_yaml(
                DEFAULT_BEST_PARAMS_PATH,
                split,
                figures_dir=figures_dir,
                n_splits=3,
                include_threshold_fp_plot=True,
            )
            self.assertTrue(paths["confusion_matrix"].exists())
            self.assertTrue(paths["learning_curve"].exists())
            self.assertTrue(paths["threshold_fp"].exists())
            self.assertGreater(paths["confusion_matrix"].stat().st_size, 0)
            self.assertGreater(paths["learning_curve"].stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
