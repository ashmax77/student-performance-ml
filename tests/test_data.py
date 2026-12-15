from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.data import (
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    get_features_and_target,
    load_raw_student_mat,
    prepare_modeling_frame,
)

class StudentRiskDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw_student_mat()
        cls.labeled_raw = cls.raw.copy()
        cls.labeled_raw[TARGET_COLUMN] = (cls.labeled_raw["G3"] < 10).astype(int)
        cls.modeling_frame = prepare_modeling_frame()
        cls.features, cls.target = get_features_and_target()

    def test_raw_integrity_and_labeled_target_distribution(self):
        self.assertEqual(self.raw.shape, (395, 33))
        self.assertEqual(int(self.raw.isna().sum().sum()), 0)
        self.assertEqual(self.labeled_raw.shape, (395, 34))
        self.assertEqual(self.labeled_raw[TARGET_COLUMN].value_counts().to_dict(), {0: 265, 1: 130})

    def test_modeling_frame_is_leak_safe(self):
        self.assertEqual(self.modeling_frame.shape, (395, 31))
        self.assertIn(TARGET_COLUMN, self.modeling_frame.columns)
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.modeling_frame.columns))
        self.assertEqual(int(self.modeling_frame.isna().sum().sum()), 0)
        self.assertEqual(
            self.modeling_frame[TARGET_COLUMN].value_counts().to_dict(),
            {0: 265, 1: 130},
        )

    def test_features_exclude_grades_and_target(self):
        self.assertEqual(self.features.shape, (395, 30))
        self.assertEqual(len(self.target), 395)
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.features.columns))
        self.assertNotIn(TARGET_COLUMN, self.features.columns)
        self.assertEqual(self.target.value_counts().to_dict(), {0: 265, 1: 130})

if __name__ == "__main__":
    unittest.main()
