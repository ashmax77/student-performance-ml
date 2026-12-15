from __future__ import annotations
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.data import LEAKAGE_COLUMNS, get_features_and_target
from student_risk.split import RANDOM_STATE, TEST_SIZE, stratified_train_test_split

class StratifiedHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.target = get_features_and_target()
        cls.split = stratified_train_test_split(cls.features, cls.target)

    def test_phase0_split_defaults(self):
        self.assertEqual(RANDOM_STATE, 42)
        self.assertEqual(TEST_SIZE, 0.2)

    def test_holdout_sizes_and_no_overlap(self):
        X_train, X_test, y_train, y_test = self.split
        self.assertEqual(len(X_train) + len(X_test), len(self.features))
        self.assertEqual(len(y_train), len(X_train))
        self.assertEqual(len(y_test), len(X_test))
        self.assertEqual(len(X_test), 79)  # 20% of 395 with sklearn stratified split
        self.assertTrue(set(X_train.index).isdisjoint(X_test.index))

    def test_stratification_preserves_class_balance(self):
        overall = self.target.value_counts(normalize=True).sort_index()
        train_share = self.split.y_train.value_counts(normalize=True).sort_index()
        test_share = self.split.y_test.value_counts(normalize=True).sort_index()
        for label in (0, 1):
            self.assertAlmostEqual(train_share[label], overall[label], delta=0.05)
            self.assertAlmostEqual(test_share[label], overall[label], delta=0.05)

    def test_features_remain_leak_safe(self):
        for frame in (self.split.X_train, self.split.X_test):
            self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(frame.columns))
            self.assertEqual(frame.shape[1], 30)

    def test_split_is_deterministic_with_fixed_seed(self):
        first = stratified_train_test_split(self.features, self.target)
        second = stratified_train_test_split(self.features, self.target)
        self.assertTrue(first.X_train.equals(second.X_train))
        self.assertTrue(first.y_test.equals(second.y_test))

if __name__ == "__main__":
    unittest.main()
