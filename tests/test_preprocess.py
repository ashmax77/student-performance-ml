from __future__ import annotations
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.exceptions import NotFittedError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.data import LEAKAGE_COLUMNS, get_features_and_target
from student_risk.preprocess import build_preprocessor, fit_preprocessor, get_feature_column_groups
from student_risk.split import stratified_train_test_split

class PreprocessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        features, target = get_features_and_target()
        cls.split = stratified_train_test_split(features, target)
        cls.preprocessor = build_preprocessor(cls.split.X_train)

    def test_column_groups_cover_all_features_without_leakage(self):
        numeric, categorical = get_feature_column_groups(self.split.X_train)
        self.assertEqual(len(numeric) + len(categorical), self.split.X_train.shape[1])
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(numeric))
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(categorical))

    def test_transform_before_fit_raises(self):
        unfitted = build_preprocessor(self.split.X_train)
        with self.assertRaises(NotFittedError):
            unfitted.transform(self.split.X_test)

    def test_fit_on_train_only_then_transform_test_and_feature_only_rows(self):
        fitted = fit_preprocessor(self.preprocessor, self.split.X_train)
        train_matrix = fitted.transform(self.split.X_train)
        test_matrix = fitted.transform(self.split.X_test)
        sample_row = fitted.transform(self.split.X_test.iloc[[0]])

        self.assertEqual(train_matrix.shape[0], len(self.split.X_train))
        self.assertEqual(test_matrix.shape[0], len(self.split.X_test))
        self.assertEqual(sample_row.shape[0], 1)
        self.assertEqual(train_matrix.shape[1], test_matrix.shape[1])

    def test_scaler_statistics_match_training_data_not_full_holdout(self):
        fitted = fit_preprocessor(build_preprocessor(self.split.X_train), self.split.X_train)
        numeric_pipeline = fitted.named_transformers_["numeric"]
        scaler = numeric_pipeline.named_steps["scaler"]
        numeric_cols, _ = get_feature_column_groups(self.split.X_train)

        expected_mean = self.split.X_train[numeric_cols].mean().to_numpy()
        full_mean = (
            self.split.X_train[numeric_cols]
            ._append(self.split.X_test[numeric_cols])
            .mean()
            .to_numpy()
            if hasattr(self.split.X_train[numeric_cols], "_append")
            else None
        )
        # Prefer concat for pandas 2.x
        combined_mean = (
            __import__("pandas")
            .concat([self.split.X_train[numeric_cols], self.split.X_test[numeric_cols]])
            .mean()
            .to_numpy()
        )

        np.testing.assert_allclose(scaler.mean_, expected_mean, rtol=1e-6, atol=1e-6)
        self.assertFalse(np.allclose(scaler.mean_, combined_mean, rtol=1e-6, atol=1e-6))

if __name__ == "__main__":
    unittest.main()
