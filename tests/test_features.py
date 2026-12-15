from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.data import LEAKAGE_COLUMNS, TARGET_COLUMN, get_features_and_target
from student_risk.features import (
    ENGINEERED_FEATURE_NAMES,
    FEATURE_NAMES_V1,
    FEATURE_SET_VERSION,
    add_engineered_features,
    get_engineered_features_and_target,
    prepare_feature_matrix,
)
from student_risk.preprocess import build_preprocessor, fit_preprocessor
from student_risk.split import stratified_train_test_split

class FeatureEngineeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_features, cls.target = get_features_and_target()
        cls.engineered = prepare_feature_matrix(cls.base_features)

    def test_feature_set_version_and_list(self):
        self.assertEqual(FEATURE_SET_VERSION, "v1")
        self.assertEqual(len(FEATURE_NAMES_V1), 36)
        self.assertEqual(FEATURE_NAMES_V1[-len(ENGINEERED_FEATURE_NAMES) :], ENGINEERED_FEATURE_NAMES)

    def test_engineered_columns_added_without_grades_or_target(self):
        self.assertEqual(list(self.engineered.columns), list(FEATURE_NAMES_V1))
        for name in ENGINEERED_FEATURE_NAMES:
            self.assertIn(name, self.engineered.columns)
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.engineered.columns))
        self.assertNotIn(TARGET_COLUMN, self.engineered.columns)

    def test_rowwise_features_available_at_prediction_time(self):
        row = self.base_features.iloc[[0]]
        engineered_row = add_engineered_features(row)
        self.assertEqual(len(engineered_row), 1)
        self.assertEqual(
            engineered_row["parent_edu_mean"].iloc[0],
            (row["Medu"].iloc[0] + row["Fedu"].iloc[0]) / 2.0,
        )
        self.assertEqual(
            engineered_row["alcohol_weekly"].iloc[0],
            row["Dalc"].iloc[0] + row["Walc"].iloc[0],
        )

    def test_rejects_grade_leakage_columns(self):
        leaked = self.base_features.copy()
        leaked["G3"] = 10
        with self.assertRaises(ValueError):
            add_engineered_features(leaked)

    def test_engineered_matrix_works_with_train_only_preprocessor(self):
        features, target = get_engineered_features_and_target()
        split = stratified_train_test_split(features, target)
        preprocessor = fit_preprocessor(build_preprocessor(split.X_train), split.X_train)
        train_matrix = preprocessor.transform(split.X_train)
        test_matrix = preprocessor.transform(split.X_test)
        self.assertEqual(train_matrix.shape[0], len(split.X_train))
        self.assertEqual(test_matrix.shape[0], len(split.X_test))
        self.assertEqual(train_matrix.shape[1], test_matrix.shape[1])

if __name__ == "__main__":
    unittest.main()
