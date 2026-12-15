from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.data import LEAKAGE_COLUMNS
from student_risk.features import FEATURE_NAMES_V1, get_engineered_features_and_target
from student_risk.preprocess import build_preprocessor
from student_risk.split import RANDOM_STATE, stratified_train_test_split

class StudentRiskWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.target = get_engineered_features_and_target()
        cls.split = stratified_train_test_split(cls.features, cls.target)

    def test_model_features_exclude_grade_leakage(self):
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.features.columns))
        self.assertEqual(self.features.shape[1], len(FEATURE_NAMES_V1))
        self.assertEqual(list(self.features.columns), list(FEATURE_NAMES_V1))

    def test_pipeline_trains_and_predicts_feature_only_rows(self):
        pipeline = Pipeline(
            [
                ("preprocessor", build_preprocessor(self.split.X_train)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=25,
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
        pipeline.fit(self.split.X_train, self.split.y_train)
        predictions = pipeline.predict(self.split.X_test)

        self.assertEqual(len(predictions), len(self.split.y_test))
        self.assertEqual(set(predictions), {0, 1})

if __name__ == "__main__":
    unittest.main()
