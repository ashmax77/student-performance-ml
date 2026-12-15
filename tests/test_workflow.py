from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.data import LEAKAGE_COLUMNS, get_features_and_target

RANDOM_STATE = 42

class StudentRiskWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.target = get_features_and_target()

    def test_model_features_exclude_grade_leakage(self):
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.features.columns))
        self.assertEqual(self.features.shape[1], 30)

    def test_pipeline_trains_and_predicts_feature_only_rows(self):
        numeric_features = self.features.select_dtypes(include="number").columns.tolist()
        categorical_features = self.features.select_dtypes(exclude="number").columns.tolist()
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_features,
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical_features,
                ),
            ]
        )
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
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
        features_train, features_test, target_train, target_test = train_test_split(
            self.features,
            self.target,
            test_size=0.2,
            random_state=RANDOM_STATE,
            stratify=self.target,
        )

        pipeline.fit(features_train, target_train)
        predictions = pipeline.predict(features_test)

        self.assertEqual(len(predictions), len(target_test))
        self.assertEqual(set(predictions), {0, 1})

if __name__ == "__main__":
    unittest.main()
