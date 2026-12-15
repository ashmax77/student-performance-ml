from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sklearn.exceptions import NotFittedError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import cross_validate_baseline_models, cross_validate_pipeline
from student_risk.models import (
    SMOTE_MODEL_NAMES,
    build_baseline_pipelines,
    fit_baseline_models,
    get_baseline_classifiers,
    load_split_for_training,
)

class ImbalanceHandlingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()

    def test_default_classifiers_use_balanced_class_weight(self):
        classifiers = get_baseline_classifiers()
        self.assertEqual(classifiers["logistic_regression"].class_weight, "balanced")
        self.assertEqual(classifiers["random_forest"].class_weight, "balanced")

    def test_smote_pipeline_steps_and_predict_keeps_test_size(self):
        pipelines = build_baseline_pipelines(self.split.X_train, use_smote=True)
        self.assertEqual(tuple(pipelines.keys()), SMOTE_MODEL_NAMES)
        for name, pipeline in pipelines.items():
            with self.subTest(model=name):
                self.assertEqual(
                    list(pipeline.named_steps),
                    ["preprocessor", "smote", "classifier"],
                )
                pipeline.fit(self.split.X_train, self.split.y_train)
                predictions = pipeline.predict(self.split.X_test)
                self.assertEqual(len(predictions), len(self.split.y_test))
                self.assertTrue(set(predictions).issubset({0, 1}))

    def test_smote_cv_clones_pipeline_and_stays_unfitted(self):
        pipeline = build_baseline_pipelines(self.split.X_train, use_smote=True)[
            "logistic_regression_smote"
        ]
        cross_validate_pipeline(pipeline, self.split.X_train, self.split.y_train)
        with self.assertRaises(NotFittedError):
            pipeline.predict(self.split.X_train)

    def test_smote_cv_table(self):
        results = cross_validate_baseline_models(
            self.split.X_train,
            self.split.y_train,
            use_smote=True,
            n_splits=3,
        )
        self.assertEqual(set(results.index), set(SMOTE_MODEL_NAMES))
        self.assertTrue((results["imbalance"] == "smote").all())
        self.assertIn("recall", results.columns)

    def test_fit_baseline_models_with_smote(self):
        fitted = fit_baseline_models(self.split, use_smote=True)
        self.assertEqual(set(fitted), set(SMOTE_MODEL_NAMES))

if __name__ == "__main__":
    unittest.main()
