from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.data import LEAKAGE_COLUMNS
from student_risk.models import (
    BASELINE_MODEL_NAMES,
    build_baseline_pipelines,
    fit_baseline_models,
    get_baseline_classifiers,
    load_split_for_training,
)

class BaselineModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.target, cls.split = load_split_for_training()
        cls.fitted = fit_baseline_models(cls.split)

    def test_baseline_model_registry(self):
        classifiers = get_baseline_classifiers()
        self.assertEqual(tuple(classifiers.keys()), BASELINE_MODEL_NAMES)
        pipelines = build_baseline_pipelines(self.split.X_train)
        self.assertEqual(tuple(pipelines.keys()), BASELINE_MODEL_NAMES)
        for pipeline in pipelines.values():
            self.assertEqual(list(pipeline.named_steps), ["preprocessor", "classifier"])

    def test_features_remain_leak_safe(self):
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.features.columns))
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.split.X_train.columns))

    def test_fit_on_train_predicts_test_and_single_row(self):
        for name, pipeline in self.fitted.items():
            with self.subTest(model=name):
                predictions = pipeline.predict(self.split.X_test)
                probabilities = pipeline.predict_proba(self.split.X_test)
                single = pipeline.predict(self.split.X_test.iloc[[0]])

                self.assertEqual(len(predictions), len(self.split.y_test))
                self.assertTrue(set(predictions).issubset({0, 1}))
                self.assertEqual(probabilities.shape, (len(self.split.y_test), 2))
                self.assertEqual(len(single), 1)

if __name__ == "__main__":
    unittest.main()
