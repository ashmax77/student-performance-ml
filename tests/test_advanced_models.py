from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from student_risk.data import LEAKAGE_COLUMNS
from student_risk.models import (
    ADVANCED_MODEL_NAMES,
    build_advanced_pipelines,
    compute_scale_pos_weight,
    fit_advanced_models,
    get_advanced_classifiers,
    load_split_for_training,
)

IS_WINDOWS = sys.platform.startswith("win")
WINDOWS_LGBM_SKIP_REASON = (
    "LightGBM native C++ LGBM_DatasetSetField crashes with an access violation on "
    "Windows; LightGBM fit/predict tests run on Linux CI (ubuntu-latest)."
)


class AdvancedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()
        names = ("xgboost", "random_forest") if IS_WINDOWS else ADVANCED_MODEL_NAMES
        cls.fitted = fit_advanced_models(cls.split, model_names=names)

    def test_advanced_registry(self):
        self.assertEqual(ADVANCED_MODEL_NAMES, ("xgboost", "lightgbm", "random_forest"))
        scale = compute_scale_pos_weight(self.split.y_train)
        classifiers = get_advanced_classifiers(scale_pos_weight=scale)
        self.assertEqual(tuple(classifiers.keys()), ADVANCED_MODEL_NAMES)

        pipelines = build_advanced_pipelines(self.split.X_train, self.split.y_train)
        self.assertEqual(tuple(pipelines.keys()), ADVANCED_MODEL_NAMES)
        for pipeline in pipelines.values():
            self.assertEqual(list(pipeline.named_steps), ["preprocessor", "classifier"])
            self.assertNotIn("smote", pipeline.named_steps)

    def test_imbalance_via_weights_not_smote(self):
        scale = compute_scale_pos_weight(self.split.y_train)
        self.assertGreater(scale, 1.0)
        classifiers = get_advanced_classifiers(scale_pos_weight=scale)
        self.assertEqual(classifiers["xgboost"].scale_pos_weight, scale)
        self.assertTrue(classifiers["lightgbm"].is_unbalance)
        self.assertEqual(classifiers["random_forest"].class_weight, "balanced")

    def test_scale_pos_weight_guards_single_class_targets(self):
        self.assertEqual(compute_scale_pos_weight(pd.Series([1, 1, 1])), 1.0)
        self.assertEqual(compute_scale_pos_weight(pd.Series([0, 0, 0])), 1.0)
        self.assertEqual(compute_scale_pos_weight(pd.Series([0, 0, 1])), 2.0)

    def test_features_remain_leak_safe(self):
        self.assertTrue(set(LEAKAGE_COLUMNS).isdisjoint(self.split.X_train.columns))

    def test_fit_on_train_predicts_test(self):
        for name in ("xgboost", "random_forest"):
            pipeline = self.fitted[name]
            with self.subTest(model=name):
                predictions = pipeline.predict(self.split.X_test)
                probabilities = pipeline.predict_proba(self.split.X_test)
                self.assertEqual(len(predictions), len(self.split.y_test))
                self.assertTrue(set(predictions).issubset({0, 1}))
                self.assertEqual(probabilities.shape, (len(self.split.y_test), 2))

    @unittest.skipIf(IS_WINDOWS, WINDOWS_LGBM_SKIP_REASON)
    def test_lightgbm_fit_on_train_predicts_test(self):
        pipeline = self.fitted["lightgbm"]
        predictions = pipeline.predict(self.split.X_test)
        probabilities = pipeline.predict_proba(self.split.X_test)
        self.assertEqual(len(predictions), len(self.split.y_test))
        self.assertTrue(set(predictions).issubset({0, 1}))
        self.assertEqual(probabilities.shape, (len(self.split.y_test), 2))

if __name__ == "__main__":
    unittest.main()
