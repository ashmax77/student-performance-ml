from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sklearn.exceptions import NotFittedError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import (
    N_CV_SPLITS,
    cross_validate_baseline_models,
    cross_validate_pipeline,
    make_stratified_kfold,
)
from student_risk.models import build_baseline_pipelines, load_split_for_training
from student_risk.preprocess import get_feature_column_groups
from student_risk.split import RANDOM_STATE

class StratifiedCVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()
        cls.X_train = cls.split.X_train
        cls.y_train = cls.split.y_train

    def test_cv_defaults_match_phase0(self):
        cv = make_stratified_kfold()
        self.assertEqual(cv.n_splits, N_CV_SPLITS)
        self.assertEqual(N_CV_SPLITS, 5)
        self.assertTrue(cv.shuffle)
        self.assertEqual(cv.random_state, RANDOM_STATE)

    def test_cross_validate_leaves_input_pipeline_unfitted(self):
        pipeline = build_baseline_pipelines(self.X_train)["logistic_regression"]
        cross_validate_pipeline(pipeline, self.X_train, self.y_train)
        with self.assertRaises(NotFittedError):
            pipeline.predict(self.X_train)

    def test_fold_preprocessor_means_differ_from_full_train_fit(self):
        import numpy as np

        cv = make_stratified_kfold(n_splits=3)
        train_idx, _ = next(cv.split(self.X_train, self.y_train))
        fold_train = self.X_train.iloc[train_idx]

        full_pipeline = build_baseline_pipelines(self.X_train)["logistic_regression"]
        fold_pipeline = build_baseline_pipelines(fold_train)["logistic_regression"]
        full_pipeline.fit(self.X_train, self.y_train)
        fold_pipeline.fit(fold_train, self.y_train.iloc[train_idx])

        numeric_cols, _ = get_feature_column_groups(self.X_train)
        full_mean = full_pipeline.named_steps["preprocessor"].named_transformers_[
            "numeric"
        ].named_steps["scaler"].mean_
        fold_mean = fold_pipeline.named_steps["preprocessor"].named_transformers_[
            "numeric"
        ].named_steps["scaler"].mean_

        self.assertFalse(np.allclose(full_mean, fold_mean))
        np.testing.assert_allclose(
            fold_mean,
            fold_train[numeric_cols].mean().to_numpy(),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_baseline_cv_table_has_expected_metrics(self):
        results = cross_validate_baseline_models(
            self.X_train,
            self.y_train,
            n_splits=3,
        )
        self.assertEqual(set(results.index), {"dummy", "logistic_regression", "random_forest"})
        for metric in ("f1", "precision", "recall", "roc_auc", "pr_auc"):
            self.assertIn(metric, results.columns)
            self.assertTrue(results[metric].between(0.0, 1.0).all())

if __name__ == "__main__":
    unittest.main()
