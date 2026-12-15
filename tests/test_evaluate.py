from __future__ import annotations

import sys
import unittest
from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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
from student_risk.preprocess import build_preprocessor, get_feature_column_groups
from student_risk.split import RANDOM_STATE


class IndexRecordingPreprocessor(BaseEstimator, TransformerMixin):
    fit_row_indices: list[frozenset[int]] = []

    def __init__(self, delegate=None):
        self.delegate = delegate

    def fit(self, X, y=None):
        IndexRecordingPreprocessor.fit_row_indices.append(frozenset(X.index.to_list()))
        self.delegate_ = clone(self.delegate)
        self.delegate_.fit(X, y)
        return self

    def transform(self, X):
        return self.delegate_.transform(X)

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

    def test_cv_preprocessor_fit_never_sees_outer_test_rows(self):
        outer_train_indices = frozenset(self.split.X_train.index.to_list())
        outer_test_indices = frozenset(self.split.X_test.index.to_list())
        self.assertTrue(outer_train_indices.isdisjoint(outer_test_indices))

        IndexRecordingPreprocessor.fit_row_indices = []
        spy = IndexRecordingPreprocessor(delegate=build_preprocessor(self.split.X_train))
        pipeline = Pipeline(
            steps=[
                ("preprocessor", spy),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

        cross_validate_pipeline(
            pipeline,
            self.split.X_train,
            self.split.y_train,
            cv=make_stratified_kfold(n_splits=3),
        )

        recorded = IndexRecordingPreprocessor.fit_row_indices
        self.assertGreater(len(recorded), 0)
        for fit_indices in recorded:
            self.assertTrue(fit_indices.issubset(outer_train_indices))
            self.assertTrue(fit_indices.isdisjoint(outer_test_indices))

        default_cv = cross_validate_baseline_models(n_splits=3)
        self.assertFalse(default_cv.empty)

if __name__ == "__main__":
    unittest.main()
