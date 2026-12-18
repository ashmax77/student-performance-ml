from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import fit_tuned_advanced_pipeline
from student_risk.explain import (
    build_tree_explainer,
    compute_permutation_importance_table,
    compute_shap_importance,
    explain_from_yaml,
    explain_local_shap,
    transform_features,
)
from student_risk.models import load_split_for_training
from student_risk.tuning import load_tune_result
from student_risk.evaluate import DEFAULT_BEST_PARAMS_PATH

class ExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()
        payload = load_tune_result(DEFAULT_BEST_PARAMS_PATH)
        cls.model_name = str(payload["model_name"])
        cls.best_params = dict(payload["best_params"])
        cls.pipeline = fit_tuned_advanced_pipeline(
            cls.model_name,
            cls.best_params,
            cls.split,
        )

    def test_transform_features_shape(self):
        matrix, names = transform_features(self.pipeline, self.split.X_test.iloc[:10])
        self.assertEqual(matrix.shape[0], 10)
        self.assertEqual(matrix.shape[1], len(names))
        self.assertTrue(all(isinstance(name, str) for name in names))

    def test_shap_importance_nonempty(self):
        importance, shap_matrix, names = compute_shap_importance(
            self.pipeline,
            self.split.X_test,
            max_samples=20,
        )
        self.assertFalse(importance.empty)
        self.assertEqual(list(importance.columns), ["feature", "mean_abs_shap"])
        self.assertEqual(shap_matrix.shape[1], len(names))
        self.assertTrue((importance["mean_abs_shap"] >= 0).all())

    def test_local_shap_returns_top_signed_contributions(self):
        explainer = build_tree_explainer(self.pipeline)
        self.assertIsNotNone(explainer)
        contribs = explain_local_shap(
            self.pipeline,
            self.split.X_test.iloc[[0]],
            top_n=5,
            explainer=explainer,
        )
        self.assertEqual(len(contribs), 5)
        mags = [abs(c["shap_value"]) for c in contribs]
        self.assertEqual(mags, sorted(mags, reverse=True))
        for item in contribs:
            self.assertNotIn("__", item["feature"])
            self.assertIn(item["direction"], {"increases_risk", "decreases_risk"})
            if item["shap_value"] >= 0:
                self.assertEqual(item["direction"], "increases_risk")
            else:
                self.assertEqual(item["direction"], "decreases_risk")

        with self.assertRaises(ValueError):
            explain_local_shap(self.pipeline, self.split.X_test.iloc[:2])

    def test_permutation_importance_nonempty(self):
        table = compute_permutation_importance_table(
            self.pipeline,
            self.split.X_test,
            self.split.y_test,
            n_repeats=2,
            scoring="average_precision",
        )
        self.assertEqual(len(table), self.split.X_test.shape[1])
        self.assertIn("importance_mean", table.columns)
        self.assertIn("importance_std", table.columns)

    def test_explain_from_yaml_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = explain_from_yaml(
                DEFAULT_BEST_PARAMS_PATH,
                self.split,
                shap_max_samples=15,
                perm_n_repeats=2,
                figures_dir=tmp_path / "figures",
                reports_dir=tmp_path / "reports",
                write_outputs=True,
                top_n=5,
            )
            self.assertIn("shap_importance", result)
            self.assertTrue(result["paths"]["shap_csv"].exists())
            self.assertTrue(result["paths"]["permutation_csv"].exists())
            self.assertTrue(result["paths"]["shap_figure"].exists())
            self.assertTrue(result["paths"]["permutation_figure"].exists())

if __name__ == "__main__":
    unittest.main()
