from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("STUDENT_RISK_PREFER_MLFLOW", "0")
os.environ.setdefault(
    "STUDENT_RISK_JOBLIB_PATH",
    str(PROJECT_ROOT / "models" / "student_risk_pipeline.joblib"),
)

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from student_risk.features import BASE_FEATURE_NAMES  # noqa: E402
from student_risk.models import load_split_for_training  # noqa: E402
from student_risk.serving import DEFAULT_CHAMPION_CONFIG_PATH, predict_at_risk  # noqa: E402
from student_risk.tuning import load_operating_threshold  # noqa: E402


class ApiServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        joblib_path = Path(os.environ["STUDENT_RISK_JOBLIB_PATH"])
        if not joblib_path.exists():
            raise unittest.SkipTest(f"Missing joblib fallback model: {joblib_path}")
        _, _, cls.split = load_split_for_training()
        row = cls.split.X_test.iloc[0]
        cls.payload = {
            name: (row[name].item() if hasattr(row[name], "item") else row[name])
            for name in BASE_FEATURE_NAMES
        }

    def test_health_reports_loaded_model(self):
        with TestClient(app) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertIn(body["model_source"], {"joblib", "mlflow"})
        self.assertEqual(body["feature_set_version"], "v1")

    def test_meta_matches_health(self):
        with TestClient(app) as client:
            health = client.get("/health").json()
            meta = client.get("/meta").json()
        self.assertEqual(health, meta)

    def test_predict_returns_class_and_probability(self):
        with TestClient(app) as client:
            response = client.post("/predict", json=self.payload)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn(body["predicted_class"], (0, 1))
        self.assertEqual(body["at_risk"], bool(body["predicted_class"]))
        self.assertGreaterEqual(body["probability"], 0.0)
        self.assertLessEqual(body["probability"], 1.0)
        # No threshold in the request → the champion's saved operating threshold.
        self.assertEqual(body["threshold"], load_operating_threshold(DEFAULT_CHAMPION_CONFIG_PATH))
        self.assertEqual(body["feature_set_version"], "v1")
        self.assertIsInstance(body["model_version"], str)
        self.assertTrue(body["model_version"])
        self.assertIs(body["requires_human_review"], True)
        self.assertIsInstance(body["limitations"], str)
        self.assertTrue(body["limitations"])
        contribs = body["top_contributions"]
        self.assertEqual(len(contribs), 5)
        for item in contribs:
            self.assertIsInstance(item["feature"], str)
            self.assertIsInstance(item["shap_value"], float)
            self.assertIn(item["direction"], {"increases_risk", "decreases_risk"})

    def test_predict_reports_drift_check_for_typical_row(self):
        with TestClient(app) as client:
            body = client.post("/predict", json=self.payload).json()
            health = client.get("/health").json()
        self.assertTrue(health["drift_reference_loaded"])
        self.assertTrue(body["drift_checked"])
        self.assertIsInstance(body["drift_features"], list)

    def test_predict_flags_out_of_range_input(self):
        payload = {**self.payload, "absences": 93, "age": 22, "failures": 4}
        with TestClient(app) as client:
            body = client.post("/predict", json=payload).json()
        self.assertTrue(body["drift_flag"])
        self.assertIn("absences", body["drift_features"])

    def test_predict_still_works_without_drift_reference(self):
        with patch.dict(os.environ, {"STUDENT_RISK_DRIFT_REFERENCE": str(PROJECT_ROOT / "nope.json")}):
            with TestClient(app) as client:
                response = client.post("/predict", json=self.payload)
                health = client.get("/health").json()
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["drift_checked"])
        self.assertFalse(health["drift_reference_loaded"])

    def test_health_reports_model_file_hash(self):
        with TestClient(app) as client:
            body = client.get("/health").json()
        if body["model_source"] == "joblib":
            self.assertEqual(len(body["artifact_sha256"]), 64)

    def test_predict_respects_custom_threshold(self):
        payload = {**self.payload, "threshold": 0.3}
        with TestClient(app) as client:
            response = client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["threshold"], 0.3)

    def test_health_reports_saved_threshold_and_its_source(self):
        with TestClient(app) as client:
            body = client.get("/health").json()
        self.assertEqual(body["default_threshold"], load_operating_threshold(DEFAULT_CHAMPION_CONFIG_PATH))
        self.assertEqual(body["threshold_source"], "config:best_params_random_forest_grid.yaml")

    def test_predict_rejects_unknown_text_answers(self):
        for field, bad_value in (("school", "XYZ"), ("sex", "X"), ("schoolsup", "maybe")):
            with self.subTest(field=field):
                payload = {**self.payload, field: bad_value}
                with TestClient(app) as client:
                    response = client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 422)

    def test_predict_rejects_grade_leakage(self):
        payload = {**self.payload, "G3": 10}
        with TestClient(app) as client:
            response = client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_predict_maps_unexpected_feature_errors_to_400(self):
        with TestClient(app) as client:
            with patch(
                "student_risk.serving.prepare_feature_matrix",
                side_effect=AttributeError("simulated prep failure"),
            ):
                response = client.post("/predict", json=self.payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid feature payload", response.json()["detail"])

    def test_predict_at_risk_helper_matches_api(self):
        with TestClient(app) as client:
            loaded = client.app.state.model
            api_body = client.post("/predict", json=self.payload).json()
            helper = predict_at_risk(loaded.pipeline, self.payload, threshold=0.5)
        self.assertAlmostEqual(api_body["probability"], helper["probability"], places=6)
        self.assertEqual(api_body["predicted_class"], helper["predicted_class"])


if __name__ == "__main__":
    unittest.main()
