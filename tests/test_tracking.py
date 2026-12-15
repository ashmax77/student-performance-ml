from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.evaluate import DEFAULT_BEST_PARAMS_PATH
from student_risk.models import load_split_for_training
from student_risk.tracking import (
    normalize_tracking_uri,
    train_log_and_register_from_yaml,
)


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()

    def test_normalize_bare_path_to_file_uri(self):
        with tempfile.TemporaryDirectory() as tmp:
            uri = normalize_tracking_uri(tmp)
            self.assertTrue(uri.startswith("file:"))
            self.assertIn(Path(tmp).resolve().as_posix().lstrip("/"), uri.replace("\\", "/"))

    def test_train_log_and_register_creates_run_and_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracking_uri = Path(tmp)
            result = train_log_and_register_from_yaml(
                DEFAULT_BEST_PARAMS_PATH,
                self.split,
                tracking_uri=tracking_uri,
                experiment_name="test_student_risk_mlflow",
                registered_model_name="student_risk_model_test",
                alias="champion",
                register=True,
            )

            self.assertTrue(result["run_id"])
            self.assertIn("f1", result["metrics"])
            self.assertIn("f1_minus_phase0", result["metrics"])
            self.assertIn("model", result["artifacts"])
            self.assertIsNotNone(result["registry"])
            registry = result["registry"]
            self.assertEqual(registry["name"], "student_risk_model_test")
            self.assertEqual(registry["alias"], "champion")
            self.assertTrue(registry["version"])
            self.assertEqual(
                registry["model_uri"],
                "models:/student_risk_model_test@champion",
            )

            import mlflow
            from mlflow import MlflowClient

            mlflow.set_tracking_uri(normalize_tracking_uri(tracking_uri))
            client = MlflowClient()
            run = client.get_run(result["run_id"])
            self.assertEqual(run.info.status, "FINISHED")
            self.assertIn("model", run.data.tags)
            self.assertIn("f1", run.data.metrics)

            versions = client.get_model_version_by_alias(
                "student_risk_model_test",
                "champion",
            )
            self.assertEqual(str(versions.version), registry["version"])


if __name__ == "__main__":
    unittest.main()
