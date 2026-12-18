from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("STUDENT_RISK_PREFER_MLFLOW", "0")

from student_risk.governance import (  # noqa: E402
    ArtifactIntegrityError,
    collect_provenance,
    sha256_file,
    sidecar_path,
    split_index_hash,
    verify_artifact,
    write_sha256_sidecar,
)
from student_risk.serving import load_champion_model  # noqa: E402


class HashHelperTests(unittest.TestCase):
    def test_sha256_file_matches_known_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.bin"
            p.write_bytes(b"abc")
            self.assertEqual(
                sha256_file(p),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_split_hash_ignores_order_but_not_membership(self):
        a = split_index_hash([3, 1, 2], [9, 8])
        self.assertEqual(a, split_index_hash([1, 2, 3], [8, 9]))
        self.assertNotEqual(a, split_index_hash([1, 2, 3], [8, 10]))
        # Moving a row between train and test must change the hash.
        self.assertNotEqual(split_index_hash([1, 2], [3]), split_index_hash([1, 3], [2]))

    def test_provenance_never_raises_for_missing_dataset(self):
        prov = collect_provenance(data_path=Path("does-not-exist.csv"))
        self.assertEqual(prov["dataset_sha256"], "unavailable")
        self.assertIn("git_commit", prov)

    def test_provenance_includes_split_hash_and_sizes(self):
        from student_risk.models import load_split_for_training

        _, _, split = load_split_for_training()
        prov = collect_provenance(split)
        self.assertEqual(len(prov["dataset_sha256"]), 64)
        self.assertEqual(len(prov["split_index_hash"]), 64)
        self.assertEqual(int(prov["n_train"]) + int(prov["n_test"]), 395)


class VerifyArtifactTests(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in ("STUDENT_RISK_JOBLIB_SHA256", "STUDENT_RISK_REQUIRE_HASH"):
            os.environ.pop(key, None)

    def tearDown(self):
        self._env.stop()

    def _file(self, tmp: str) -> Path:
        p = Path(tmp) / "m.joblib"
        p.write_bytes(b"model-bytes")
        return p

    def test_matching_sidecar_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._file(tmp)
            write_sha256_sidecar(p)
            result = verify_artifact(p)
            self.assertTrue(result.verified)
            self.assertEqual(result.reference, "sidecar")

    def test_tampered_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._file(tmp)
            write_sha256_sidecar(p)
            p.write_bytes(b"model-bytes-TAMPERED")
            with self.assertRaises(ArtifactIntegrityError):
                verify_artifact(p)

    def test_env_hash_takes_precedence_and_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._file(tmp)
            with patch.dict(os.environ, {"STUDENT_RISK_JOBLIB_SHA256": "0" * 64}):
                with self.assertRaises(ArtifactIntegrityError):
                    verify_artifact(p)
            with patch.dict(os.environ, {"STUDENT_RISK_JOBLIB_SHA256": sha256_file(p)}):
                self.assertEqual(verify_artifact(p).reference, "env")

    def test_no_reference_is_unverified_unless_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._file(tmp)
            result = verify_artifact(p)
            self.assertFalse(result.verified)
            with self.assertRaises(ArtifactIntegrityError):
                verify_artifact(p, require_reference=True)
            with patch.dict(os.environ, {"STUDENT_RISK_REQUIRE_HASH": "1"}):
                with self.assertRaises(ArtifactIntegrityError):
                    verify_artifact(p)

    def test_sidecar_path_name(self):
        self.assertEqual(sidecar_path(Path("x/m.joblib")).name, "m.joblib.sha256")


class LoadVerificationTests(unittest.TestCase):
    def test_tampered_joblib_is_never_unpickled(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.joblib"
            p.write_bytes(b"not a real pickle")
            write_sha256_sidecar(p)
            p.write_bytes(b"swapped after hashing")
            with patch("joblib.load") as mocked_load:
                with self.assertRaises(RuntimeError) as ctx:
                    load_champion_model(joblib_path=p, prefer_mlflow=False)
            mocked_load.assert_not_called()
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_real_champion_loads_and_reports_hash(self):
        real = PROJECT_ROOT / "models" / "student_risk_pipeline.joblib"
        if not real.exists():
            self.skipTest("no local joblib")
        loaded = load_champion_model(joblib_path=real, prefer_mlflow=False)
        self.assertEqual(loaded.artifact_sha256, sha256_file(real))
        self.assertEqual(loaded.artifact_verified, sidecar_path(real).is_file())


class MlflowProvenanceTests(unittest.TestCase):
    def test_run_logs_dataset_commit_and_split_hash(self):
        import mlflow

        from student_risk.models import load_split_for_training
        from student_risk.tracking import log_final_holdout_run

        _, _, split = load_split_for_training()
        prov = collect_provenance(split)
        with tempfile.TemporaryDirectory() as tmp:
            run_id = log_final_holdout_run(
                "random_forest",
                {"classifier__max_depth": 8},
                {"f1": 0.6, "precision": 0.5, "recall": 0.8},
                tracking_uri=Path(tmp) / "mlruns",
                experiment_name="governance_test",
                provenance=prov,
            )
            run = mlflow.get_run(run_id)
            self.assertEqual(run.data.params["dataset_sha256"], prov["dataset_sha256"])
            self.assertEqual(run.data.params["git_commit"], prov["git_commit"])
            self.assertEqual(run.data.params["split_index_hash"], prov["split_index_hash"])
            self.assertIn("git_dirty", run.data.tags)
            self.assertNotIn("git_dirty", run.data.params)

    def test_run_without_provenance_still_logs(self):
        import mlflow

        from student_risk.tracking import log_final_holdout_run

        with tempfile.TemporaryDirectory() as tmp:
            run_id = log_final_holdout_run(
                "random_forest",
                {},
                {"f1": 0.6},
                tracking_uri=Path(tmp) / "mlruns",
                experiment_name="governance_test",
            )
            self.assertNotIn("dataset_sha256", mlflow.get_run(run_id).data.params)


class ContainerHardeningTests(unittest.TestCase):
    def test_api_dockerfile_runs_as_non_root_user(self):
        dockerfile = (PROJECT_ROOT / "docker" / "Dockerfile.api").read_text(encoding="utf-8")
        user_lines = [
            line.strip()
            for line in dockerfile.splitlines()
            if line.strip().upper().startswith("USER ")
        ]
        self.assertTrue(user_lines, "docker/Dockerfile.api must declare a USER")
        self.assertNotEqual(user_lines[-1].split()[1].lower(), "root")


if __name__ == "__main__":
    unittest.main()
