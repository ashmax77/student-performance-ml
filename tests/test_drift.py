from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("STUDENT_RISK_PREFER_MLFLOW", "0")

from student_risk.drift import (  # noqa: E402
    DEFAULT_DRIFT_REFERENCE_PATH,
    build_reference,
    check_batch_drift,
    check_row_drift,
    load_reference,
    row_drift_flag_rate,
    save_reference,
)
from student_risk.features import BASE_FEATURE_NAMES  # noqa: E402
from student_risk.models import load_split_for_training  # noqa: E402


class DriftReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()
        cls.reference = build_reference(cls.split.X_train)

    def test_reference_covers_all_base_features(self):
        covered = set(self.reference["numeric"]) | set(self.reference["categorical"])
        self.assertEqual(covered, set(BASE_FEATURE_NAMES))
        self.assertEqual(self.reference["n_rows"], len(self.split.X_train))

    def test_reference_has_means_frequencies_and_missingness(self):
        age = self.reference["numeric"]["age"]
        self.assertAlmostEqual(age["mean"], float(self.split.X_train["age"].mean()))
        self.assertEqual(age["missing_rate"], 0.0)
        sex = self.reference["categorical"]["sex"]
        self.assertAlmostEqual(sum(sex["frequencies"].values()), 1.0)

    def test_save_load_roundtrip_and_bad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ref.json"
            save_reference(self.reference, p)
            self.assertEqual(load_reference(p)["n_rows"], self.reference["n_rows"])
            self.assertIsNone(load_reference(Path(tmp) / "missing.json"))
            p.write_text("{not json", encoding="utf-8")
            self.assertIsNone(load_reference(p))
            p.write_text('{"foo": 1}', encoding="utf-8")
            self.assertIsNone(load_reference(p))

    def test_committed_reference_exists_and_loads(self):
        self.assertIsNotNone(load_reference(DEFAULT_DRIFT_REFERENCE_PATH))


class RowDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()
        cls.reference = build_reference(cls.split.X_train)
        cls.typical = cls.split.X_train.iloc[0][list(BASE_FEATURE_NAMES)].to_dict()

    def test_training_row_is_not_flagged(self):
        report = check_row_drift(self.typical, self.reference)
        self.assertFalse(report["drift_flag"])
        self.assertEqual(report["features"], [])

    def test_extreme_numeric_value_is_flagged(self):
        row = {**self.typical, "absences": 500}
        report = check_row_drift(row, self.reference)
        self.assertTrue(report["drift_flag"])
        self.assertIn("absences", report["features"])

    def test_unseen_category_is_flagged(self):
        row = {**self.typical, "school": "XX"}
        report = check_row_drift(row, self.reference)
        self.assertIn("school", report["features"])
        self.assertEqual(report["details"][0]["reason"], "unseen category")

    def test_missing_values_are_skipped_not_crashed(self):
        row = {**self.typical, "age": None, "sex": float("nan")}
        report = check_row_drift(row, self.reference)
        self.assertNotIn("age", report["features"])

    def test_rare_but_valid_rating_is_not_drift(self):
        # Dalc=5 / famrel=1 are valid 1-5 ratings; only out-of-range ordinals are flagged.
        row = {**self.typical, "Dalc": 5, "famrel": 1}
        self.assertFalse(check_row_drift(row, self.reference)["drift_flag"])
        self.assertTrue(check_row_drift({**self.typical, "Dalc": 9}, self.reference)["drift_flag"])

    def test_reference_without_n_unique_falls_back_to_z_rule(self):
        legacy = {
            "numeric": {k: {x: y for x, y in v.items() if x != "n_unique"}
                        for k, v in self.reference["numeric"].items()},
            "categorical": self.reference["categorical"],
        }
        row = {**self.typical, "Dalc": 5}
        self.assertIn("Dalc", check_row_drift(row, legacy)["features"])

    def test_zero_variance_feature_flags_any_change(self):
        ref = build_reference(pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": ["x", "x", "y"]}), columns=("a", "b"))
        self.assertFalse(check_row_drift({"a": 1.0, "b": "x"}, ref)["drift_flag"])
        self.assertIn("a", check_row_drift({"a": 2.0, "b": "x"}, ref)["features"])


class BatchDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()
        cls.reference = build_reference(cls.split.X_train)

    def test_same_distribution_batch_is_mostly_clean(self):
        table = check_batch_drift(self.split.X_test, self.reference)
        self.assertLessEqual(int(table["drifted"].sum()), 2)

    def test_shifted_batch_is_detected(self):
        shifted = self.split.X_test.copy()
        shifted["age"] = shifted["age"] + 4
        shifted["absences"] = shifted["absences"] * 3 + 10
        shifted["sex"] = "F"
        table = check_batch_drift(shifted, self.reference).set_index("feature")
        for feature in ("age", "absences", "sex"):
            self.assertTrue(table.loc[feature, "drifted"], feature)

    def test_tiny_batch_is_rejected(self):
        with self.assertRaises(ValueError):
            check_batch_drift(self.split.X_test.head(5), self.reference)

    def test_flag_rate_low_on_real_rows_high_on_shifted(self):
        clean = row_drift_flag_rate(self.split.X_test, self.reference)
        shifted = self.split.X_test.copy()
        shifted["age"] = 30
        shifted["absences"] = 200
        self.assertLess(clean, 0.5)
        self.assertEqual(row_drift_flag_rate(shifted, self.reference), 1.0)
        self.assertTrue(np.isnan(row_drift_flag_rate(self.split.X_test.head(0), self.reference)))


if __name__ == "__main__":
    unittest.main()
