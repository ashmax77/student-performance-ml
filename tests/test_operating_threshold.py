from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Literal, get_args, get_origin

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (str(PROJECT_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("STUDENT_RISK_PREFER_MLFLOW", "0")

from api.schemas import StudentFeatureRequest  # noqa: E402
from student_risk.data import load_raw_student_mat  # noqa: E402
from student_risk.evaluate import (  # noqa: E402
    fit_tuned_advanced_pipeline,
    out_of_fold_train_proba,
    select_threshold_for_catch_target,
)
from student_risk.models import load_split_for_training  # noqa: E402
from student_risk.serving import (  # noqa: E402
    DEFAULT_CHAMPION_CONFIG_PATH,
    DEFAULT_PREDICT_THRESHOLD,
    load_configured_threshold,
)
from student_risk.tuning import (  # noqa: E402
    TuneResult,
    load_operating_threshold,
    load_tune_result,
    save_tune_result,
    write_operating_threshold,
)

CHAMPION_MODEL = "random_forest"


class SchemaMatchesTrainingDataTests(unittest.TestCase):
    """The API's allowed text answers must be exactly the answers in the data."""

    def test_text_choices_match_training_data(self):
        raw = load_raw_student_mat()
        checked = []
        for name, field in StudentFeatureRequest.model_fields.items():
            if get_origin(field.annotation) is not Literal:
                continue
            allowed = set(get_args(field.annotation))
            seen = set(raw[name].astype(str).unique())
            self.assertEqual(allowed, seen, f"{name}: API choices differ from data")
            checked.append(name)
        self.assertEqual(len(checked), 17)


class OperatingThresholdFileTests(unittest.TestCase):
    def test_champion_config_stores_operating_threshold(self):
        self.assertEqual(load_operating_threshold(DEFAULT_CHAMPION_CONFIG_PATH), 0.36)

    def test_missing_threshold_key_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "params.yaml"
            path.write_text("model_name: random_forest\n", encoding="utf-8")
            self.assertIsNone(load_operating_threshold(path))

    def test_out_of_range_threshold_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "params.yaml"
            path.write_text("operating_threshold: 1.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_operating_threshold(path)

    def test_resaving_search_result_keeps_saved_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.yaml"
            path.write_text("operating_threshold: 0.3\n", encoding="utf-8")
            result = TuneResult(
                model_name=CHAMPION_MODEL,
                tuner="grid",
                best_params={"classifier__max_depth": 8},
                best_score=0.55,
                scoring="pr_auc",
                n_candidates=8,
                cv_splits=3,
            )
            save_tune_result(result, path)
            self.assertEqual(load_operating_threshold(path), 0.3)
            self.assertEqual(load_tune_result(path)["model_name"], CHAMPION_MODEL)

    def test_missing_config_file_falls_back_to_default_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            threshold, source = load_configured_threshold(Path(tmp) / "absent.yaml")
        self.assertEqual(threshold, DEFAULT_PREDICT_THRESHOLD)
        self.assertEqual(source, "fallback_default")


class CatchTargetSelectionTests(unittest.TestCase):
    def setUp(self):
        self.curve = pd.DataFrame(
            [
                {"threshold": 0.2, "precision": 0.3, "recall": 0.90, "f1": 0.45,
                 "false_positives": 10, "false_positive_rate": 0.5,
                 "predicted_positive_rate": 0.8},
                {"threshold": 0.4, "precision": 0.5, "recall": 0.75, "f1": 0.60,
                 "false_positives": 5, "false_positive_rate": 0.25,
                 "predicted_positive_rate": 0.5},
                {"threshold": 0.6, "precision": 0.6, "recall": 0.50, "f1": 0.55,
                 "false_positives": 2, "false_positive_rate": 0.1,
                 "predicted_positive_rate": 0.3},
            ]
        )

    def test_picks_highest_cut_off_that_reaches_target(self):
        chosen = select_threshold_for_catch_target(self.curve, 0.70, n_positive=20)
        self.assertEqual(chosen["threshold"], 0.4)
        self.assertEqual(chosen["caught"], 15)
        self.assertAlmostEqual(chosen["false_alarms_per_catch"], 5 / 15)

    def test_unreachable_target_is_an_error(self):
        with self.assertRaises(ValueError):
            select_threshold_for_catch_target(self.curve, 0.95, n_positive=20)

    def test_invalid_target_is_an_error(self):
        with self.assertRaises(ValueError):
            select_threshold_for_catch_target(self.curve, 0.0, n_positive=20)

    def test_write_operating_threshold_keeps_other_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "params.yaml"
            path.write_text(
                "model_name: random_forest\ntuner: grid\nscoring: pr_auc\n"
                "best_score: 0.55\nbest_params:\n  classifier__max_depth: 8\n",
                encoding="utf-8",
            )
            write_operating_threshold(path, 0.36)
            self.assertEqual(load_operating_threshold(path), 0.36)
            payload = load_tune_result(path)
            self.assertEqual(payload["model_name"], "random_forest")
            self.assertEqual(payload["best_params"], {"classifier__max_depth": 8})


class OutOfFoldThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.split = load_split_for_training()
        cls.best_params = load_tune_result(DEFAULT_CHAMPION_CONFIG_PATH)["best_params"]

    def test_every_training_student_gets_one_out_of_fold_score(self):
        oof = out_of_fold_train_proba(CHAMPION_MODEL, self.best_params, self.split)
        self.assertEqual(len(oof), len(self.split.X_train))
        self.assertTrue(np.all((oof >= 0.0) & (oof <= 1.0)))

    def test_out_of_fold_scores_are_not_the_memorized_in_sample_scores(self):
        pipeline = fit_tuned_advanced_pipeline(
            CHAMPION_MODEL, self.best_params, self.split
        )
        in_sample = pipeline.predict_proba(self.split.X_train)[:, 1]
        oof = out_of_fold_train_proba(CHAMPION_MODEL, self.best_params, self.split)
        self.assertGreater(float(np.mean(np.abs(in_sample - oof))), 0.01)


if __name__ == "__main__":
    unittest.main()
