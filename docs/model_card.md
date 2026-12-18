# Model card — student risk champion

Educational portfolio artifact for the Student Performance (Mathematics) risk
classifier. **Not for real student decisions.**

## Model details

| Field | Value |
| --- | --- |
| Name | `student_risk_model` (MLflow) / `models/student_risk_pipeline.joblib` |
| Alias | `champion` |
| Task | Binary classification: `at_risk` where `G3 < 10` |
| Algorithm | Tuned Random Forest (`grid` search on train holdout) |
| Feature set | `v1` base attributes + engineered ratios (no `G1`/`G2`/`G3` at inference) |
| Framework | scikit-learn `Pipeline` (preprocess → classifier) |
| Owners | Portfolio / educational MLOps roadmap |

Best params (committed YAML): `configs/best_params_random_forest_grid.yaml`
(`n_estimators=100`, `max_depth=8`, `min_samples_leaf=1`).

## Intended use

- **In scope:** Demonstrate leak-safe training, final-holdout evaluation,
  threshold analysis, explainability, MLflow registry, FastAPI serving, and UI.
- **Out of scope:** Admission, grading, placement, discipline, aid, or any
  automated intervention affecting real students.

## Training data

- UCI Student Performance — Mathematics (`student-mat.csv`).
- Stratified 80/20 train/test (`random_state=42`).
- Target derived from `G3`; grade columns dropped before modeling.

## Metrics (documented estimates)

Phase 0 Random Forest baseline (outer test): at-risk F1 **0.511**.

Tuned RF + grid (default threshold 0.5): holdout F1 **≈ 0.500**.

OOF train-selected threshold **0.36** (5-fold OOF, ≥70% catch target): test F1 **≈ 0.622** (recall **0.885**, precision **0.479**).

Uncertainty (95% bootstrap, 1,000 resamples, outer test n=79): F1 **0.48–0.74**,
PR-AUC **0.43–0.80**. The F1 interval contains the Phase 0 baseline (0.511), so
the gain over it is not statistically established.

Bake-off vs tuned XGBoost (same protocol): XGB selected-threshold test F1
**0.500** — RF remains champion. LightGBM fit/predict tests skip on Windows
(`LGBM_DatasetSetField` native access violation) and run on Linux CI (`ubuntu-latest`).

These figures are small-sample estimates on a public dataset and must not be
treated as production performance.

## Ethical considerations

- Features include demographic and socioeconomic proxies. Slice metrics by
  `sex` / `address` / `school` are reported under `reports/fairness_slices.csv`
  for transparency; this is **not** a formal fairness audit or mitigation.
  Slices carry bootstrap intervals and a `stable` flag; slices with n < 30 or
  fewer than 10 at-risk students (`sex=M`, `address=R`, `school=MS`) are unstable.
- Calibration on the outer test set is summarized in
  `reports/calibration_reliability.csv` (Brier ≈ 0.196).
- Predictions can be wrong; false positives/negatives both carry cost.
- Serving rejects grade leakage columns (`G1`/`G2`/`G3`) in API requests.

## Caveats and recommendations

- Prefer train-selected operating thresholds over a blind 0.5 cutoff when
  comparing to Phase 0.
- Re-fit and re-register before treating any alias as current.
- Keep educational disclaimer visible in README and UI contexts.

## Governance and monitoring

- **Provenance:** every MLflow run logs the dataset SHA-256, git commit
  (with a `git_dirty` tag) and a hash of the train/test row ids.
- **Integrity:** the joblib model is hashed and compared with its recorded
  SHA-256 before loading; `/health` reports `artifact_sha256` and
  `artifact_verified`. A model with no recorded hash still loads but is shown
  as unverified. Models loaded from the MLflow registry are not hash-checked.
- **Drift:** `configs/drift_reference.json` holds training means, category
  frequencies and missingness. `/predict` returns `drift_flag` and
  `drift_features` for unusual inputs (advisory; it does not change the
  prediction). Flags are noisy on 316 training rows (about 4% of normal
  held-out rows are flagged).

## Serving

- FastAPI: `GET /health`, `POST /predict` (response includes `model_version`,
  `requires_human_review` = true, `limitations`, and `top_contributions` top 5
  signed local SHAP values; the saved operating threshold is the default cut-off)
- UI: Next.js Early Signal dashboard (shows safeguards, drift check, and local SHAP drivers)
- Containers: `docker compose up --build` (mount local `models/`; API and UI both run as non-root uid `1001`)
