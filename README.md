# Student Performance Risk — Explainable ML

[![CI](https://github.com/ashmax77/student-performance-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/ashmax77/student-performance-ml/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Dataset](https://img.shields.io/badge/dataset-UCI%20Student%20Performance-informational)](https://archive.ics.uci.edu/dataset/320/student%2Bperformance)

Early-warning classifier for academically at-risk students on the UCI Student Performance (Mathematics) dataset — with leak-safe training, threshold analysis, SHAP explainability, fairness slices, MLflow registry, FastAPI serving, and a Next.js risk UI.

> **Human oversight required.** Predictions must not drive automatic decisions about students. This is a decision-support / portfolio prototype only.

### TL;DR for reviewers

| Item | Value |
| --- | --- |
| **Task** | Binary `at_risk` where final grade `G3 < 10` |
| **Champion** | Tuned Random Forest (`grid` on train holdout) |
| **Operating threshold** | **0.36** (5-fold OOF train, ≥70% catch target; stored in champion YAML) |
| **Outer-test F1 @ 0.36** | **0.622** (recall **0.885**, beats Phase 0 RF F1 **0.511**) |
| **Outer-test F1 @ 0.5** | 0.500 |
| **Leakage rule** | No `G1` / `G2` / `G3` in model inputs |
| **Explainability** | TreeSHAP mean \|SHAP\| + permutation importance |
| **Serving** | FastAPI `/predict` + Next.js “Early Signal” UI + Docker Compose |

```bash
git clone https://github.com/ashmax77/student-performance-ml.git
cd student-performance-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/fetch_student_mat.py
python -m unittest discover -s tests -v
```

---

## Why this project

The goal is a **reproducible ML system**, not a one-off notebook bake-off: stratified holdout, pipelines fit on train only, imbalance handling, multi-tuner search, final-holdout evidence, explanations, tracking, and a path to an API + UI.

Research questions this repo answers with committed artifacts:

- Which features drive at-risk predictions (global SHAP / permutation)?
- Does XGBoost beat Random Forest under the same protocol?
- How does the decision threshold change false positives and F1?
- Do metrics look stable across simple demographic slices?
- Are predicted probabilities roughly calibrated on the outer test set?

---

## Key results

### Champion (outer test)

| Setting | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF + grid @ threshold **0.5** | 0.61 | 0.42 | 0.500 | 0.764 | 0.602 |
| RF + grid @ threshold **0.36** (5-fold OOF, 70% catch target) | 0.48 | 0.88 | **0.622** | 0.764 | 0.602 |
| Phase 0 RF baseline @ 0.5 | 0.57 | 0.46 | 0.511 | 0.692 | — |

Reproduce:

```bash
python scripts/run_final_holdout.py --save-csv --save-figures
python scripts/run_threshold_analysis.py --catch-target 0.70 --save-threshold --save-csv
```

Artifacts: [`reports/final_holdout_metrics.csv`](reports/final_holdout_metrics.csv), [`reports/threshold_selected.csv`](reports/threshold_selected.csv), figures under [`reports/figures/`](reports/figures/).

### Bake-off (RF vs XGBoost)

Same protocol: train-holdout search (PR-AUC), then outer-test F1 at a **train-selected** F1 threshold.

| Model | CV PR-AUC | Test F1 @ 0.5 | Selected t | Test F1 @ selected |
| --- | ---: | ---: | ---: | ---: |
| **random_forest** (grid) | 0.557 | 0.500 | **0.45** | **0.607** |
| xgboost (grid) | 0.551 | 0.533 | 0.55 | 0.500 |

**Champion remains Random Forest.** LightGBM hits a native C++ access violation (`LGBM_DatasetSetField`) on Windows during `fit()`, so LightGBM tuning and `tests/test_advanced_models.py::test_lightgbm_fit_on_train_predicts_test` skip on Windows and run on Linux CI (`ubuntu-latest`). Summary: [`reports/bakeoff_holdout_summary.csv`](reports/bakeoff_holdout_summary.csv).

### Phase 0 baseline (to beat)

Fixed stratified 80/20; features exclude `G1`, `G2`, `G3`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.696 | 0.571 | 0.308 | 0.400 | 0.715 |
| Random Forest | 0.709 | 0.571 | 0.462 | **0.511** | 0.692 |

These are small-sample estimates on a public dataset — not evidence for real educational decisions.

---

## Explainability

Explanations are a first-class output of the pipeline (`src/student_risk/explain.py`), not a notebook afterthought.

| Layer | Method | What it answers |
| --- | --- | --- |
| **Global** | SHAP `TreeExplainer` → mean \|SHAP\| | Which features matter most across the evaluation set? |
| **Model-agnostic check** | sklearn permutation importance | Does importance ranking hold when features are shuffled? |

| **Local** | `explain_local_shap` → `/predict` `top_contributions` | Which top 5 features pushed *this* student's risk score up or down? |

On the champion RF, top global SHAP drivers include prior **failures**, **absences**, and related engineered ratios (e.g. `study_goout_ratio`). Per-prediction signed SHAP contributions are returned by `/predict` (`top_contributions`) and displayed in the UI. Full rankings:

- [`reports/shap_importance_random_forest_grid.csv`](reports/shap_importance_random_forest_grid.csv)
- [`reports/permutation_importance_random_forest_grid.csv`](reports/permutation_importance_random_forest_grid.csv)

![SHAP mean absolute importance](reports/figures/shap_importance_random_forest_grid.png)

![Permutation importance](reports/figures/permutation_importance_random_forest_grid.png)

```bash
python scripts/run_explainability.py
```

**Reading tip:** Global bars explain the *model* across the dataset, while `top_contributions` in `/predict` and the UI shows the top 5 signed SHAP values for a single student. Local values explain how the model scored those inputs, not causality.

---

## Fairness slices & calibration

Illustrative diagnostics on the champion RF @ threshold **0.36** — **not** a formal fairness audit.

| Artifact | Path |
| --- | --- |
| Slice metrics (`sex`, `address`, `school`) | [`reports/fairness_slices.csv`](reports/fairness_slices.csv) |
| Reliability bins + Brier | [`reports/calibration_reliability.csv`](reports/calibration_reliability.csv) |
| Calibration curve | [`reports/figures/calibration_curve_champion.png`](reports/figures/calibration_curve_champion.png) |

Outer-test Brier ≈ **0.196**. Every slice now carries 95% bootstrap intervals (1,000 resamples) for F1 and PR-AUC, plus a `stable` flag: a slice with fewer than 30 students or fewer than 10 at-risk students is marked **unstable**. Unstable slices at 0.36: `sex=M` (9 at-risk), `address=R` (n=20), `school=MS` (n=10). Treat their metrics as anecdotes, not findings.

With only 79 test students the uncertainty is large: overall F1 **0.62 (95% CI 0.48–0.74)** and PR-AUC **0.60 (0.43–0.80)**. The CI for F1 contains the Phase 0 baseline (0.511), so the improvement over it is suggestive, not proven.

![F1 by slice with 95% bootstrap intervals](reports/figures/fairness_slice_f1_ci.png)

```bash
python scripts/run_fairness_calibration.py --save-csv --save-figures   # add --n-boot N to change resamples
```

### API response safeguards

Every `/predict` response also carries `model_version`, `requires_human_review` (always `true`), a `limitations` string, and `top_contributions` (top 5 signed local SHAP drivers), and the UI shows them next to the score. Categorical inputs are validated against the training data's allowed values, and the default threshold comes from the champion YAML (`operating_threshold`).

---

## Artifact governance & drift check

| Control | What it does | Where |
| --- | --- | --- |
| **Run provenance** | Each MLflow run logs `dataset_sha256`, `git_commit`, `split_index_hash` (plus `git_dirty` tag), so a result can be traced to exact data, code and train/test rows. | `src/student_risk/governance.py`, `tracking.py` |
| **Verified model loading** | The joblib file's SHA-256 is checked against `models/<file>.joblib.sha256` (or `STUDENT_RISK_JOBLIB_SHA256`) **before** it is unpickled. A mismatch refuses to load. No recorded hash → loads but `/health` shows `artifact_verified: false`; set `STUDENT_RISK_REQUIRE_HASH=1` to make that an error. | `serving.py` |
| **Drift check** | Training means, spreads, category frequencies and missingness are saved in [`configs/drift_reference.json`](configs/drift_reference.json). `/predict` flags unusual inputs (`drift_flag`, `drift_features`); `check_batch_drift` compares a batch of requests. Advisory only. | `src/student_risk/drift.py` |

```bash
python scripts/seal_artifacts.py        # write the joblib .sha256 + drift reference, print provenance
python scripts/run_drift_evidence.py    # reproduce the chart below
```

![Drift check evidence](reports/figures/drift_check_evidence.png)

On the 79 held-out rows the per-request check flags **4%** of normal rows (false alarms) versus **57%** with age +4 years, **23%** with absences ×3+10, and **66%** when age, absences and failures are all shifted. A population shift like "all students female" is **not** visible per request (4%) but the batch check catches it. Rare-but-valid 1–5 ratings (e.g. `Dalc=5`) are checked by range only, so they are not flagged. Figures: [`reports/drift_check_evidence.csv`](reports/drift_check_evidence.csv).

> **Limits.** Hashes prove a file is unchanged since it was recorded, not that it is correct; the sidecar must be stored somewhere an attacker cannot also edit. Only the joblib path is hash-checked: a model loaded from the MLflow registry is not. The drift check uses simple z-score / range rules on 316 training rows and will raise false alarms on rare-but-valid inputs.

---

## Architecture

```mermaid
flowchart LR
  dataset[StudentDataset]
  eda[DataValidationAndEDA]
  split[TrainTestSplit]
  prep[PreprocessingPipeline]
  feats[FeatureEngineering]
  train[ModelTrainingAndCV]
  optuna[HyperparameterOptimization]
  testEval[FinalTestEvaluation]
  shap[SHAPExplainability]
  registry[ModelRegistry]
  api[FastAPIInference]
  dash[StudentRiskDashboard]

  dataset --> eda --> split --> prep --> feats --> train --> optuna --> testEval --> shap --> registry --> api --> dash
```

**Design principles**

- **Anti-leakage:** preprocess / resample / select **inside** training folds only; never fit on the outer test set before evaluation.
- **Prediction-time features:** engineered ratios and bins use attributes available without period grades.
- **OOF train-selected threshold:** operating point chosen on 5-fold out-of-fold training predictions (70% catch target → `0.36`), stored in the champion YAML and scored once on the held-out test set.
- **Single champion path:** best-params YAML → refit → joblib / MLflow `models:/student_risk_model@champion` → API / UI.

Model card (intended use, metrics, ethics): [`docs/model_card.md`](docs/model_card.md).

---

## What’s included

| Capability | Where to look |
| --- | --- |
| Leak-safe data + EDA | `src/student_risk/data.py`, `scripts/run_eda.py` |
| Stratified split + preprocessor + feature `v1` | `split.py`, `preprocess.py`, `features.py` |
| Baselines, CV, imbalance (weights / optional SMOTE) | `models.py`, `evaluate.py`, `scripts/run_baseline_cv.py` |
| RF / XGBoost / LightGBM + Grid/Random/Halving/Bayes/Optuna | `tuning.py`, `scripts/run_hyperparameter_search.py` |
| Final holdout, thresholds, eval figures | `scripts/run_final_holdout.py`, `run_threshold_analysis.py` |
| SHAP + permutation | `explain.py`, `scripts/run_explainability.py` |
| Fairness slices + calibration | `fairness.py`, `scripts/run_fairness_calibration.py` |
| MLflow tracking + registry | `tracking.py`, `scripts/run_mlflow_train.py` |
| Artifact hashes + drift check | `governance.py`, `drift.py`, `scripts/seal_artifacts.py` |
| FastAPI serving | `api/main.py`, `serving.py` |
| Next.js risk UI | `frontend/` |
| Docker + CI | `docker-compose.yml`, `.github/workflows/ci.yml` |

---

## Dataset

**[Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance)** (UCI) — Mathematics file `student-mat.csv` (395 students).

| Item | Detail |
| --- | --- |
| Original target | `G3` (final grade, 0–20) |
| Modeling target | `at_risk = 1` if `G3 < 10`, else `0` |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Fetch helper | `python scripts/fetch_student_mat.py` (unwraps nested UCI zip → `data/student-mat.csv`) |

Attributes cover demographic, family, school, social, and study factors. **`G1` / `G2` / `G3` are excluded from features** so the task stays realistic for early warning.

---

## Quick start

### 1. Environment

```bash
git clone https://github.com/ashmax77/student-performance-ml.git
cd student-performance-ml
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python scripts/fetch_student_mat.py
python -m unittest discover -s tests -v
```

### 2. Core analysis path (optional, regenerates reports)

```bash
python scripts/run_eda.py
python scripts/run_baseline_cv.py --save-csv
python scripts/run_hyperparameter_search.py --save-csv --save-best
python scripts/run_final_holdout.py --save-csv --save-figures
python scripts/run_threshold_analysis.py --save-csv
python scripts/run_explainability.py
python scripts/run_fairness_calibration.py --save-csv --save-figures
```

Defaults use a modest search budget. Champion params live in [`configs/best_params_random_forest_grid.yaml`](configs/best_params_random_forest_grid.yaml).

### 3. MLflow (optional)

```bash
python scripts/run_mlflow_train.py
mlflow ui --backend-store-uri mlruns
```

### 4. API + UI

```bash
# terminal 1 — API (joblib fallback if no local MLflow champion)
uvicorn api.main:app --reload
# docs: http://127.0.0.1:8000/docs

# terminal 2 — UI
cd frontend
cp .env.example .env.local   # optional; defaults to http://127.0.0.1:8000
npm install
npm run dev
# open http://127.0.0.1:3000
```

### 5. Docker

Requires a local `models/student_risk_pipeline.joblib` (gitignored) for the joblib load path. Both containers (`docker/Dockerfile.api` and `docker/Dockerfile.frontend`) run as non-root uid/gid `1001`:

```bash
docker compose up --build
# API  http://127.0.0.1:8000/docs
# UI   http://127.0.0.1:3000
```

---

## Project structure

```text
student-performance-ml/
├── data/                      # Raw CSV (fetched locally; not committed)
├── notebooks/                 # Phase 0 exploratory baseline
├── scripts/                   # Reproducible CLIs (EDA → XAI → fairness → MLflow)
├── src/student_risk/          # Library: data → … → explain → fairness → tracking → serving
├── configs/                   # Committed best-params YAML
├── api/                       # FastAPI inference service
├── frontend/                  # Next.js “Early Signal” dashboard
├── reports/                   # Metrics CSVs + figures (committed evidence)
├── docs/                      # Model card and design notes
├── models/                    # Saved pipelines (gitignored)
├── mlruns/                    # Local MLflow store (gitignored contents)
├── tests/                     # Unit + workflow tests (CI)
├── docker/                    # API + frontend Dockerfiles
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Reports catalog

| Artifact | Produced by |
| --- | --- |
| [`reports/figures/`](reports/figures/) EDA + eval + SHAP plots | `run_eda.py`, `run_final_holdout.py --save-figures`, `run_explainability.py` |
| `reports/baseline_*.csv` | `run_baseline_cv.py --save-csv` |
| `reports/tuner_comparison.csv` | `run_hyperparameter_search.py --save-csv` |
| `reports/final_holdout_metrics.csv` | `run_final_holdout.py --save-csv` |
| `reports/threshold_*.csv` | `run_threshold_analysis.py --save-csv` |
| `reports/shap_importance_*.csv`, `permutation_importance_*.csv` | `run_explainability.py` |
| `reports/fairness_slices.csv`, `calibration_reliability.csv` | `run_fairness_calibration.py` |
| `reports/bakeoff_holdout_summary.csv` | `run_model_matrix.py` |

Evaluation figures worth opening first: confusion matrix, learning curve, threshold FP tradeoff, SHAP / permutation bars, calibration curve — all under [`reports/figures/`](reports/figures/).

---

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost, LightGBM, Optuna, scikit-optimize, PyYAML, SHAP, MLflow, FastAPI, Uvicorn, Next.js, Docker, GitHub Actions, Joblib, Jupyter.

---

## Limitations

- Risk label is fixed at `G3 < 10`. Threshold analysis is implemented; cost-sensitive or fully calibrated operating points may still change decisions.
- The dataset is small and includes demographic / socioeconomic proxies. Slice metrics are illustrative only; no formal fairness mitigation or external validation is claimed.
- Champion metrics are documented estimates for portfolio review, not production SLA.
- Portuguese (`student-por`) / merged-student experiments remain reserved for later work.

---

## Educational-use disclaimer

This is an educational machine-learning project on a limited public dataset. It must **not** be used for real decisions about admission, grading, placement, discipline, financial aid, or access to opportunities. Predictions must not trigger automatic interventions. The model may be inaccurate or biased and must not replace qualified human judgment.

---

## License

Educational and portfolio use. Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
