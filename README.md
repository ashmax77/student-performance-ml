# Advanced Student Performance Prediction & Explainable AI

An early-warning, decision-support prototype that identifies academically at-risk students and explains the factors behind each prediction.

This repository is evolving from a Phase 0 notebook baseline into a **reproducible machine-learning system** spanning classical ML, explainable AI, and MLOps — suitable as a primary portfolio project for traditional ML Engineering internship applications.

> **Human oversight required.** Predictions must not drive automatic decisions about students. This is a decision-support prototype only.

## Objective

Develop a binary early-warning classifier that flags students at risk of failing a Mathematics course and surfaces feature-level explanations for each prediction.

The target is derived from the final grade:

- `0` — Not at risk: final grade (`G3`) is 10 or above
- `1` — At risk: final grade (`G3`) is below 10

## Why this project

Rather than stopping at a Logistic Regression vs Random Forest comparison, the roadmap turns that baseline into a complete system: leak-safe pipelines, imbalance handling, hyperparameter search, explainability, experiment tracking, serving, and a risk dashboard.

Research questions under investigation:

- Which features contribute most to identifying academically at-risk students?
- Does XGBoost (or LightGBM) outperform Random Forest?
- Does handling class imbalance improve recall of the at-risk class?
- How does changing the classification threshold affect false positives?
- Are the model's predictions reliable across different student groups?

## Dataset

**Student Performance** (UCI Machine Learning Repository).

- Dataset page: https://archive.ics.uci.edu/dataset/320/student+performance
- Primary file: `data/student-mat.csv` (Mathematics)
- Records: 395 students
- Original target: `G3` (final grade, 0–20)
- License: This dataset is licensed under a [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

Attributes cover demographic, family, educational, social, attendance, and study-related factors.

> **Leakage control:** `G1` and `G2` (period grades) strongly correlate with `G3`. The primary early-risk experiment excludes `G1`, `G2`, and `G3` from model inputs so the task stays realistic for early warning.

## Current status

### Phase 0 — notebook baseline (implemented)

End-to-end notebook workflow in [`notebooks/book.ipynb`](notebooks/book.ipynb):

- Load Mathematics data, integrity checks, EDA
- Create leakage-safe `at_risk` target
- Train Logistic Regression and Random Forest via scikit-learn pipelines
- Compare metrics and save the selected pipeline with Joblib

### Phase 1 — data load and EDA (implemented)

- Leak-safe helpers in [`src/student_risk/data.py`](src/student_risk/data.py) (`prepare_modeling_frame`, `get_features_and_target`)
- Reproducible EDA via [`scripts/run_eda.py`](scripts/run_eda.py) → figures in [`reports/figures/`](reports/figures/)
- Tests in [`tests/test_data.py`](tests/test_data.py) and [`tests/test_workflow.py`](tests/test_workflow.py)

### Phase 2 — Train/Test Split → Preprocessing → FeatureEngineering (implemented)

Branch: `feat/preprocess-and-features`

| Node | Implementation |
| --- | --- |
| **Train/Test Split** | [`src/student_risk/split.py`](src/student_risk/split.py) — stratified 80/20, `random_state=42` |
| **Preprocessing** | [`src/student_risk/preprocess.py`](src/student_risk/preprocess.py) — `build_preprocessor()` (impute, scale, one-hot); **fit on train only** |
| **FeatureEngineering** | [`src/student_risk/features.py`](src/student_risk/features.py) — prediction-time ratios/bins (**no grades**); versioned list `FEATURE_SET_VERSION = "v1"` / `FEATURE_NAMES_V1` |

### Phase 3 — ModelTrainingAndCV + imbalance (implemented)

Branch: `feat/baseline-and-cv-training`

| Node | Implementation |
| --- | --- |
| **Baseline models** | [`src/student_risk/models.py`](src/student_risk/models.py) — Dummy, Logistic Regression, Random Forest through engineered features → split → preprocessor |
| **Validation** | [`src/student_risk/evaluate.py`](src/student_risk/evaluate.py) — stratified K-Fold; full pipeline cloned per fold so preprocess/SMOTE fit on fold-train only (never outer test) |
| **Class imbalance** | Default `class_weight="balanced"`; optional fold-local SMOTE via `imblearn` pipeline (`use_smote=True`) |
| **Comparison** | [`scripts/run_baseline_cv.py`](scripts/run_baseline_cv.py) — CV + holdout tables vs Phase 0 RF F1 **0.511**; CSVs under [`reports/`](reports/) |

### Phase 4 — advanced models + hyperparameter search (implemented)

Branch: `feat/advanced-models-optuna`

| Node | Implementation |
| --- | --- |
| **Advanced models** | [`src/student_risk/models.py`](src/student_risk/models.py) — Random Forest, XGBoost, LightGBM; imbalance via `scale_pos_weight` / `is_unbalance` (no SMOTE+weights stacking) |
| **Shared tuners** | [`src/student_risk/tuning.py`](src/student_risk/tuning.py) — Grid, Random, Halving Grid/Random, Bayes (`skopt`), Optuna over the same param spaces |
| **YAML persistence** | Best params → [`configs/`](configs/) (`best_params_<model>_<tuner>.yaml`); optional mirror under `experiments/` (gitignored) |
| **Comparison CLI** | [`scripts/run_hyperparameter_search.py`](scripts/run_hyperparameter_search.py) — train-holdout-only tuner × model matrix; optional CSV + best YAML |

### Phase 5 — final holdout, thresholds, explainability (implemented)

Branch: `feat/explainability-shap`

| Node | Implementation |
| --- | --- |
| **Final test evaluation** | [`src/student_risk/evaluate.py`](src/student_risk/evaluate.py) — load best-params YAML → refit on train → outer-test metrics vs Phase 0 RF F1 **0.511**; CLI [`scripts/run_final_holdout.py`](scripts/run_final_holdout.py) |
| **Threshold analysis** | Train-selected operating threshold (F1 by default), scored once on test; FP/F1 sweep figure; CLI [`scripts/run_threshold_analysis.py`](scripts/run_threshold_analysis.py) |
| **Evaluation figures** | Confusion matrix (outer test), learning curve (train CV), threshold FP tradeoff → [`reports/figures/`](reports/figures/) via `--save-figures` |
| **Explainability** | [`src/student_risk/explain.py`](src/student_risk/explain.py) — TreeExplainer mean \|SHAP\| + sklearn permutation importance; CLI [`scripts/run_explainability.py`](scripts/run_explainability.py) |
| **Reports** | Metrics CSVs under [`reports/`](reports/); EDA / eval / SHAP figures under [`reports/figures/`](reports/figures/) (committed) |

Example (tuned RF + grid, default config): default-threshold holdout F1 **0.500** (vs 0.511); train-selected threshold **0.45** → test F1 **0.607**. Top drivers: prior failures / absences (SHAP) and `failures` / `study_goout_ratio` (permutation).

### Phase 6 — MLflow tracking + model registry (implemented)

Branch: `feat/mlflow-registry`

| Node | Implementation |
| --- | --- |
| **Experiment tracking** | [`src/student_risk/tracking.py`](src/student_risk/tracking.py) — log final-holdout params (YAML), metrics vs Phase 0 F1 **0.511**, tags for model/tuner/threshold |
| **Artifact logging** | Sklearn pipeline via `mlflow.sklearn.log_model`, best-params YAML, key report CSVs/figures attached to the run |
| **Model registry** | Register as `student_risk_model` with alias `champion` (`models:/student_risk_model@champion`) for later serving |
| **CLI** | [`scripts/run_mlflow_train.py`](scripts/run_mlflow_train.py) — one reproducible command for holdout + tracking + registry |
| **Local layout** | Default file store under `mlruns/` (gitignored contents, `.gitkeep` kept); bare paths normalized to `file://` URIs |

Browse local runs:

```bash
python scripts/run_mlflow_train.py
mlflow ui --backend-store-uri mlruns
```

### Phase 7 — FastAPI model serving (implemented)

Branch: `feat/fastapi-serving`

| Node | Implementation |
| --- | --- |
| **Load champion** | [`src/student_risk/serving.py`](src/student_risk/serving.py) + [`api/main.py`](api/main.py) — prefer `models:/student_risk_model@champion`, fall back to `models/student_risk_pipeline.joblib` |
| **Predict API** | `POST /predict` — v1 base features (no `G1`/`G2`/`G3`), server-side engineering, returns class + probability; optional `threshold` (e.g. **0.45**) |
| **Health / meta** | `GET /health` and `GET /meta` — loaded status, source, URI, registry alias/version |

```bash
uvicorn api.main:app --reload
# GET  http://127.0.0.1:8000/health
# POST http://127.0.0.1:8000/predict
# docs http://127.0.0.1:8000/docs
```

### Phase 8 — Next.js student risk UI (implemented)

Branch: `feat/risk-dashboard`

| Node | Implementation |
| --- | --- |
| **App shell** | [`frontend/`](frontend/) — Next.js App Router “Early Signal” UI; proxies FastAPI via `/api/backend/health` and `/api/backend/predict` |
| **Predict form** | v1 base features only (no `G1`/`G2`/`G3`); optional threshold (default **0.45**) |
| **Result view** | At-risk class, probability, threshold, plus live model meta from `/health` |

```bash
# terminal 1 — API
uvicorn api.main:app --reload

# terminal 2 — UI
cd frontend
cp .env.example .env.local   # optional; defaults to http://127.0.0.1:8000
npm install
npm run dev
# open http://127.0.0.1:3000
```

### Advanced-model bake-off (RF vs XGBoost; LightGBM noted)

Ran a fuller train-holdout search (`grid` + `optuna`, PR-AUC) via [`scripts/run_model_matrix.py`](scripts/run_model_matrix.py). Outer-test decision uses **train-selected F1 threshold**.

| Model | CV PR-AUC | Test F1 @ 0.5 | Selected t | Test F1 @ selected | Beats Phase 0? |
| --- | ---: | ---: | ---: | ---: | --- |
| **random_forest** (grid) | 0.557 | 0.500 | **0.45** | **0.607** | Yes |
| xgboost (grid) | 0.551 | 0.533 | 0.55 | 0.500 | No |

**Champion stays Random Forest** (joblib / registry unchanged). LightGBM grid search hit a native access-violation on this Windows host and was skipped; CI Linux may still exercise it. Summary: [`reports/bakeoff_holdout_summary.csv`](reports/bakeoff_holdout_summary.csv).

### Fairness slices + calibration (champion RF @ 0.45)

| Artifact | Path |
| --- | --- |
| Slice metrics (`sex`, `address`, `school`) | [`reports/fairness_slices.csv`](reports/fairness_slices.csv) |
| Reliability bins + Brier | [`reports/calibration_reliability.csv`](reports/calibration_reliability.csv) |
| Calibration figure | [`reports/figures/calibration_curve_champion.png`](reports/figures/calibration_curve_champion.png) |

CLI: `python scripts/run_fairness_calibration.py --save-csv --save-figures`. Outer-test Brier ≈ **0.196**. Slice F1 varies (e.g. higher for rural `address=R` than urban on this small holdout) — illustrative only, not a formal audit.

### Phase 9 — Docker + CI (implemented)

Branch: `feat/docker-ci`

| Node | Implementation |
| --- | --- |
| **API image** | [`docker/Dockerfile.api`](docker/Dockerfile.api) — FastAPI + `requirements-serve.txt` |
| **Frontend image** | [`docker/Dockerfile.frontend`](docker/Dockerfile.frontend) — Next.js standalone build |
| **Compose** | [`docker-compose.yml`](docker-compose.yml) — API `:8000` + UI `:3000` (mount `./models` for joblib) |
| **CI** | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Python unit tests + frontend lint/build on PRs |

```bash
# requires local models/student_risk_pipeline.joblib (gitignored)
docker compose up --build
# API  http://127.0.0.1:8000/docs
# UI   http://127.0.0.1:3000
```

### Phase 0 baseline (documented — to beat)

Fixed stratified 80/20 split; features exclude `G1`, `G2`, and `G3`:

| Model | Accuracy | Precision (at risk) | Recall (at risk) | F1 (at risk) | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.696 | 0.571 | 0.308 | 0.400 | 0.715 |
| Random Forest | 0.709 | 0.571 | 0.462 | **0.511** | 0.692 |

Random Forest was selected for the initial saved artifact (`models/student_risk_pipeline.joblib`, gitignored) because of stronger at-risk recall and F1, plus better five-fold training CV summary. These are estimates on a small public dataset — not evidence for real educational decisions.

The Portuguese dataset and merged-student analysis remain reserved for later experiments.

## Target architecture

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

**Anti-leakage rule:** apply preprocessing, resampling, and feature selection **only within training folds** — never fit them on the full dataset or the held-out test set before evaluation.

## Planned system components

| Component | Proposed implementation | Status |
| --- | --- | --- |
| Data analysis | EDA, missing values, correlations, outlier analysis | Phase 1 (script + figures) |
| Train / test split | Stratified holdout (`random_state=42`) | Phase 2 (done) |
| Preprocessing | Scikit-learn `Pipeline`, `ColumnTransformer` (impute, scale, one-hot; fit on train only) | Phase 2 (done) |
| Feature engineering | Academic and behavioural features available at prediction time (no grades); versioned feature list `v1` | Phase 2 (done) |
| Baseline models | Dummy Classifier, Logistic Regression, Random Forest | Phase 3 (done) |
| Advanced models | Random Forest, XGBoost, LightGBM | Phase 4 (done) |
| Class imbalance | Class weighting, SMOTE where appropriate (fold-train only) | Phase 3 (done) |
| Validation | Stratified K-Fold with pipeline inside folds | Phase 3 (done) |
| Hyperparameter tuning | Grid / Random / Halving / Bayes / Optuna + YAML best params | Phase 4 (done) |
| Explainable AI | SHAP (TreeExplainer), permutation importance | Phase 5 (done) |
| Model evaluation | Precision, recall, F1, PR-AUC, ROC-AUC + threshold analysis + final holdout | Phase 5 (done) |
| Experiment tracking | Official MLflow (local `mlruns/` + Model Registry alias) | Phase 6 (done) |
| Model serving | FastAPI (`/predict`, `/health`) + champion load | Phase 7 (done) |
| Frontend | Next.js “Early Signal” risk UI | Phase 8 (done) |
| Deployment | Docker Compose + GitHub Actions CI | Phase 9 (done) |

## Evidence to publish on GitHub

Published so far:

- Baseline / tuner / final-holdout / threshold comparison tables (vs Phase 0 F1 **0.511**)
- Confusion matrix, learning curve, and threshold FP-tradeoff figures
- SHAP and permutation-importance bar charts + CSVs
- Reproducible CLIs under `scripts/` and library code under `src/student_risk/`

Model card: [`docs/model_card.md`](docs/model_card.md).

### Reports catalog

| Artifact | Source |
| --- | --- |
| [`reports/figures/`](reports/figures/) EDA plots (`target_balance`, `missingness`, …) | `scripts/run_eda.py` |
| `reports/baseline_*.csv` | `scripts/run_baseline_cv.py --save-csv` |
| `reports/tuner_comparison.csv` | `scripts/run_hyperparameter_search.py --save-csv` |
| `reports/final_holdout_metrics.csv` | `scripts/run_final_holdout.py --save-csv` |
| `reports/figures/confusion_matrix_*.png`, `learning_curve_*.png`, `threshold_fp_tradeoff_*.png` | `scripts/run_final_holdout.py --save-figures` |
| `reports/threshold_curve_*.csv`, `threshold_selected.csv` | `scripts/run_threshold_analysis.py --save-csv` |
| `reports/shap_importance_*.csv`, `permutation_importance_*.csv` | `scripts/run_explainability.py` |
| `reports/figures/shap_importance_*.png`, `permutation_importance_*.png` | `scripts/run_explainability.py` |

## Project structure

```text
ML01-intern/
├── data/                      # Dataset files (raw CSV excluded from Git)
├── notebooks/                 # Phase 0 EDA and baseline training
├── scripts/                   # CLIs: EDA, baseline CV, tuning, final holdout, thresholds, XAI
├── src/student_risk/          # data → … → tracking → serving (Phases 1–7)
├── configs/                   # Committed best-params YAML from hyperparameter search
├── api/                       # FastAPI inference service (Phase 7)
├── frontend/                  # Next.js risk dashboard (Phase 8)
├── experiments/               # Local Optuna / run artifacts (gitignored contents)
├── reports/                   # Metrics CSVs + figures/ (EDA + SHAP/permutation)
├── docs/                      # Model card and design notes
├── models/                    # Saved model artifacts (gitignored)
├── mlruns/                    # Local MLflow file store (gitignored contents)
├── tests/                     # Unit + workflow smoke tests
├── .github/workflows/         # CI (Phase 9)
├── docker/                    # Dockerfiles (Phase 9)
├── docker-compose.yml         # Local API + UI stack
├── .gitignore
├── README.md
└── requirements.txt
```

## Tech stack

**In use (Phases 0–9):** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, imbalanced-learn, XGBoost, LightGBM, Optuna, scikit-optimize, PyYAML, SHAP, MLflow, FastAPI, Uvicorn, Next.js, Docker, GitHub Actions, Joblib, Jupyter.

## Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/ML01-intern.git
cd ML01-intern
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch Jupyter and open `notebooks/book.ipynb`:

```bash
jupyter notebook
```

Run EDA (writes figures under `reports/figures/`):

```bash
python scripts/run_eda.py
```

Run baseline CV + holdout comparison vs Phase 0 RF F1 **0.511**:

```bash
python scripts/run_baseline_cv.py
python scripts/run_baseline_cv.py --save-csv
```

Run Phase 4 hyperparameter search on the **train holdout only** (outer test untouched):

```bash
python scripts/run_hyperparameter_search.py
python scripts/run_hyperparameter_search.py --models xgboost,lightgbm --tuners optuna,bayes --save-csv --save-best
```

Defaults use a small search budget (`--n-iter` / `--n-trials` = 4). Winner YAML lands under `configs/`; optional CSV under `reports/tuner_comparison.csv`.

Run Phase 5 final holdout, threshold analysis, and explainability (default config: `configs/best_params_random_forest_grid.yaml`):

```bash
python scripts/run_final_holdout.py --save-csv --save-figures
python scripts/run_threshold_analysis.py --save-csv
python scripts/run_explainability.py
```

Run Phase 6 MLflow tracking + registry (writes under local `mlruns/`):

```bash
python scripts/run_mlflow_train.py
python scripts/run_mlflow_train.py --no-register
mlflow ui --backend-store-uri mlruns
```

Run Phase 7 FastAPI serving (joblib fallback by default if no local registry):

```bash
uvicorn api.main:app --reload
```

Run Phase 8 Next.js UI (API must be running):

```bash
cd frontend
npm install
npm run dev
```

Run Phase 9 with Docker (mounts local `models/` for the joblib champion):

```bash
docker compose up --build
```

Run automated checks:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Risk label threshold is fixed at `G3 < 10` (a grade of exactly 10 is not at risk). Classification-probability threshold analysis is implemented; calibration and cost-sensitive evaluation may still change operating decisions.
- The dataset is small and includes demographic, family, and socioeconomic proxy variables. Performance may vary across groups; a formal fairness audit and external validation are not yet included.
- Phase 0 metrics are a documented baseline, not a production claim.

## Future work

- Portuguese (`student-por`) / merged-student experiments (explicitly reserved)
- Cloud deploy and remote MLflow tracking (local `mlruns/` + Docker already cover portfolio MLOps)
- Broader LightGBM bake-off on Linux CI if Windows native builds remain unstable

## Educational-use disclaimer

This is an educational machine-learning project using a limited public dataset. It must **not** be used to make real decisions about student admission, grading, placement, discipline, financial aid, or access to educational opportunities. Predictions must not trigger automatic interventions. The model may be inaccurate, biased, or unsuitable in other contexts and must not replace qualified human judgment.

## License

Educational and portfolio use.
