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
| Explainable AI | SHAP, permutation importance | Planned |
| Model evaluation | Precision, recall, F1, PR-AUC, ROC-AUC | Phase 3 (CV + holdout tables; threshold analysis planned) |
| Experiment tracking | MLflow | Planned |
| Model serving | FastAPI | Planned |
| Frontend | Next.js student risk dashboard | Planned |
| Deployment | Docker, GitHub Actions | Planned |

## Evidence to publish on GitHub

As later phases land, this repo should show:

- Model comparison tables (vs the Phase 0 F1 **0.511** baseline)
- Confusion matrices and learning curves
- SHAP visualizations and permutation importance
- Experiment logs (MLflow)
- Reproducible training scripts under `src/`
- A model card under `docs/`

## Project structure

```text
ML01-intern/
├── data/                      # Dataset files (raw CSV excluded from Git)
├── notebooks/                 # Phase 0 EDA and baseline training
├── scripts/                   # Reproducible CLI entry points (EDA, baseline CV, tuning)
├── src/student_risk/          # data → features → models → evaluate → tuning (Phases 1–4)
├── configs/                   # Committed best-params YAML from hyperparameter search
├── api/                       # Planned: FastAPI inference service
├── frontend/                  # Planned: Next.js risk dashboard
├── experiments/               # Local Optuna / run artifacts (gitignored contents)
├── reports/figures/           # Published EDA plots
├── docs/                      # Planned: model card and design notes
├── models/                    # Saved model artifacts (gitignored)
├── tests/                     # Unit + workflow smoke tests
├── .github/workflows/         # Planned: CI
├── docker/                    # Planned: container assets
├── .gitignore
├── README.md
└── requirements.txt
```

## Tech stack

**In use (Phases 0–4):** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, imbalanced-learn, XGBoost, LightGBM, Optuna, scikit-optimize, PyYAML, Joblib, Jupyter.

**Planned:** SHAP, MLflow, FastAPI, Next.js, Docker, GitHub Actions.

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

Run automated checks:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Risk threshold is fixed at `G3 < 10` (a grade of exactly 10 is not at risk). Threshold tuning, calibration, and cost-sensitive evaluation may change operating decisions.
- The dataset is small and includes demographic, family, and socioeconomic proxy variables. Performance may vary across groups; a formal fairness audit and external validation are not yet included.
- Phase 0 metrics are a documented baseline, not a production claim.

## Educational-use disclaimer

This is an educational machine-learning project using a limited public dataset. It must **not** be used to make real decisions about student admission, grading, placement, discipline, financial aid, or access to educational opportunities. Predictions must not trigger automatic interventions. The model may be inaccurate, biased, or unsuitable in other contexts and must not replace qualified human judgment.

## License

Educational and portfolio use.
