# Student Performance Risk — Explainable & Governed ML

[![CI](https://github.com/ashmax77/student-performance-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/ashmax77/student-performance-ml/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Dataset](https://img.shields.io/badge/dataset-UCI%20Student%20Performance-informational)](https://archive.ics.uci.edu/dataset/320/student%2Bperformance)

End-to-end early-warning classifier for academically at-risk students on the UCI Student Performance (Mathematics) dataset — built with **leak-safe training**, **out-of-fold threshold calibration**, **bootstrap uncertainty intervals**, **global & local SHAP explainability**, **SHA-256 artifact governance**, **input drift monitoring**, and **hardened FastAPI + Next.js serving**.

> [!IMPORTANT]
> **Human oversight required.** Every prediction carries `requires_human_review: true` and explicit limitations. Outputs are decision-support estimates on a small public dataset and must **not** drive automated academic, grading, placement, or aid decisions.

[TL;DR](#tldr-for-reviewers) · [Problem & Anti-Leakage](#problem-framing--anti-leakage-design) · [Results & Thresholding](#evaluation--threshold-selection) · [Explainability](#explainability-global--local) · [Fairness & Uncertainty](#fairness-slices-calibration--uncertainty) · [Governance & Drift](#artifact-governance--drift-monitoring) · [Architecture & Serving](#architecture--hardened-serving) · [Quick Start](#quick-start)

---

## TL;DR for reviewers

| Dimension | Implemented Choice | Evidence / Artifact |
| --- | --- | --- |
| **Task** | Binary `at_risk = 1` if final grade `G3 < 10` (`395` students; `316` train / `79` test) | [`src/student_risk/data.py`](src/student_risk/data.py), [`split.py`](src/student_risk/split.py) |
| **Anti-leakage rule** | `G1`, `G2`, `G3` excluded from features; preprocessing & selection fit inside train folds only | [`src/student_risk/features.py`](src/student_risk/features.py), [`preprocess.py`](src/student_risk/preprocess.py) |
| **Champion model** | Tuned Random Forest (`grid` search on CV PR-AUC; `max_depth=8`, `n_estimators=100`) | [`configs/best_params_random_forest_grid.yaml`](configs/best_params_random_forest_grid.yaml) |
| **Operating threshold** | **`0.36`** — highest cut-off catching ≥70% of at-risk students on **5-fold OOF** train predictions | [`reports/threshold_selected.csv`](reports/threshold_selected.csv) |
| **Outer-test @ `0.36`** | **F1 `0.622`** (`95% CI: 0.479–0.740`), **Recall `0.885`**, Precision `0.479`, PR-AUC `0.602` (`CI: 0.431–0.803`) | [`reports/fairness_slices.csv`](reports/fairness_slices.csv) |
| **Explainability** | Global TreeSHAP + permutation importance; per-request **top 5 signed SHAP** drivers in `/predict` | [`src/student_risk/explain.py`](src/student_risk/explain.py) |
| **Governance & drift** | MLflow provenance hashes, pre-unpickle joblib SHA-256 check, train reference drift checks | [`src/student_risk/governance.py`](src/student_risk/governance.py), [`drift.py`](src/student_risk/drift.py) |
| **Serving & hardening** | FastAPI + Next.js “Early Signal” UI, `Literal` schema validation, non-root `uid 1001` Docker images | [`api/main.py`](api/main.py), [`docker/Dockerfile.api`](docker/Dockerfile.api) |

```bash
git clone https://github.com/ashmax77/student-performance-ml.git
cd student-performance-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/fetch_student_mat.py
python -m unittest discover -s tests -v
```

---

## Problem framing & anti-leakage design

Most student-performance tutorials predict final grade `G3` using mid-year grades `G1` and `G2`, which turns an early-warning problem into trivial grade extrapolation. This project removes `G1`, `G2`, and `G3` at ingestion and builds **feature set `v1`** strictly from attributes available *before* term grades exist:

- **Base attributes (`30` columns):** demographics, family context, study time, prior `failures`, `absences`, school support, and lifestyle indicators ([`data/student-mat.csv`](https://archive.ics.uci.edu/dataset/320/student%2Bperformance), `395` rows).
- **Engineered features (`6` columns, [`features.py`](src/student_risk/features.py)):** `parent_edu_mean`, `alcohol_weekly`, `study_freetime_ratio`, `study_goout_ratio`, `high_absences` (`>= 10`), and `has_failures` (`> 0`).
- **Leak-safe pipeline boundaries:**
  1. **Fixed stratified holdout (`80/20`, `random_state=42`):** `79` outer-test students are held out before any scaling, encoding, resampling, tuning, or threshold selection.
  2. **Imbalance via class weights:** class-weighted models (`class_weight="balanced"` / `scale_pos_weight`) beat SMOTE in CV, keeping synthetic resampling out of the champion path.
  3. **API-level leakage guard:** [`StudentFeatureRequest`](api/schemas.py) rejects `G1`/`G2`/`G3` and restricts all `17` categorical inputs to `Literal` values verified against the raw dataset.

---

## Evaluation & threshold selection

### Why `0.36` instead of `0.50` (and why OOF matters)

In an early-warning setting, missing an at-risk student (false negative) is costlier than flagging a borderline student for a human check-in. At the default `0.50` cut-off, the tuned Random Forest catches only **42.3%** of at-risk test students (`F1 = 0.500`).

To pick a higher-recall operating point without peeking at the outer test set or overfitting in-sample probabilities:

1. [`out_of_fold_train_proba`](src/student_risk/evaluate.py) scores each of the `316` training students using **5-fold cross-validation** (by models that did not train on that student).
2. [`select_threshold_for_catch_target`](src/student_risk/evaluate.py) sweeps a `0.01`-step grid and picks the **highest cut-off catching ≥ 70%** of at-risk training students — yielding **`0.36`**, which is stored directly in [`configs/best_params_random_forest_grid.yaml`](configs/best_params_random_forest_grid.yaml) as `operating_threshold`.
3. The untouched `79`-student outer test set is scored once at `0.36`.

### Champion outer-test results (`n = 79`)

| Setting | Threshold source | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Phase 0 RF baseline | Fixed `0.50` | 0.571 | 0.462 | 0.511 | 0.692 | — |
| RF + grid @ `0.50` | Fixed `0.50` | 0.611 | 0.423 | 0.500 | 0.764 | 0.602 |
| **RF + grid @ `0.36`** | **5-fold OOF (≥70% catch)** | **0.479** | **0.885** | **0.622** | **0.764** | **0.602** |

At `0.36`, the model catches **23 / 26** (`88.5%`) at-risk outer-test students with **25** false positives (`FPR = 47.2%`), improving outer-test F1 by **`+0.111`** over Phase 0 (`0.511`). *(See [Fairness & Uncertainty](#fairness-slices-calibration--uncertainty) for 95% confidence bounds on this small sample.)*

| OOF threshold sweep (`0.36` selected) | Outer-test confusion matrix @ `0.36` |
| :---: | :---: |
| ![OOF threshold FP tradeoff](reports/figures/threshold_fp_tradeoff_random_forest_grid.png) | ![Confusion matrix at 0.36](reports/figures/confusion_matrix_random_forest_grid.png) |

### Model bake-off & Phase 0 baseline

Under the F1-selection bake-off protocol (train-holdout PR-AUC search followed by a single outer-test evaluation at a train-selected F1 cut-off):

| Model | CV PR-AUC | Test F1 @ `0.50` | Selected `t` (F1) | Test F1 @ selected |
| --- | ---: | ---: | ---: | ---: |
| **random_forest** (`grid`) | **0.557** | 0.500 | 0.45 | **0.607** |
| xgboost (`grid`) | 0.551 | **0.533** | 0.55 | 0.500 |

**Champion remains Random Forest.** On Windows, LightGBM's C++ library triggers a native access violation (`LGBM_DatasetSetField`) during `fit()`, so LightGBM tuning and [`test_lightgbm_fit_on_train_predicts_test`](tests/test_advanced_models.py) are explicitly skipped on Windows and executed on Linux CI (`ubuntu-latest`). Full summary: [`reports/bakeoff_holdout_summary.csv`](reports/bakeoff_holdout_summary.csv).

---

## Explainability (global & local)

Explainability is built into [`src/student_risk/explain.py`](src/student_risk/explain.py) at two complementary levels:

| Layer | Method | What it answers | Where |
| --- | --- | --- | --- |
| **Global** | SHAP `TreeExplainer` → mean `\|SHAP\|` | Which features drive predictions across the evaluation set? | [`reports/shap_importance_random_forest_grid.csv`](reports/shap_importance_random_forest_grid.csv) |
| **Model-agnostic check** | sklearn permutation importance (`average_precision`) | Does the feature ranking hold when columns are shuffled? | [`reports/permutation_importance_random_forest_grid.csv`](reports/permutation_importance_random_forest_grid.csv) |
| **Local (per-student)** | `build_tree_explainer` + `explain_local_shap` | Which **top 5 signed features** pushed *this* student's probability up or down? | `/predict` `top_contributions` & Next.js `ResultView` |

Globally, top SHAP drivers include prior **`failures`**, **`has_failures`**, **`absences`**, **`goout`**, and **`study_goout_ratio`**. Locally, every `/predict` response returns up to `5` signed positive-class SHAP contributions (`feature`, `shap_value`, and `direction`: `increases_risk` or `decreases_risk`) computed from a `TreeExplainer` cached at API startup, so reviewers see *why* an individual student was flagged.

| Global SHAP mean `\|value\|` | Permutation importance (`average_precision`) |
| :---: | :---: |
| ![SHAP mean absolute importance](reports/figures/shap_importance_random_forest_grid.png) | ![Permutation importance](reports/figures/permutation_importance_random_forest_grid.png) |

> **Reading tip:** SHAP values explain how the *model* weighted the inputs for a prediction; they do not imply causal intervention effects.

---

## Fairness slices, calibration & uncertainty

With only `79` outer-test students, point estimates can swing noticeably when a few students change. [`src/student_risk/fairness.py`](src/student_risk/fairness.py) pairs subgroup metrics (`sex`, `address`, `school`) and probability calibration with **1,000-resample percentile bootstrap 95% confidence intervals** and an automated **`stable` flag** (`n >= 30` and `n_positive >= 10`):

| Slice | `n` (`at_risk`) | F1 @ `0.36` (95% CI) | PR-AUC (95% CI) | Stable? | Stability note |
| --- | ---: | ---: | ---: | :---: | --- |
| **Overall** | 79 (26) | **0.622** (0.479–0.740) | **0.602** (0.431–0.803) | Yes | `ok` |
| `sex=F` | 43 (17) | 0.596 (0.400–0.739) | 0.547 (0.332–0.781) | Yes | `ok` |
| `sex=M` | 36 (9) | 0.667 (0.421–0.846) | 0.729 (0.424–0.978) | **No** | `at-risk=9 < 10` |
| `address=U` | 59 (19) | 0.640 (0.455–0.792) | 0.502 (0.338–0.744) | Yes | `ok` |
| `address=R` | 20 (7) | 0.583 (0.286–0.800) | 0.874 (0.550–1.000) | **No** | `n=20 < 30; at-risk=7 < 10` |
| `school=GP` | 69 (23) | 0.625 (0.475–0.750) | 0.585 (0.401–0.794) | Yes | `ok` |
| `school=MS` | 10 (3) | 0.600 (0.200–0.889) | 0.833 (0.250–1.000) | **No** | `n=10 < 30; at-risk=3 < 10` |

**Key takeaway:** The overall F1 95% CI (`0.479–0.740`) contains the Phase 0 baseline (`0.511`), so the gain is **suggestive rather than statistically proven** at `n = 79`. Unstable slices (`sex=M`, `address=R`, `school=MS`) have wide intervals and should be read as anecdotes, not fairness conclusions. Outer-test **Brier score** is **`0.1956`**.

| Slice F1 with 95% bootstrap CIs | Outer-test calibration curve (`Brier = 0.196`) |
| :---: | :---: |
| ![F1 by slice with 95% bootstrap intervals](reports/figures/fairness_slice_f1_ci.png) | ![Calibration curve](reports/figures/calibration_curve_champion.png) |

Artifacts: [`reports/fairness_slices.csv`](reports/fairness_slices.csv), [`reports/calibration_reliability.csv`](reports/calibration_reliability.csv).

---

## Artifact governance & drift monitoring

To make runs auditable and serving tamper-aware, [`governance.py`](src/student_risk/governance.py) and [`drift.py`](src/student_risk/drift.py) add three runtime and tracking controls:

| Control | How it works | Implementation |
| --- | --- | --- |
| **MLflow run provenance** | Every run logs `dataset_sha256`, `git_commit`, and order-independent `split_index_hash` as immutable params (plus `git_dirty` tag). | [`governance.py`](src/student_risk/governance.py), [`tracking.py`](src/student_risk/tracking.py) |
| **Pre-unpickle SHA-256 verification** | Before `joblib.load()` executes, [`verify_artifact`](src/student_risk/governance.py) checks the model's SHA-256 against `models/<file>.joblib.sha256` or `STUDENT_RISK_JOBLIB_SHA256`. Mismatches raise `ArtifactIntegrityError`; missing references load with `artifact_verified: false` unless `STUDENT_RISK_REQUIRE_HASH=1`. | [`serving.py`](src/student_risk/serving.py) |
| **Training reference drift check** | [`configs/drift_reference.json`](configs/drift_reference.json) stores aggregate stats from `316` training rows (no student rows). `/predict` returns `drift_checked`, `drift_flag`, and `drift_features`; [`check_batch_drift`](src/student_risk/drift.py) detects population shifts (SE-scaled mean shift, TVD on categories, missingness shift) for batches `>= 30`. | [`drift.py`](src/student_risk/drift.py), [`api/main.py`](api/main.py) |

### Drift check evidence (`n = 79` held-out test scenarios)

Wide-range numeric features check both training range and `|z| > 3`, while small-scale ordinals (`n_unique <= 6`, such as `1–5` ratings like `Dalc` and `famrel`) are checked by range only so rare-but-valid ratings don't trigger false alarms.

| Scenario (`n = 79` rows) | Per-request flag rate | Batch features drifted | Takeaway |
| --- | ---: | ---: | --- |
| Normal outer-test rows | **3.8%** | 0 | Low false-alarm rate on unseen in-distribution students |
| Age `+4` years | 57.0% | 1 | Caught both per-request and at batch level |
| Absences `×3 + 10` | 22.8% | 1 | Extreme counts flagged immediately |
| All students female | 3.8% | **1** | Invisible per-row, caught by batch category TVD check |
| Age, absences & failures shifted | **65.8%** | 3 | Multi-feature shift triggers high flag rate |

![Drift check evidence](reports/figures/drift_check_evidence.png)

> [!NOTE]
> **Governance & drift limits:** SHA-256 sidecars prove integrity only when stored where an attacker cannot rewrite both model and `.sha256`. MLflow registry loads are not hash-checked via sidecar. Per-request drift flags are advisory only and never alter or block predictions.

---

## Architecture & hardened serving

```mermaid
flowchart LR
  dataset["UCI CSV (SHA-256)"] --> split["Stratified 80/20 Split (hash logged)"]
  split --> train["Train Folds Only: Preprocess + Tune (PR-AUC) + 5-Fold OOF Threshold (0.36)"]
  train --> eval["Single Outer-Test Evaluation + Bootstrap CIs + Calibration + Global SHAP"]
  train --> seal["Seal Artifacts: .joblib.sha256 + drift_reference.json"]
  train --> mlflow["MLflow Tracking & @champion Registry (provenance logged)"]
  seal --> api["FastAPI Serving (non-root uid 1001, SHA-256 verified, Literal validation)"]
  mlflow --> api
  api -->|"score + top 5 local SHAP + drift_flag + safeguards"| ui["Next.js Early Signal UI (non-root uid 1001)"]
```

### API contract & safeguards

- **`GET /health` & `GET /meta`:** report `model_source`, `registered_model`, `alias`, `version`, `feature_set_version`, `default_threshold`, `threshold_source`, `artifact_sha256`, `artifact_verified`, and `drift_reference_loaded`.
- **`POST /predict`:**
  - Rejects grade leakage (`G1`/`G2`/`G3`) and unknown categorical strings (`422`) via `Literal` schema constraints.
  - Uses the champion's saved `operating_threshold` (`0.36`) unless overridden per request.
  - Always returns required governance/explainability fields: `model_version`, `requires_human_review: true`, `limitations`, `top_contributions` (top 5 signed SHAP values), and advisory `drift_checked` / `drift_flag` / `drift_features`.
- **Container hardening:** Both [`docker/Dockerfile.api`](docker/Dockerfile.api) and [`docker/Dockerfile.frontend`](docker/Dockerfile.frontend) run as non-root `uid`/`gid` `1001`.

---

## Quick start

### 1. Environment & tests

```bash
git clone https://github.com/ashmax77/student-performance-ml.git
cd student-performance-ml
python -m venv .venv
```

Activate:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python scripts/fetch_student_mat.py
python -m unittest discover -s tests -v
```

### 2. Reproducible analysis & governance pipeline (optional)

```bash
python scripts/run_eda.py
python scripts/run_baseline_cv.py --save-csv
python scripts/run_hyperparameter_search.py --save-csv --save-best
python scripts/run_final_holdout.py --save-csv --save-figures
python scripts/run_threshold_analysis.py --catch-target 0.70 --save-threshold --save-csv
python scripts/run_explainability.py
python scripts/run_fairness_calibration.py --save-csv --save-figures   # --n-boot N optional
python scripts/seal_artifacts.py                                      # .joblib.sha256 + drift_reference.json
python scripts/run_drift_evidence.py                                  # drift_check_evidence.csv + PNG
```

### 3. MLflow tracking & registry (optional)

```bash
python scripts/run_mlflow_train.py
mlflow ui --backend-store-uri mlruns
```

### 4. API + Next.js UI

```bash
# Terminal 1 — FastAPI (uses MLflow @champion or verified joblib fallback)
uvicorn api.main:app --reload
# Swagger docs: http://127.0.0.1:8000/docs

# Terminal 2 — Next.js UI
cd frontend
cp .env.example .env.local   # optional; defaults to http://127.0.0.1:8000
npm install
npm run dev
# Open http://127.0.0.1:3000
```

### 5. Docker Compose

Requires a local `models/student_risk_pipeline.joblib` (gitignored; run `seal_artifacts.py` to also create its `.sha256` sidecar). Both containers run as non-root `uid`/`gid` `1001`:

```bash
docker compose up --build
# API  http://127.0.0.1:8000/docs
# UI   http://127.0.0.1:3000
```

---

## Project structure

```text
student-performance-ml/
├── api/                       # FastAPI service & Pydantic schemas (/health, /meta, /predict)
├── configs/                   # Champion best-params YAML (w/ operating_threshold) & drift_reference.json
├── data/                      # Raw CSV (fetched locally; gitignored)
├── docker/                    # Hardened non-root API & frontend Dockerfiles
├── docs/                      # Model card (docs/model_card.md)
├── frontend/                  # Next.js "Early Signal" dashboard
├── mlruns/                    # Local MLflow tracking store (gitignored contents)
├── models/                    # Local joblib champion & .sha256 sidecar (gitignored)
├── notebooks/                 # Phase 0 exploratory baseline
├── reports/                   # Committed metrics CSVs & evaluation/SHAP/CI/drift PNGs
├── scripts/                   # End-to-end CLIs (EDA → search → threshold → XAI → fairness → seal → MLflow)
├── src/student_risk/          # Core library (data, features, split, preprocess, models, tuning,
│                              #   evaluate, explain, fairness, governance, drift, tracking, serving)
├── tests/                     # 23 test modules covering data, leakage, thresholds, SHAP, governance, drift, API
├── docker-compose.yml
├── requirements.txt
├── requirements-serve.txt
└── README.md
```

---

## Reports catalog

| Artifact | Produced by |
| --- | --- |
| [`reports/figures/`](reports/figures/) EDA, eval, SHAP, CI & drift plots | `run_eda.py`, `run_final_holdout.py --save-figures`, `run_explainability.py`, `run_fairness_calibration.py --save-figures`, `run_drift_evidence.py` |
| `reports/baseline_*.csv` | `run_baseline_cv.py --save-csv` |
| `reports/tuner_comparison.csv` | `run_hyperparameter_search.py --save-csv` |
| `reports/final_holdout_metrics.csv` | `run_final_holdout.py --save-csv` |
| `reports/threshold_*.csv` | `run_threshold_analysis.py --catch-target 0.70 --save-threshold --save-csv` |
| `reports/shap_importance_*.csv`, `permutation_importance_*.csv` | `run_explainability.py` |
| `reports/fairness_slices.csv`, `calibration_reliability.csv` | `run_fairness_calibration.py --save-csv` |
| `reports/drift_check_evidence.csv` | `run_drift_evidence.py` |
| `reports/bakeoff_holdout_summary.csv` | `run_model_matrix.py` |

---

## Tech stack

Python 3.12, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost, LightGBM, Optuna, scikit-optimize, PyYAML, SHAP, MLflow, FastAPI, Pydantic, Uvicorn, Next.js 15, React 19, TypeScript, Docker, GitHub Actions, Joblib, Jupyter.

---

## Limitations & educational-use disclaimer

- **Small-sample benchmark:** `395` rows total (`79` outer test). Wide bootstrap CIs (`F1: 0.479–0.740`) show that performance differences against the Phase 0 baseline are suggestive, not definitive.
- **Demographic proxies & fairness:** Features include demographic and socioeconomic proxies (`sex`, `address`, `school`, parental education/jobs). Subgroup slices are diagnostic only—several slices (`sex=M`, `address=R`, `school=MS`) are flagged unstable due to small sample sizes, and no formal fairness mitigation is claimed.
- **Dataset scope:** Portuguese (`student-por`) and merged-cohort experiments remain future work.
- **Educational-use only:** This prototype must **not** be used for real decisions about admission, grading, placement, discipline, financial aid, or student interventions.

Model card: [`docs/model_card.md`](docs/model_card.md). Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
