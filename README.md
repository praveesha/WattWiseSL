# WattWise SL

[![CI](https://github.com/praveesha/WattWiseSL/actions/workflows/ci.yml/badge.svg)](https://github.com/praveesha/WattWiseSL/actions/workflows/ci.yml)

**An Explainable Machine Learning Application for Household Electricity Consumption Forecasting and Energy Behaviour Intelligence in Sri Lanka.**

University Machine Learning & Pattern Recognition project. Supervised regression: given a household's recent monthly electricity consumption (kWh), predict its consumption for the next month.

> **Status:** data pipeline, baseline, CatBoost model, evaluation, SHAP explainability, the Streamlit app, Dockerfile, CI and Hugging Face dataset/model repositories are complete. Public app hosting is pending. Report material: [docs/report.md](docs/report.md).
> **Public app:** _not deployed yet; see [Deployment](#deployment)_

## Hugging Face repositories

| Repository | Link |
|---|---|
| Dataset (CC BY 4.0 copy + card) | https://huggingface.co/datasets/praveesha/wattwise-sl-dataset |
| Model (CatBoost `.cbm`, schema, metrics, model card) | https://huggingface.co/praveesha/wattwise-sl-model |
| Space (Docker + Streamlit) | _not created: see [Deployment](#deployment)_ |

## Problem statement

Target: next-month household electricity consumption in kWh (not the bill, tariffs, theft, or national demand).
Features (past observations only): `lag_1`, `lag_2`, `lag_3`, rolling mean and std of the last 3 months, and a sine/cosine encoding of the target calendar month. The same `compute_features` function is used for training and inference (`src/features.py`).

## Dataset

LIRNEasia *Sri Lankan Residential Electricity Consumption* (non-smart-meter monthly data), licence **CC BY 4.0**.

- Zenodo: https://zenodo.org/records/15023048
- GitHub: https://github.com/LIRNEasia/SL_electricity_consumption
- Kaggle: https://www.kaggle.com/datasets/lirneasia/sri-lankan-residential-electricity-consumption

Verified by `scripts/inspect_data.py` (see `reports/data_inspection.json`): 4,063 households x 25 month-end dates (2022-10-31 to 2024-10-31), 101,575 rows, no duplicates, 590 blank consumption values, 57 values with thousands separators (`"1,159"`), 2,332 zeros. The dataset documentation says 20 months and "KW"; the file has 25 months, and the values are assumed to be monthly kWh. Coverage is limited to the LECO service area and is **not nationally representative**. The raw CSV is not stored in this repository; download it with the script below.

## Method

- **Split (chronological, no random split):** train on targets Jan 2023-Apr 2024, validate May-Jul 2024, test Aug-Oct 2024. Final models are refit on train+val; the test block is never used for fitting or tuning.
- **Baseline:** `DecisionTreeRegressor` (grid over depth and leaf size, selected on validation MAE).
- **Advanced model:** `CatBoostRegressor`, tuned with Optuna (40 trials, validation MAE, early stopping). An alternative relative target (ratio to the 3-month mean) was also tried and rejected on validation.
- **Extra reference forecasts:** persistence (last month) and mean of the last 3 months.
- **No silent data removal:** every cleaning and row-dropping step is counted in `reports/data_quality.json`.

## Results (test set, 12,056 rows)

| Model | MAE (kWh) | RMSE | R² |
|---|---|---|---|
| Persistence (last month) | 18.21 | 49.28 | 0.862 |
| Mean of last 3 months | 18.90 | 45.66 | 0.881 |
| DecisionTree (baseline) | 19.69 | 47.26 | 0.873 |
| CatBoost (tuned) | 18.77 | 49.83 | 0.859 |

Honest reading:
- CatBoost improves on the DecisionTree baseline in MAE (difference -0.92 kWh, 95% household-level bootstrap CI -1.43 to -0.23).
- Its MAE is **not** significantly different from the persistence forecast (CI -0.06 to +1.38 for CatBoost minus persistence), and its RMSE/R² are not better than the simpler references. Month-to-month consumption is highly autocorrelated (lag-1 r = 0.93), so naive forecasts are strong.
- The test window covers 3 months, so it does not span a full seasonal cycle.
- A household-holdout check (813 unseen households) gave similar accuracy to seen households. Full numbers are in `reports/evaluation.json`.

## Explainability

`python -m src.explain` computes exact TreeSHAP values with CatBoost's built-in support (no extra dependency) and verifies they are additive (base value + contributions = model output, max error ~1e-12 kWh). Outputs: `reports/shap_summary.json`, `reports/figures/shap_*.png`. On the test rows the mean |SHAP| effect is largest for last month's consumption (~43.7 kWh), then the 3-month average (~21.3), two months ago (~5.0), time of year (~2.5) and three months ago (~2.2); month-to-month variability is ~0. These describe how the model uses its inputs, not causes of consumption, and correlated inputs share credit. `src/explain.py` also produces the plain-language explanation shown in the app.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/download_data.py      # fetches ~2 MB from Zenodo, verifies the checksum
python scripts/inspect_data.py       # data quality report -> reports/data_inspection.json
python -m src.train                  # tune + train -> models/, reports/
python -m src.evaluate               # test metrics, plots -> reports/
pytest -q tests                      # 33 tests: features, prediction, explainability, app, consistency
streamlit run app.py                 # http://localhost:8501
```

The app loads `models/catboost_model.cbm` from the repository, so it runs fully offline. If that file is absent it downloads the model from the Hugging Face Hub (`WATTWISE_MODEL_REPO`, optional `WATTWISE_MODEL_REVISION`); `WATTWISE_MODEL_PATH` overrides both.

`models/decision_tree.joblib` is git-ignored; `python -m src.train` recreates it. Reproducibility was verified: re-running the pipeline reproduces all metrics and reports exactly, and the retrained CatBoost gives identical predictions (the `.cbm` bytes differ slightly).

## Docker

```bash
docker build -t wattwise-sl .
docker run --rm -p 7860:7860 wattwise-sl      # http://localhost:7860
```

The image uses `requirements-app.txt` (inference only), bundles `models/catboost_model.cbm`, and serves Streamlit on `0.0.0.0:7860`.
Without the bundled model it downloads it from the Hub (`WATTWISE_MODEL_REPO`, `WATTWISE_MODEL_REVISION`). CI builds this image and checks Streamlit's health endpoint on every push.

## Deployment

Publishing scripts (authenticate first with `huggingface-cli login`; tokens are never stored in the repo):

```bash
python scripts/publish_dataset.py   # dataset + card
python scripts/publish_model.py     # model + card, prints the commit SHA to pin
python scripts/publish_space.py     # Docker Space without the model file; pins the model commit
```

As of writing, Hugging Face requires a paid PRO plan to create **Docker Spaces** on a personal account
([docs](https://huggingface.co/docs/hub/spaces-overview)), so `publish_space.py` is ready but has not been run and no Hugging Face Space exists.

**Public hosting: Streamlit Community Cloud (free).** The repository is deployable as-is (a clean clone passes all tests; the model is bundled in `models/`):
1. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
2. Repository `praveesha/WattWiseSL`, branch `main`, main file `app.py`.
3. Under **Advanced settings** select **Python 3.11**, then **Deploy**.
4. Put the resulting URL in the "Public app" line at the top of this README.

The app runs locally with `streamlit run app.py` or Docker.

## Repository structure

```
configs/config.yaml     seeds, split, search budgets
scripts/                download_data.py, inspect_data.py, publish_dataset.py, publish_model.py, publish_space.py
src/data.py             loading, validation, cleaning (counted, never silent)
src/features.py         shared feature definitions (training == inference)
src/split.py            chronological and household-holdout splits
src/train.py            baseline + Optuna-tuned CatBoost
src/evaluate.py         metrics, bootstrap CIs, holdout check, figures
src/predict.py          input validation, forecast and explanation for the app
app.py                  Streamlit interface (presentation only)
src/explain.py          SHAP explanations (global, individual, plain language)
tests/                  unit, app and consistency tests
.github/workflows/     ci.yml (tests + Docker build), train.yml (manual full training run)
docs/report.md          university report material
models/                 CatBoost .cbm, feature schema, selected hyperparameters
reports/                data, training and evaluation outputs
```

## Architecture

```mermaid
flowchart LR
    A[Zenodo CSV] --> B[data.py: clean and validate]
    B --> C[features.py: lags, rolling, cyclical month]
    C --> D[train.py: DecisionTree, CatBoost + Optuna]
    D --> E[models/ .cbm + schema]
    E --> F[evaluate.py: chronological test, holdout]
    E --> G[app.py Streamlit]
    C --> G
```

## Limitations

- Non-smart-meter data from LECO areas only; not representative of all Sri Lankan households.
- Unit (kWh) is assumed from context; the dataset documentation is inconsistent.
- Predicts consumption, not the official bill. Forecasts are estimates.
- Feature importance is not causal.
- Tree models cannot extrapolate: CatBoost's forecast levels off near 1,180 kWh, so very-high-consumption households (actual values up to about 2,600 kWh in the test months) are under-predicted.

## Planned

Public hosting on Streamlit Community Cloud; automated model publishing from CI using repository secrets.

## Attribution

Dataset: LIRNEasia, *Residential Electricity Consumption: Dataset Combining Multi-round Longitudinal Surveys and Energy Provider Data*, CC BY 4.0.
