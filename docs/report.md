# WattWise SL: Technical report material

*Explainable household electricity consumption forecasting for Sri Lanka.*
All numbers below are copied from files produced by the code in this repository (`reports/*.json`, `models/*.json`); nothing is estimated by hand.
Items marked **[TO FILL]** need your input.

Author: **[TO FILL: name, index number, module]**  ·  Code: https://github.com/praveesha/WattWiseSL  ·  Public app: **[TO FILL after deployment]**

---

## 1. Introduction and problem statement

Households receive a monthly electricity reading but have little insight into how consumption is likely to change. This project
builds an end-to-end machine learning application that forecasts a household's electricity consumption for the next billing month
from its last three monthly readings, and explains each forecast.

**Formulation.** Supervised regression. Given kWh for months *t-1, t-2, t-3* (and the calendar month of *t*), predict kWh in month *t*.
The target is a genuinely future observation. The model predicts consumption, not the bill, tariffs, theft or national demand.

**Objectives.** (1) use real Sri Lankan data; (2) build a baseline and an advanced model; (3) tune and evaluate them without leakage;
(4) explain predictions; (5) deliver an interactive, reproducible, deployable application.

## 2. Dataset description

LIRNEasia, *Sri Lankan Residential Electricity Consumption*, non-smart-meter monthly file
(`consumption_data/non_smart_meter/monthly_consumption.csv`), licence CC BY 4.0. Sources: [Zenodo](https://zenodo.org/records/15023048),
[GitHub](https://github.com/LIRNEasia/SL_electricity_consumption), [Kaggle](https://www.kaggle.com/datasets/lirneasia/sri-lankan-residential-electricity-consumption).
A copy is published at https://huggingface.co/datasets/praveesha/wattwise-sl-dataset.

Verified by `scripts/inspect_data.py` (`reports/data_inspection.json`), file SHA-256 `3453dcf0…992906`:

| Property | Value |
|---|---|
| Rows / households / months | 101,575 / 4,063 / 25 (2022-10-31 to 2024-10-31) |
| Household-months missing from the file | 0 |
| Blank consumption values | 590 |
| Values with thousands separators (e.g. "1,159") | 57 |
| Zero readings | 2,332 (437 households have at least one; 171 have a run of 3+) |
| Negative values / duplicates | 0 / 0 |
| Median / 99th percentile / maximum (kWh) | 96 / 577 / 3,025 |
| Households with all 25 months valid | 3,898 |

**Discrepancies with the documentation:** the documentation says 20 months (the file has 25), gives the month format as `YYYY-MM`
(the file uses month-end dates), and labels the unit "KW" (values behave like monthly kWh; this is an assumption).
The data are understood to come from LECO service areas; the file has no location field, so this cannot be verified, and the sample is
**not nationally representative**.

## 3. Data preprocessing

Implemented in `src/data.py`; every operation is counted in `reports/data_quality.json`. Nothing is dropped or imputed silently.

| Step | Rows affected |
|---|---|
| Thousands separators removed (value recovered) | 57 |
| Blank consumption kept as missing (not imputed) | 590 |
| Unparseable / negative values set to missing | 0 / 0 |
| Exact duplicate rows removed / conflicting duplicates | 0 / 0 |
| Supervised rows: candidates | 89,386 |
| Dropped: target missing | 496 |
| Dropped: a lag missing (target present) | 372 |
| **Retained for modelling** | **88,518** |

Rationale: imputing would invent consumption; zeros are kept because they may be real (vacancy, disconnection).
A naive `pd.to_numeric` would have converted the 57 comma-formatted values to missing without warning.

## 4. Feature engineering

Single definition in `src/features.py::compute_features`, used by both training and the app (a unit test asserts identical output):

`lag_1`, `lag_2`, `lag_3` (previous three months), `roll_mean_3`, `roll_std_3` (mean and sample std of those three), and
`month_sin`, `month_cos` (cyclical encoding of the **target** calendar month). Only information available at prediction time is used.
The data support a three-lag formulation: about 4,000 complete windows exist per target month. Survey variables were not used because
their join keys, timing and availability at inference time were not verified.

## 5. Machine learning methodology

- **Chronological split by target month** (no random split): train Jan 2023 to Apr 2024 (16 months, 64,392 rows),
  validation May to Jul 2024 (12,070), test Aug to Oct 2024 (12,056). Hyperparameters are chosen on validation only; final models are
  refit on train+validation; the test block is touched once, in `src/evaluate.py`.
- **Baseline:** `DecisionTreeRegressor`. **Advanced model:** `CatBoostRegressor`.
- **Additional reference forecasts (added for honesty):** persistence (last month) and the mean of the last three months.
- **Metrics:** MAE, RMSE, R². Uncertainty: paired household-level bootstrap (2,000 resamples) of the MAE difference.
- **Household-holdout check:** 813 households (20%) excluded from fitting, evaluated on the same later months.
- Seed 42 throughout; predictions clipped at 0 kWh.
- **Reproducibility (verified):** re-running `src.train`, `src.evaluate` and `src.explain` from the raw CSV reproduced every report, metric table, Optuna trial table and figure exactly, and the retrained CatBoost model gave identical predictions on all 12,056 test rows (max difference 0 kWh); the `.cbm` files differ only at the byte level.

## 6. Model selection and tuning

- **DecisionTree:** exhaustive grid, `max_depth` in {3,5,7,10,15,20} x `min_samples_leaf` in {5,20,50,100,200}; best `max_depth=7`, `min_samples_leaf=20` (validation MAE 21.21).
- **CatBoost:** Optuna TPE, 40 trials, objective validation MAE, early stopping (100 rounds). Search space: depth 2-8,
  learning rate 0.02-0.3 (log), L2 regularisation 1-30 (log), loss in {RMSE, MAE, Huber}.
  Best: `depth=2`, `learning_rate=0.0488`, `l2_leaf_reg=21.79`, `loss=MAE`, 308 iterations (validation MAE 20.19).
- The first search used depth 4-8 and selected the lower edge (4); it was widened to 2-8 and depth 2 won, so the final range brackets the optimum.
- A **relative target** (next month divided by the 3-month mean) was also tuned and rejected on validation (MAE 20.89 vs 20.19).
- Interpretation: MAE loss, shallow trees and strong regularisation win consistently, which indicates a simple, nearly linear relationship
  dominated by the previous month; a few trials with deep trees and high learning rates diverged (they are in `reports/optuna_trials_*.csv`).

## 7. Evaluation and comparison

Test set, Aug to Oct 2024, 12,056 rows (`reports/evaluation.json`, `reports/model_comparison.csv`):

| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---|---|---|
| Persistence (last month) | 18.21 | 49.28 | 0.862 |
| Mean of last 3 months | 18.90 | 45.66 | 0.881 |
| DecisionTree (baseline) | 19.69 | 47.26 | 0.873 |
| CatBoost (tuned) | 18.77 | 49.83 | 0.859 |

Findings:
1. **CatBoost vs baseline:** CatBoost's MAE is 0.92 kWh lower than the DecisionTree's (95% CI of the difference -1.43 to -0.23), so the improvement is statistically supported. The DecisionTree has the better RMSE and R².
2. **CatBoost vs persistence:** MAE difference +0.56 kWh (95% CI -0.06 to +1.38): not distinguishable from zero. CatBoost does **not** clearly beat simply repeating last month's consumption.
3. **Why:** month-to-month consumption is highly autocorrelated (lag-1 r = 0.926), and RMSE is dominated by a few high-consumption households (RMSE is about 2.7 times MAE).
4. **Stability:** the ranking varies by test month (e.g. October: CatBoost MAE 20.53 vs persistence 18.75). By recent-consumption band CatBoost MAE is 10.35 (0-50 kWh, n=2,115), 13.36 (50-150, n=6,759), 24.30 (150-300, n=2,428), 73.05 (over 300, n=754).
5. **Generalisation to unseen households** (813 held out): CatBoost MAE 18.19 on unseen households vs 19.55 on seen households, against 17.27 for persistence on the unseen households; R² 0.909 vs 0.908.

Figures: `reports/figures/actual_vs_predicted.png`, `residual_analysis.png`, `absolute_error_distribution.png`, `feature_importance.png`, `model_comparison.png`.

**Conclusion to state in the report:** the tuned CatBoost improves on the required baseline, but the achievable gain over naive forecasting is small for this data and horizon. The application's value lies in the explanation and usability more than in accuracy.

## 8. Explainability

Exact TreeSHAP via CatBoost's native `ShapValues` (`src/explain.py`); additivity verified (base value + contributions = model output, max error 1.1e-12 kWh).
Mean |SHAP| on test rows (kWh): last month 43.7, 3-month average 21.3, two months ago 5.0, time of year 2.5, three months ago 2.2, variability about 0
(`reports/shap_summary.json`; figures `shap_summary.png`, `shap_global_importance.png`, `shap_example_explanation.png`).
The app turns each prediction's SHAP values into plain language. Caveats: these describe how the model uses inputs, not causes of consumption,
and correlated inputs (last month and the 3-month average) share credit. Known limitation: tree models cannot extrapolate, so forecasts level off near 1,180 kWh.

## 9. Application architecture

```mermaid
flowchart LR
    A[Zenodo CSV] --> B[data.py: clean, count]
    B --> C[features.py: shared feature definition]
    C --> D[train.py: DecisionTree, CatBoost + Optuna]
    D --> E[models/ .cbm + schema]
    E --> F[evaluate.py / explain.py]
    E --> G[predict.py: validate, forecast, explain]
    C --> G
    G --> H[app.py: Streamlit UI]
    E -.publish.-> I[Hugging Face model repo]
```

Layers are separated as required: ingestion/validation/preprocessing (`data.py`), features (`features.py`), training and tuning (`train.py`),
evaluation (`evaluate.py`), explainability (`explain.py`), inference (`predict.py`), presentation (`app.py`). The app has six pages (Home, Forecast,
Consumption History, Model Insights, About the Dataset, About the Model), validates input, never fabricates records, and shows a disclaimer that forecasts are not bills.
The model is loaded from `models/` or, if absent, from the Hugging Face Hub at a pinned revision.

## 10. Deployment and automation

- **Hugging Face:** dataset https://huggingface.co/datasets/praveesha/wattwise-sl-dataset and model https://huggingface.co/praveesha/wattwise-sl-model (commit `2a7a469e…`) are published with cards; the public download was verified.
- **Docker:** `Dockerfile` (Python 3.11, port 7860). Built and health-checked in CI on GitHub's runners.
- **GitHub Actions:** `ci.yml` on every push/PR: compile check, automated tests (including feature/schema/model consistency), Docker build and Streamlit health check.
  `train.yml` is a manual full training run that uploads artifacts; nothing is published automatically.
- **Hosting:** a Docker Space needs a paid Hugging Face plan for personal accounts, so it was not created (`scripts/publish_space.py` is ready).
  **[TO FILL: Streamlit Community Cloud URL and date deployed]**.
- **Secrets:** no tokens are stored in the repository; publishing uses the local Hugging Face login.

## 11. Limitations and future work

**Limitations:** modest gain over persistence; three-month test window (no full seasonal cycle); under-prediction for very high consumers;
single-region, about two years of data; unit assumed kWh; explanations are not causal; zero-reading households are ambiguous (vacancy vs real zero).

**Future work:** longer and seasonal lags (lag 12) once more months are available, validated on a rolling origin; a quantile or interval forecast
instead of a point forecast; survey covariates if their availability at prediction time can be established; smart-meter data for finer horizons;
automated, versioned model publishing from CI with repository secrets.

## References
- LIRNEasia. *Residential Electricity Consumption: Dataset Combining Multi-round Longitudinal Surveys and Energy Provider Data.* Zenodo, 2025. https://zenodo.org/records/15023048 (CC BY 4.0)
- Prokhorenkova et al. *CatBoost: unbiased boosting with categorical features.* NeurIPS 2018.
- Akiba et al. *Optuna: A next-generation hyperparameter optimization framework.* KDD 2019.
- Lundberg & Lee. *A unified approach to interpreting model predictions.* NeurIPS 2017; Lundberg et al. *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence 2020.
