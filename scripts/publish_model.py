"""Publish the trained CatBoost model, schema, metrics and a model card to the Hugging Face model repo.

Only artifacts that exist and were produced by `python -m src.train` / `src.evaluate` are uploaded.
Authentication comes from your local Hugging Face login (`huggingface-cli login`) or HF_TOKEN;
no token is ever read from or written to the repository.

Usage:
    python scripts/publish_model.py [--dry-run]
Prints the commit SHA; pin it in the app with WATTWISE_MODEL_REVISION for reproducible deployments.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent

CARD = """---
license: cc-by-4.0
library_name: catboost
pipeline_tag: tabular-regression
tags:
  - tabular-regression
  - catboost
  - time-series-forecasting
  - electricity-consumption
  - sri-lanka
  - explainable-ai
datasets:
  - {dataset_repo}
metrics:
  - mae
  - rmse
  - r_squared
---

# WattWise SL: CatBoost household electricity consumption forecaster

Predicts a household's electricity consumption (kWh) for **next month** from its last three monthly readings.
Part of the WattWise SL project: [GitHub](https://github.com/{username}/WattWiseSL).

## Intended use
An educational/analytical estimate of monthly household consumption. It is **not** an electricity bill, tariff calculator,
theft detector, or a predictor of national demand.

## Model
- `catboost_model.cbm` (CatBoost native format), `CatBoostRegressor`, loss `{loss}`, depth {depth}, learning rate {lr:.4f}, L2 {l2:.2f}, {iters} iterations, seed {seed}.
- Hyperparameters chosen with Optuna (TPE, 40 trials) on a chronological validation window; final model refit on train+validation.
- Input features, in this exact order (`feature_schema.json`): `{features}`.
  `lag_1..lag_3` are the previous three months' kWh, `roll_mean_3`/`roll_std_3` their mean/sample std, and `month_sin`/`month_cos`
  encode the calendar month of the **target** month. Only past values are used.
- Predictions are clipped at 0 kWh.

## Training data
LIRNEasia *Sri Lankan Residential Electricity Consumption*, non-smart-meter monthly data (CC BY 4.0): 4,063 households, 25 months
(2022-10 to 2024-10), LECO service areas. See [{dataset_repo}](https://huggingface.co/datasets/{dataset_repo}).
Split chronologically: train targets Jan 2023 to Apr 2024, validation May to Jul 2024, test Aug to Oct 2024 (never used for fitting or tuning).

## Evaluation (held-out Aug to Oct 2024, {n} rows)
| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---|---|---|
{table}

## Limitations (please read)
- CatBoost improves on the DecisionTree baseline in MAE (95% household-bootstrap CI of the MAE difference: {ci_dt}), but its MAE is **not
  statistically distinguishable** from simply repeating last month's value (CI {ci_pers}), and its RMSE/R² are not better than the simple references.
  Month-to-month consumption is highly autocorrelated (lag-1 r ≈ 0.93).
- The test window is three months and does not cover a full seasonal cycle.
- Tree models cannot extrapolate: forecasts level off near 1,180 kWh, so very-high-consumption households are under-predicted.
- Trained on non-smart-meter households understood to be in LECO service areas (not verifiable from the file); **not nationally representative**. The unit (kWh) is assumed from context.
- Feature importance/SHAP describes how the model uses inputs, not causes of consumption.

## Usage
```python
from huggingface_hub import hf_hub_download
from catboost import CatBoostRegressor
path = hf_hub_download("{model_repo}", "catboost_model.cbm")  # add revision="<commit sha>" to pin
model = CatBoostRegressor().load_model(path)
```
Build features with `compute_features` from the GitHub repository (`src/features.py`) to guarantee identical definitions.

## Attribution
Data: LIRNEasia, CC BY 4.0. Model artifacts are released under the same licence.
"""


def build_card(cfg: dict, params: dict, evaluation: dict) -> str:
    hf, cb = cfg["huggingface"], params["catboost"]
    schema = json.loads((ROOT / "models" / "feature_schema.json").read_text())
    overall = evaluation["overall"]
    table = "\n".join(f"| {m} | {v['MAE']:.2f} | {v['RMSE']:.2f} | {v['R2']:.3f} |" for m, v in overall.items())
    boot = evaluation["paired_bootstrap_mae_diff_CatBoost_minus_other"]
    ci = lambda k: f"{boot[k]['ci95'][0]:+.2f} to {boot[k]['ci95'][1]:+.2f} kWh"  # noqa: E731
    return CARD.format(
        username=hf["username"],
        dataset_repo=f"{hf['username']}/{hf['dataset_repo']}",
        model_repo=f"{hf['username']}/{hf['model_repo']}",
        loss=cb["loss_function"], depth=cb["depth"], lr=cb["learning_rate"], l2=cb["l2_leaf_reg"],
        iters=cb["iterations"], seed=params["seed"],
        features=", ".join(schema["features"]),
        n=overall["CatBoost (tuned)"]["n"],
        table=table,
        ci_dt=ci("DecisionTree (baseline)"), ci_pers=ci("Persistence (last month)"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="build the model card and list files, upload nothing")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    hf = cfg["huggingface"]
    repo_id = f"{hf['username']}/{hf['model_repo']}"
    params = json.loads((ROOT / "models" / "best_params.json").read_text())
    evaluation = json.loads((ROOT / "reports" / "evaluation.json").read_text())

    files = {
        "catboost_model.cbm": ROOT / "models" / "catboost_model.cbm",
        "feature_schema.json": ROOT / "models" / "feature_schema.json",
        "best_params.json": ROOT / "models" / "best_params.json",
        "evaluation.json": ROOT / "reports" / "evaluation.json",
        "shap_summary.json": ROOT / "reports" / "shap_summary.json",
    }
    missing = [n for n, p in files.items() if not p.exists()]
    if missing:
        raise SystemExit(f"Missing artifacts (run training/evaluation first): {missing}")

    card = build_card(cfg, params, evaluation)
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name, path in files.items()]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
    if args.dry_run:
        print(card)
        print("Would upload:", [op.path_in_repo for op in operations], "->", repo_id)
        return

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    info = api.create_commit(repo_id, operations=operations, commit_message="Publish WattWise SL CatBoost model, schema, metrics and model card")
    print(f"Published https://huggingface.co/{repo_id}\nCommit SHA (pin with WATTWISE_MODEL_REVISION): {info.oid}")


if __name__ == "__main__":
    main()
