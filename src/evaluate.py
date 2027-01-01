"""Chronological test-set evaluation, household-holdout check, and report figures.

Run after training:  python -m src.evaluate
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.features import FEATURE_COLUMNS, TARGET_COLUMN
from src.split import chronological_split, holdout_households
from src.train import (
    CATBOOST_FILE,
    PARAMS_FILE,
    TREE_FILE,
    clip_nonneg,
    fit_catboost,
    predict_catboost,
    fit_tree,
    load_config,
    prepare_data,
    xy,
)

log = logging.getLogger("wattwise.evaluate")
MODELS = ["Persistence (last month)", "Mean of last 3 months", "DecisionTree (baseline)", "CatBoost (tuned)"]
BANDS = [(0, 50), (50, 150), (150, 300), (300, np.inf)]


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def predict_all(frame: pd.DataFrame, tree, cat, mode: str = "absolute") -> dict[str, np.ndarray]:
    X, _ = xy(frame)
    return {
        MODELS[0]: frame["lag_1"].to_numpy(),
        MODELS[1]: frame["roll_mean_3"].to_numpy(),
        MODELS[2]: clip_nonneg(tree.predict(X)),
        MODELS[3]: predict_catboost(cat, X, mode),
    }


def paired_household_bootstrap(frame, pred_a, pred_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% CI for MAE(a) - MAE(b), resampling households (rows of one household are correlated)."""
    d = np.abs(frame[TARGET_COLUMN].to_numpy() - pred_a) - np.abs(frame[TARGET_COLUMN].to_numpy() - pred_b)
    g = pd.DataFrame({"h": frame["household_id"].to_numpy(), "d": d}).groupby("h")["d"].agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    diffs = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean_mae_diff_a_minus_b": float(d.mean()), "ci95": [float(lo), float(hi)]}


def evaluate_block(frame: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    y = frame[TARGET_COLUMN].to_numpy()
    no_zero_lags = (frame[["lag_1", "lag_2", "lag_3"]] > 0).all(axis=1).to_numpy()
    out = {"overall": {m: regression_metrics(y, p) for m, p in preds.items()}}
    out["lags_all_positive"] = {m: regression_metrics(y[no_zero_lags], p[no_zero_lags]) for m, p in preds.items()}
    out["by_target_month"] = {
        str(pd.Timestamp(d).date()): {m: regression_metrics(y[mask], p[mask]) for m, p in preds.items()}
        for d in np.sort(frame["target_date"].unique())
        for mask in [(frame["target_date"] == d).to_numpy()]
    }
    band_key = frame["roll_mean_3"].to_numpy()
    out["by_recent_consumption_band_kWh"] = {}
    for lo, hi in BANDS:
        mask = (band_key >= lo) & (band_key < hi)
        if mask.any():
            out["by_recent_consumption_band_kWh"][f"{lo}-{hi}"] = {
                m: regression_metrics(y[mask], p[mask]) for m, p in preds.items()
            }
    return out


def household_holdout_check(frame, cfg, tree_params, cb_params, cb_iters, mode: str = "absolute") -> dict:
    """Refit on seen households only (train+val period), test on later months for seen vs unseen households."""
    train, val, test, _ = chronological_split(frame, cfg["split"]["val_months"], cfg["split"]["test_months"])
    held = holdout_households(frame["household_id"].unique(), cfg["holdout"]["household_fraction"], cfg["seed"])
    trainval = pd.concat([train, val], ignore_index=True)
    fit_part = trainval[~trainval["household_id"].isin(held)]
    tree = fit_tree(tree_params, fit_part, cfg["seed"])
    cat = fit_catboost(cb_params, fit_part, cfg["seed"], cb_iters, mode)
    result = {"n_holdout_households": len(held), "fit_rows": int(len(fit_part))}
    for name, part in (
        ("seen_households", test[~test["household_id"].isin(held)]),
        ("unseen_households", test[test["household_id"].isin(held)]),
    ):
        preds = predict_all(part, tree, cat, mode)
        y = part[TARGET_COLUMN]
        result[name] = {m: regression_metrics(y, p) for m, p in preds.items()}
    return result


def plots(test: pd.DataFrame, preds: dict[str, np.ndarray], cat: CatBoostRegressor, comparison: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    y = test[TARGET_COLUMN].to_numpy()
    p = preds[MODELS[3]]
    res = y - p

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, (name, lim) in zip(ax, (("full range", None), ("zoom 0-500 kWh", 500))):
        a.hexbin(y, p, gridsize=60, bins="log", cmap="viridis", mincnt=1)
        top = lim or max(y.max(), p.max())
        a.plot([0, top], [0, top], "r--", lw=1, label="perfect prediction")
        if lim:
            a.set_xlim(0, lim); a.set_ylim(0, lim)
        a.set_xlabel("Actual kWh"); a.set_ylabel("Predicted kWh"); a.set_title(f"CatBoost: actual vs predicted ({name})")
        a.legend()
    fig.tight_layout(); fig.savefig(out / "actual_vs_predicted.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].hexbin(p, res, gridsize=60, bins="log", cmap="viridis", mincnt=1, extent=(0, 600, -300, 300))
    ax[0].axhline(0, color="r", ls="--", lw=1)
    ax[0].set_xlabel("Predicted kWh"); ax[0].set_ylabel("Residual (actual - predicted)"); ax[0].set_title("Residuals vs predicted (zoom)")
    ax[1].hist(res, bins=np.linspace(-300, 300, 121), color="#3b6ea5")
    ax[1].axvline(0, color="r", ls="--", lw=1)
    ax[1].set_xlabel("Residual (kWh)"); ax[1].set_ylabel("Count"); ax[1].set_title(f"Error distribution (|res|>300 kWh: {(np.abs(res) > 300).sum()} rows not shown)")
    fig.tight_layout(); fig.savefig(out / "residual_analysis.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in (MODELS[2], MODELS[3]):
        ax.hist(np.abs(y - preds[m]), bins=np.linspace(0, 200, 81), alpha=0.55, label=m)
    ax.set_xlabel("Absolute error (kWh)"); ax.set_ylabel("Count"); ax.set_title("Absolute error distribution (zoom 0-200)"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "absolute_error_distribution.png", dpi=150); plt.close(fig)

    imp = pd.Series(cat.get_feature_importance(), index=FEATURE_COLUMNS).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(imp.index, imp.values, color="#3b6ea5")
    ax.set_xlabel("PredictionValuesChange (%)"); ax.set_title("CatBoost feature importance (not causal)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    comparison["MAE"].plot.barh(ax=ax, color="#3b6ea5")
    ax.invert_yaxis(); ax.set_xlabel("Test MAE (kWh, lower is better)"); ax.set_title("Model comparison on held-out future months")
    fig.tight_layout(); fig.savefig(out / "model_comparison.png", dpi=150); plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    models_dir, reports_dir = Path(cfg["paths"]["models_dir"]), Path(cfg["paths"]["reports_dir"])
    params = json.loads((models_dir / PARAMS_FILE).read_text())

    frame, _ = prepare_data(cfg)
    train, val, test, split_info = chronological_split(frame, cfg["split"]["val_months"], cfg["split"]["test_months"])
    if split_info != params["split"]:
        raise RuntimeError("Data/split differs from the one used in training; re-run `python -m src.train`.")

    tree = joblib.load(models_dir / TREE_FILE)
    cat = CatBoostRegressor().load_model(str(models_dir / CATBOOST_FILE))
    mode = params["catboost"]["target_mode"]
    preds = predict_all(test, tree, cat, mode)

    results = evaluate_block(test, preds)
    results["paired_bootstrap_mae_diff_CatBoost_minus_other"] = {
        m: paired_household_bootstrap(test, preds[MODELS[3]], preds[m]) for m in MODELS[:3]
    }
    tp = {k: v for k, v in params["catboost"].items() if k not in ("iterations", "val_mae", "target_mode")}
    tree_p = {k: v for k, v in params["decision_tree"].items() if k != "val_mae"}
    results["household_holdout"] = household_holdout_check(frame, cfg, tree_p, tp, params["catboost"]["iterations"], mode)
    results["split"] = split_info
    results["hyperparameters"] = {k: params[k] for k in ("decision_tree", "catboost")}
    results["notes"] = [
        "Test block was not used for fitting or hyper-parameter selection.",
        "Final models were refit on train+val before testing.",
        "Predictions are clipped at 0 kWh.",
    ]
    (reports_dir / "evaluation.json").write_text(json.dumps(results, indent=2))

    comparison = pd.DataFrame(results["overall"]).T[["MAE", "RMSE", "R2", "n"]]
    comparison.to_csv(reports_dir / "model_comparison.csv")
    (reports_dir / "model_comparison.md").write_text(comparison.round(3).to_string())
    plots(test, preds, cat, comparison, reports_dir / "figures")
    print(comparison.round(3).to_string())
    log.info("Wrote evaluation.json, model_comparison.csv/md and figures to %s", reports_dir)


if __name__ == "__main__":
    main()
