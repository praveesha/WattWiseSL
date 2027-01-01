"""Model training: DecisionTree baseline and Optuna-tuned CatBoost.

Protocol (chronological, no random split):
  1. Fit/tune on the TRAIN block, select hyper-parameters by MAE on the VALIDATION block.
  2. Refit the chosen configuration on TRAIN+VAL.
  3. The TEST block is touched only in src/evaluate.py.

Run:  python -m src.train
"""
from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

from src.data import load_clean_wide, save_report
from src.features import FEATURE_COLUMNS, N_LAGS, TARGET_COLUMN, build_supervised_frame, relative_scale
from src.split import chronological_split

log = logging.getLogger("wattwise.train")

CATBOOST_FILE = "catboost_model.cbm"
TREE_FILE = "decision_tree.joblib"
PARAMS_FILE = "best_params.json"
SCHEMA_FILE = "feature_schema.json"


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def prepare_data(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Raw CSV -> supervised frame (all blocks) plus the data-quality report."""
    wide, data_report = load_clean_wide(cfg["paths"]["raw_csv"])
    frame, feat_report = build_supervised_frame(wide)
    data_report["supervised_frame"] = feat_report
    return frame, data_report


def xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]


def clip_nonneg(pred) -> np.ndarray:
    """Consumption cannot be negative; applied identically in evaluation and the app."""
    return np.clip(np.asarray(pred, dtype=float), 0.0, None)


def fit_tree(params: dict, frame: pd.DataFrame, seed: int) -> DecisionTreeRegressor:
    X, y = xy(frame)
    return DecisionTreeRegressor(random_state=seed, **params).fit(X, y)


def tune_tree(train: pd.DataFrame, val: pd.DataFrame, cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Small exhaustive grid: the baseline gets a fair, but cheap, tuning budget."""
    grid = cfg["decision_tree"]
    Xv, yv = xy(val)
    rows = []
    for depth, leaf in itertools.product(grid["max_depth"], grid["min_samples_leaf"]):
        params = {"max_depth": depth, "min_samples_leaf": leaf}
        model = fit_tree(params, train, cfg["seed"])
        rows.append({**params, "val_mae": mean_absolute_error(yv, clip_nonneg(model.predict(Xv)))})
    results = pd.DataFrame(rows).sort_values("val_mae").reset_index(drop=True)
    best = {k: int(results.loc[0, k]) for k in ("max_depth", "min_samples_leaf")}
    return best, results


def catboost_model(params: dict, seed: int, iterations: int, early_stopping_rounds: int | None = None) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        random_seed=seed,
        eval_metric="MAE",
        early_stopping_rounds=early_stopping_rounds,
        allow_writing_files=False,
        verbose=0,
        **params,
    )


def cb_pool(frame: pd.DataFrame, mode: str) -> Pool:
    """Training pool. In 'relative' mode the label is target/scale and each row is weighted by its
    scale, so a weighted MAE on the ratio equals the MAE in kWh."""
    X, y = xy(frame)
    if mode == "relative":
        scale = relative_scale(X)
        return Pool(X, y.to_numpy() / scale, weight=scale)
    return Pool(X, y)


def predict_catboost(model: CatBoostRegressor, X: pd.DataFrame, mode: str) -> np.ndarray:
    """kWh prediction, identical in evaluation and in the app."""
    raw = np.asarray(model.predict(X), dtype=float)
    if mode == "relative":
        raw = raw * relative_scale(X)
    return clip_nonneg(raw)


def fit_catboost(params: dict, frame: pd.DataFrame, seed: int, iterations: int, mode: str = "absolute") -> CatBoostRegressor:
    return catboost_model(params, seed, iterations).fit(cb_pool(frame, mode))


def tune_catboost(train: pd.DataFrame, val: pd.DataFrame, cfg: dict, mode: str = "absolute") -> tuple[dict, int, pd.DataFrame]:
    """Optuna (TPE) search; objective = validation MAE (kWh) with early stopping on the validation block."""
    cb = cfg["catboost"]
    train_pool, val_pool = cb_pool(train, mode), cb_pool(val, mode)
    Xv, yv = xy(val)
    losses = cb["loss_functions_relative"] if mode == "relative" else cb["loss_functions"]

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "loss_function": trial.suggest_categorical("loss_function", losses),
        }
        model = catboost_model(params, cfg["seed"], cb["max_iterations"], cb["early_stopping_rounds"])
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        trial.set_user_attr("best_iteration", int(model.get_best_iteration()))
        return mean_absolute_error(yv, predict_catboost(model, Xv, mode))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    study.optimize(objective, n_trials=cb["n_trials"])
    best = study.best_trial
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    return dict(best.params), int(best.user_attrs["best_iteration"]) + 1, trials.sort_values("value")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    seed = cfg["seed"]
    models_dir, reports_dir = Path(cfg["paths"]["models_dir"]), Path(cfg["paths"]["reports_dir"])
    models_dir.mkdir(exist_ok=True)

    frame, data_report = prepare_data(cfg)
    train, val, test, split_info = chronological_split(frame, cfg["split"]["val_months"], cfg["split"]["test_months"])
    data_report["split"] = split_info
    save_report(data_report, reports_dir / "data_quality.json")
    log.info("Split: %s", json.dumps(split_info))

    log.info("Tuning DecisionTree baseline ...")
    tree_params, tree_grid = tune_tree(train, val, cfg)
    tree_grid.to_csv(reports_dir / "decision_tree_grid.csv", index=False)
    log.info("Best tree %s  val MAE=%.3f", tree_params, tree_grid.loc[0, "val_mae"])

    results: dict[str, tuple[dict, int, pd.DataFrame]] = {}
    for mode in cfg["catboost"]["target_modes"]:
        log.info("Tuning CatBoost (%s target) with Optuna (%d trials) ...", mode, cfg["catboost"]["n_trials"])
        results[mode] = tune_catboost(train, val, cfg, mode)
        results[mode][2].to_csv(reports_dir / f"optuna_trials_{mode}.csv", index=False)
        log.info("  %s: %s iterations=%d val MAE=%.3f", mode, results[mode][0], results[mode][1], results[mode][2].iloc[0]["value"])
    mode = min(results, key=lambda m: results[m][2].iloc[0]["value"])  # selection on validation only
    cb_params, cb_iterations, trials = results[mode]
    log.info("Selected target mode: %s", mode)

    trainval = pd.concat([train, val], ignore_index=True)
    joblib.dump(fit_tree(tree_params, trainval, seed), models_dir / TREE_FILE)
    fit_catboost(cb_params, trainval, seed, cb_iterations, mode).save_model(str(models_dir / CATBOOST_FILE), format="cbm")

    (models_dir / PARAMS_FILE).write_text(
        json.dumps(
            {
                "seed": seed,
                "decision_tree": {**tree_params, "val_mae": float(tree_grid.loc[0, "val_mae"])},
                "catboost": {
                    **cb_params,
                    "iterations": cb_iterations,
                    "val_mae": float(trials.iloc[0]["value"]),
                    "target_mode": mode,
                },
                "catboost_val_mae_by_mode": {m: float(r[2].iloc[0]["value"]) for m, r in results.items()},
                "fit_on": "train+val",
                "split": split_info,
            },
            indent=2,
        )
    )
    (models_dir / SCHEMA_FILE).write_text(
        json.dumps(
            {
                "features": FEATURE_COLUMNS,
                "n_lags": N_LAGS,
                "target": "consumption (kWh) of the month after the last observed month",
                "catboost_target_mode": mode,
                "relative_mode_note": "model predicts target / max(roll_mean_3, 1); multiply by that scale to get kWh",
                "prediction_post_processing": "clip at 0",
            },
            indent=2,
        )
    )
    log.info("Saved models to %s", models_dir)


if __name__ == "__main__":
    main()
