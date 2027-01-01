"""Explainability for the CatBoost model using exact TreeSHAP values.

CatBoost computes SHAP values natively (``type="ShapValues"``), so no extra dependency is needed.
For the supported (absolute-target) model, every prediction decomposes as

    raw_prediction = base_value + sum(feature contributions)        (all in kWh)

The final forecast is that raw prediction clipped at 0 kWh. SHAP describes how the *model* uses its
inputs; it is not evidence of causation. Correlated inputs (e.g. lag_1 and the 3-month mean) share credit.

Run to generate report artifacts:  python -m src.explain
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from src.features import FEATURE_COLUMNS

log = logging.getLogger("wattwise.explain")

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

# SHAP features shown to users; the sine/cosine pair is merged into one "season" effect.
GROUPS: dict[str, list[str]] = {
    "Last month": ["lag_1"],
    "Two months ago": ["lag_2"],
    "Three months ago": ["lag_3"],
    "3-month average": ["roll_mean_3"],
    "Month-to-month variability": ["roll_std_3"],
    "Time of year": ["month_sin", "month_cos"],
}


def shap_contributions(model: CatBoostRegressor, features: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Per-feature SHAP contributions (kWh) and the model's base value (expected raw prediction)."""
    if list(features.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Features must be exactly {FEATURE_COLUMNS} in this order.")
    values = model.get_feature_importance(Pool(features), type="ShapValues")
    contrib = pd.DataFrame(values[:, :-1], columns=FEATURE_COLUMNS, index=features.index)
    return contrib, float(values[0, -1])


def grouped(contrib: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({name: contrib[cols].sum(axis=1) for name, cols in GROUPS.items()})


def target_month_from_features(row: pd.Series) -> int:
    """Recover the calendar month (1-12) encoded by month_sin/month_cos."""
    angle = np.arctan2(row["month_sin"], row["month_cos"]) % (2 * np.pi)
    return int(round(angle * 12 / (2 * np.pi))) % 12 + 1


def _value_text(group: str, row: pd.Series) -> str:
    if group == "Last month":
        return f"{row['lag_1']:.0f} kWh"
    if group == "Two months ago":
        return f"{row['lag_2']:.0f} kWh"
    if group == "Three months ago":
        return f"{row['lag_3']:.0f} kWh"
    if group == "3-month average":
        return f"{row['roll_mean_3']:.0f} kWh"
    if group == "Month-to-month variability":
        return f"std {row['roll_std_3']:.0f} kWh"
    return MONTH_NAMES[target_month_from_features(row) - 1]


def explain_prediction(model: CatBoostRegressor, features: pd.DataFrame, min_effect_kwh: float = 0.5) -> dict:
    """Explain a single prediction (one-row feature frame) in structured form plus plain language."""
    if len(features) != 1:
        raise ValueError("explain_prediction expects exactly one row.")
    contrib, base = shap_contributions(model, features)
    g = grouped(contrib).iloc[0]
    row = features.iloc[0]
    raw = base + float(contrib.iloc[0].sum())
    forecast = max(raw, 0.0)

    effects = [
        {"factor": name, "value": _value_text(name, row), "effect_kwh": float(g[name])}
        for name in g.index
    ]
    effects.sort(key=lambda e: abs(e["effect_kwh"]), reverse=True)

    lines = [
        f"On average the model forecasts {base:.0f} kWh. For your inputs it forecasts {forecast:.0f} kWh, "
        f"{abs(forecast - base):.0f} kWh {'above' if forecast >= base else 'below'} that average."
    ]
    for e in effects:
        if abs(e["effect_kwh"]) < min_effect_kwh:
            continue
        direction = "raised" if e["effect_kwh"] > 0 else "lowered"
        lines.append(f"- {e['factor']} ({e['value']}) {direction} the forecast by about {abs(e['effect_kwh']):.0f} kWh.")
    if raw < 0:
        lines.append("The model's raw output was negative, so the forecast is shown as 0 kWh.")
    lines.append(
        "These effects describe how the model uses your numbers, not why your household uses energy. "
        "Related inputs such as last month and the 3-month average share credit."
    )
    return {
        "base_value_kwh": base,
        "raw_prediction_kwh": raw,
        "forecast_kwh": forecast,
        "effects": effects,
        "text": "\n".join(lines),
    }


def global_importance(contrib: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value (kWh) per displayed factor, largest first."""
    return grouped(contrib).abs().mean().sort_values(ascending=False)


def plot_summary(contrib: pd.DataFrame, features: pd.DataFrame, path: Path, max_points: int = 3000, seed: int = 0) -> None:
    """Beeswarm-style SHAP summary: x = effect on forecast (kWh), colour = feature value (low to high)."""
    order = contrib.abs().mean().sort_values().index.tolist()
    idx = np.random.default_rng(seed).choice(len(contrib), size=min(max_points, len(contrib)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rng = np.random.default_rng(seed + 1)
    for y, name in enumerate(order):
        x = contrib[name].to_numpy()[idx]
        v = features[name].to_numpy()[idx]
        lo, hi = np.percentile(v, [1, 99])
        c = np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(v)
        sc = ax.scatter(x, y + rng.uniform(-0.3, 0.3, len(x)), c=c, cmap="coolwarm", s=6, alpha=0.6, linewidths=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("SHAP value: effect on forecast (kWh)")
    ax.set_title("CatBoost SHAP summary (test rows)")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["low", "high"])
    cbar.set_label("feature value")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_global(importance: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    importance.sort_values().plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel("Mean |SHAP| (kWh)")
    ax.set_title("Global importance: average effect on forecast (not causal)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_individual(explanation: dict, path: Path) -> None:
    effects = explanation["effects"][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = ["#c0392b" if e["effect_kwh"] > 0 else "#2471a3" for e in effects]
    ax.barh([f"{e['factor']} ({e['value']})" for e in effects], [e["effect_kwh"] for e in effects], color=colors)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Effect on forecast (kWh)")
    ax.set_title(
        f"Example explanation: base {explanation['base_value_kwh']:.0f} kWh -> forecast {explanation['forecast_kwh']:.0f} kWh"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from src.split import chronological_split
    from src.train import CATBOOST_FILE, PARAMS_FILE, load_config, prepare_data

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    models_dir, reports_dir = Path(cfg["paths"]["models_dir"]), Path(cfg["paths"]["reports_dir"])
    params = json.loads((models_dir / PARAMS_FILE).read_text())
    if params["catboost"].get("target_mode", "absolute") != "absolute":
        raise NotImplementedError("SHAP decomposition here assumes the absolute-target model.")

    model = CatBoostRegressor().load_model(str(models_dir / CATBOOST_FILE))
    frame, _ = prepare_data(cfg)
    _, _, test, _ = chronological_split(frame, cfg["split"]["val_months"], cfg["split"]["test_months"])
    X = test[FEATURE_COLUMNS]

    contrib, base = shap_contributions(model, X)
    raw = model.predict(X)
    max_err = float(np.abs(base + contrib.sum(axis=1).to_numpy() - raw).max())
    if max_err > 1e-3:
        raise RuntimeError(f"SHAP values are not additive (max error {max_err:.4g} kWh).")
    log.info("SHAP additivity check passed (max abs error %.2e kWh)", max_err)

    importance = global_importance(contrib)
    summary = {
        "n_rows": int(len(X)),
        "base_value_kwh": base,
        "additivity_max_abs_error_kwh": max_err,
        "mean_abs_shap_kwh_by_factor": importance.to_dict(),
        "mean_abs_shap_kwh_by_raw_feature": contrib.abs().mean().sort_values(ascending=False).to_dict(),
        "catboost_native_feature_importance_pct": dict(zip(FEATURE_COLUMNS, map(float, model.get_feature_importance()))),
    }
    (reports_dir / "shap_summary.json").write_text(json.dumps(summary, indent=2))

    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    plot_summary(contrib, X, fig_dir / "shap_summary.png")
    plot_global(importance, fig_dir / "shap_global_importance.png")
    example = explain_prediction(model, X.iloc[[len(X) // 2]])  # middle row: arbitrary, not cherry-picked
    plot_individual(example, fig_dir / "shap_example_explanation.png")
    (reports_dir / "shap_example_explanation.txt").write_text(example["text"] + "\n")
    print(importance.round(2).to_string())
    print()
    print(example["text"])


if __name__ == "__main__":
    main()
