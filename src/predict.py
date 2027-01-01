"""Inference: validated user input -> forecast + explanation, using the same features as training.

No Streamlit import here, so the logic is unit-testable and reusable.

Model resolution order (first match wins):
  1. $WATTWISE_MODEL_PATH                       local .cbm file
  2. models/catboost_model.cbm                  bundled with the repo (works offline / in Docker)
  3. Hugging Face Hub: $WATTWISE_MODEL_REPO     (default praveesha/wattwise-sl-model), optional
                       $WATTWISE_MODEL_REVISION to pin a version; no token needed for public repos
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

from src.explain import explain_prediction
from src.features import N_LAGS, features_from_history

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL = ROOT / "models" / "catboost_model.cbm"
MODEL_FILENAME = "catboost_model.cbm"
DEFAULT_MODEL_REPO = "praveesha/wattwise-sl-model"

MAX_KWH = 5000.0  # dataset maximum is 3,025 kWh; larger entries are almost certainly typing errors
MODEL_PLATEAU_KWH = 1180.0  # the tree model stops increasing around here (see README limitations)


class InputError(ValueError):
    """User input that cannot be used for a forecast (message is safe to show to the user)."""


def resolve_model_path() -> Path:
    env = os.environ.get("WATTWISE_MODEL_PATH")
    if env:
        path = Path(env)
        if not path.exists():
            raise FileNotFoundError(f"WATTWISE_MODEL_PATH points to a missing file: {path}")
        return path
    if LOCAL_MODEL.exists():
        return LOCAL_MODEL
    from huggingface_hub import hf_hub_download  # imported lazily: only needed when no local model exists

    return Path(
        hf_hub_download(
            repo_id=os.environ.get("WATTWISE_MODEL_REPO", DEFAULT_MODEL_REPO),
            filename=MODEL_FILENAME,
            revision=os.environ.get("WATTWISE_MODEL_REVISION"),
        )
    )


def load_model(path: str | Path | None = None) -> CatBoostRegressor:
    return CatBoostRegressor().load_model(str(path or resolve_model_path()))


def validate_history(values: list[float | None]) -> tuple[list[float], list[str]]:
    """Return (cleaned values, warnings). Raises InputError for unusable input; never guesses values."""
    if len(values) < N_LAGS or any(v is None for v in values[-N_LAGS:]):
        raise InputError(f"Please enter consumption for the last {N_LAGS} months.")
    cleaned = [float(v) for v in values]
    if not np.isfinite(cleaned).all():
        raise InputError("Consumption values must be numbers.")
    if any(v < 0 for v in cleaned):
        raise InputError("Consumption cannot be negative.")
    if any(v > MAX_KWH for v in cleaned):
        raise InputError(f"Values above {MAX_KWH:,.0f} kWh per month are not accepted; please check for typing errors.")
    warnings = []
    recent = cleaned[-N_LAGS:]
    if any(v == 0 for v in recent):
        warnings.append("A zero reading (e.g. vacant home or missing reading) makes the forecast less reliable.")
    if max(recent) > MODEL_PLATEAU_KWH:
        warnings.append(
            f"Consumption above about {MODEL_PLATEAU_KWH:,.0f} kWh/month is rare in the training data; "
            "the model tends to under-predict for such households."
        )
    return cleaned, warnings


@dataclass
class Forecast:
    forecast_kwh: float
    last_month_kwh: float
    change_kwh: float
    change_pct: float | None
    target_month: int
    explanation: dict
    warnings: list[str]


def predict_next_month(model: CatBoostRegressor, values: list[float | None], last_observed_month: int) -> Forecast:
    """Forecast the month after `last_observed_month` from the most recent monthly kWh values (oldest first)."""
    cleaned, warnings = validate_history(values)
    try:
        features = features_from_history(cleaned, last_observed_month)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    explanation = explain_prediction(model, features)
    forecast = float(explanation["forecast_kwh"])  # clipped at 0, identical to evaluation
    last = cleaned[-1]
    return Forecast(
        forecast_kwh=forecast,
        last_month_kwh=last,
        change_kwh=forecast - last,
        change_pct=(forecast - last) / last * 100 if last > 0 else None,
        target_month=int(last_observed_month) % 12 + 1,
        explanation=explanation,
        warnings=warnings,
    )


def load_json(path: Path) -> dict | None:
    """Read an optional report file; returns None if absent instead of inventing content."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
