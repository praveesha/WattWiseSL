from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor

from src.explain import explain_prediction, global_importance, shap_contributions, target_month_from_features
from src.features import FEATURE_COLUMNS, compute_features, features_from_history

MODEL_PATH = Path("models/catboost_model.cbm")
pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="trained model not available")


@pytest.fixture(scope="module")
def model() -> CatBoostRegressor:
    return CatBoostRegressor().load_model(str(MODEL_PATH))


def test_shap_values_are_additive(model):
    X = compute_features([100, 250, 40, 900], [110, 240, 60, 800], [90, 260, 0, 700], [1, 5, 9, 12])
    contrib, base = shap_contributions(model, X)
    np.testing.assert_allclose(base + contrib.sum(axis=1).to_numpy(), model.predict(X), atol=1e-6)
    assert list(contrib.columns) == FEATURE_COLUMNS


def test_shap_rejects_wrong_feature_order(model):
    X = compute_features([100], [110], [90], [3])[FEATURE_COLUMNS[::-1]]
    with pytest.raises(ValueError):
        shap_contributions(model, X)


def test_target_month_roundtrip():
    for month in range(1, 13):
        row = compute_features([1], [1], [1], [month]).iloc[0]
        assert target_month_from_features(row) == month


def test_explanation_is_consistent_with_prediction(model):
    X = features_from_history([120.0, 130.0, 150.0], last_observed_month=8)  # target: September
    e = explain_prediction(model, X)
    assert e["forecast_kwh"] == pytest.approx(max(float(model.predict(X)[0]), 0.0))
    assert sum(x["effect_kwh"] for x in e["effects"]) + e["base_value_kwh"] == pytest.approx(e["raw_prediction_kwh"])
    assert "September" in e["text"] and "not why your household uses energy" in e["text"]


def test_global_importance_sorted(model):
    X = compute_features([100, 250, 40], [110, 240, 60], [90, 260, 0], [1, 5, 9])
    imp = global_importance(shap_contributions(model, X)[0])
    assert imp.is_monotonic_decreasing
