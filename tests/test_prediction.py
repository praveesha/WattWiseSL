import math

import numpy as np
import pytest

from src.features import FEATURE_COLUMNS, features_from_history
from src.predict import InputError, load_model, predict_next_month, validate_history


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_prediction_matches_direct_model_call(model):
    fc = predict_next_month(model, [120.0, 140.0, 160.0], last_observed_month=6)
    direct = max(float(model.predict(features_from_history([120.0, 140.0, 160.0], 6))[0]), 0.0)
    assert fc.forecast_kwh == pytest.approx(direct)
    assert fc.target_month == 7
    assert fc.change_kwh == pytest.approx(fc.forecast_kwh - 160.0)


def test_explanation_is_additive_and_uses_model_features(model):
    fc = predict_next_month(model, [90.0, 100.0, 110.0], last_observed_month=12)
    exp = fc.explanation
    assert exp["raw_prediction_kwh"] == pytest.approx(exp["base_value_kwh"] + sum(e["effect_kwh"] for e in exp["effects"]))
    assert fc.target_month == 1
    assert len(FEATURE_COLUMNS) == 7


def test_only_latest_three_months_are_used(model):
    a = predict_next_month(model, [500.0, 90.0, 100.0, 110.0], 3).forecast_kwh
    b = predict_next_month(model, [90.0, 100.0, 110.0], 3).forecast_kwh
    assert a == pytest.approx(b)


@pytest.mark.parametrize(
    "values",
    [[1.0, 2.0], [1.0, None, 3.0], [1.0, -2.0, 3.0], [1.0, 2.0, 6000.0], [1.0, 2.0, float("nan")], [1.0, 2.0, math.inf]],
)
def test_bad_input_is_rejected_not_guessed(values):
    with pytest.raises(InputError):
        validate_history(values)


def test_zero_and_extreme_values_produce_warnings_not_errors(model):
    fc = predict_next_month(model, [0.0, 0.0, 0.0], 5)
    assert fc.forecast_kwh >= 0 and fc.change_pct is None and fc.warnings
    big = predict_next_month(model, [1500.0, 1600.0, 1700.0], 5)
    assert np.isfinite(big.forecast_kwh) and big.warnings
