import numpy as np
import pandas as pd
import pytest

from src.data import clean, to_wide
from src.features import FEATURE_COLUMNS, build_supervised_frame, compute_features, features_from_history


def _raw(rows):
    return pd.DataFrame(rows, columns=["household_id", "month", "consumption"])


def test_clean_handles_separators_blanks_and_reports_counts():
    raw = _raw([
        ("A", "2023-01-31", "1,159"),
        ("A", "2023-02-28", ""),
        ("A", "2023-03-31", "-5"),
        ("A", "2023-04-30", "100"),
    ])
    out, rep = clean(raw)
    assert out["consumption"].iloc[0] == 1159
    assert rep["thousands_separator_fixed"] == 1
    assert rep["blank_consumption_to_nan"] == 1
    assert rep["negative_consumption_to_nan"] == 1
    assert out["consumption"].isna().sum() == 2
    assert rep["rows_in"] == rep["rows_out"] == 4  # nothing silently dropped


def test_clean_rejects_conflicting_duplicates():
    raw = _raw([("A", "2023-01-31", "10"), ("A", "2023-01-31", "20")])
    with pytest.raises(ValueError):
        clean(raw)


def test_wide_grid_keeps_absent_months_as_nan():
    raw = _raw([("A", "2023-01-31", "1"), ("A", "2023-03-31", "3"), ("B", "2023-01-31", "5"),
                ("B", "2023-02-28", "6"), ("B", "2023-03-31", "7")])
    wide, info = to_wide(clean(raw)[0])
    assert wide.shape == (2, 3)
    assert np.isnan(wide.loc["A"].iloc[1])
    assert info["household_months_absent_from_file"] == 1


def test_features_use_only_past_values_and_correct_target():
    wide = pd.DataFrame(
        [[10.0, 20.0, 30.0, 40.0, 50.0]],
        index=["A"],
        columns=pd.date_range("2023-01-31", periods=5, freq="ME"),
    )
    frame, rep = build_supervised_frame(wide)
    assert len(frame) == 2
    first = frame.iloc[0]
    assert (first.lag_1, first.lag_2, first.lag_3, first.target) == (30, 20, 10, 40)
    assert first.roll_mean_3 == 20 and first.roll_std_3 == 10
    assert first.target_date == pd.Timestamp("2023-04-30")
    assert rep["retained_rows"] == 2


def test_rows_with_missing_lag_or_target_are_dropped_and_counted():
    vals = [10.0, np.nan, 30.0, 40.0, 50.0, 60.0]
    wide = pd.DataFrame([vals], index=["A"], columns=pd.date_range("2023-01-31", periods=6, freq="ME"))
    frame, rep = build_supervised_frame(wide)
    # targets at positions 3,4,5: pos3 needs lag at pos1 (NaN) -> dropped; pos4 needs pos1 (NaN) -> dropped
    assert len(frame) == 1 and frame.iloc[0].target == 60
    assert rep["dropped_lag_missing_target_present"] == 2


def test_inference_features_match_training_definition():
    hist = [100.0, 120.0, 140.0]
    inf = features_from_history(hist, last_observed_month=3)  # predicting April
    train = compute_features([140.0], [120.0], [100.0], [4])
    pd.testing.assert_frame_equal(inf, train)
    assert list(inf.columns) == FEATURE_COLUMNS


def test_inference_uses_latest_three_and_validates():
    a = features_from_history([1.0, 2.0, 3.0, 4.0, 5.0], 12)
    b = features_from_history([3.0, 4.0, 5.0], 12)
    pd.testing.assert_frame_equal(a, b)
    assert a.month_cos.iloc[0] == pytest.approx(1.0)  # target = January
    with pytest.raises(ValueError):
        features_from_history([1.0, 2.0], 5)
    with pytest.raises(ValueError):
        features_from_history([1.0, -2.0, 3.0], 5)
    with pytest.raises(ValueError):
        features_from_history([1.0, 2.0, float("nan")], 5)
