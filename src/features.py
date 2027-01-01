"""Feature engineering shared by training and inference.

`compute_features` is the single definition of the model inputs. Training builds
features for many households with it; the app builds them for one user with it.
Only past observations (t-1, t-2, t-3) are used to predict month t.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

N_LAGS = 3
FEATURE_COLUMNS = [
    "lag_1",  # consumption 1 month before the target month
    "lag_2",
    "lag_3",
    "roll_mean_3",  # mean of lag_1..lag_3
    "roll_std_3",  # sample std (ddof=1) of lag_1..lag_3
    "month_sin",  # cyclical encoding of the *target* calendar month
    "month_cos",
]
TARGET_COLUMN = "target"


def compute_features(lag_1, lag_2, lag_3, target_month) -> pd.DataFrame:
    """Build the model input frame. Arguments are array-likes of equal length.

    `target_month` is the calendar month (1-12) of the period being predicted.
    """
    l1, l2, l3 = (np.asarray(x, dtype=float) for x in (lag_1, lag_2, lag_3))
    m = np.asarray(target_month, dtype=float)
    stacked = np.stack([l1, l2, l3], axis=1)
    angle = 2.0 * np.pi * (m - 1.0) / 12.0
    frame = pd.DataFrame(
        {
            "lag_1": l1,
            "lag_2": l2,
            "lag_3": l3,
            "roll_mean_3": stacked.mean(axis=1),
            "roll_std_3": stacked.std(axis=1, ddof=1),
            "month_sin": np.sin(angle),
            "month_cos": np.cos(angle),
        }
    )
    return frame[FEATURE_COLUMNS]


def relative_scale(features: pd.DataFrame) -> np.ndarray:
    """Scale for the relative target: recent 3-month mean, floored at 1 kWh to avoid division by zero."""
    return np.maximum(features["roll_mean_3"].to_numpy(dtype=float), 1.0)


def build_supervised_frame(wide: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Turn the households x months grid into (features, target) rows.

    A row for household h and target month t needs lags t-1..t-3 and the target at t
    all observed. Rows with any missing value are dropped and counted (never imputed).
    """
    arr = wide.to_numpy(dtype=float)
    n_hh, n_m = arr.shape
    dates = wide.columns
    frames = []
    for t in range(N_LAGS, n_m):
        feats = compute_features(arr[:, t - 1], arr[:, t - 2], arr[:, t - 3], dates[t].month)
        feats.insert(0, "household_id", wide.index.to_numpy())
        feats.insert(1, "target_date", dates[t])
        feats[TARGET_COLUMN] = arr[:, t]
        frames.append(feats)
    full = pd.concat(frames, ignore_index=True)

    lags_ok = full[["lag_1", "lag_2", "lag_3"]].notna().all(axis=1)
    target_ok = full[TARGET_COLUMN].notna()
    report = {
        "candidate_rows": int(len(full)),
        "dropped_target_missing": int((~target_ok).sum()),
        "dropped_lag_missing_target_present": int((target_ok & ~lags_ok).sum()),
        "retained_rows": int((lags_ok & target_ok).sum()),
        "first_target_month": str(dates[N_LAGS].date()),
        "last_target_month": str(dates[-1].date()),
    }
    return full[lags_ok & target_ok].reset_index(drop=True), report


def features_from_history(values: Sequence[float], last_observed_month: int) -> pd.DataFrame:
    """Inference entry point: features for the month after `last_observed_month`.

    `values` are monthly kWh, oldest first; the most recent `N_LAGS` are used.
    Raises ValueError instead of guessing when the history is unusable.
    """
    if not 1 <= int(last_observed_month) <= 12:
        raise ValueError("last_observed_month must be between 1 and 12.")
    arr = np.asarray(list(values), dtype=float)
    if arr.size < N_LAGS:
        raise ValueError(f"At least {N_LAGS} months of consumption are required; got {arr.size}.")
    recent = arr[-N_LAGS:]
    if not np.isfinite(recent).all() or (recent < 0).any():
        raise ValueError("Consumption values must be finite and non-negative.")
    target_month = int(last_observed_month) % 12 + 1
    return compute_features([recent[-1]], [recent[-2]], [recent[-3]], [target_month])
