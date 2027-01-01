"""Chronological and household-holdout splits."""
from __future__ import annotations

import numpy as np
import pandas as pd


def chronological_split(
    frame: pd.DataFrame, val_months: int, test_months: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Split by target month: oldest -> train, then validation, latest -> test."""
    months = np.sort(frame["target_date"].unique())
    if len(months) <= val_months + test_months:
        raise ValueError("Not enough target months for the requested validation/test sizes.")
    test_set = months[-test_months:]
    val_set = months[-(test_months + val_months) : -test_months]
    train_set = months[: -(test_months + val_months)]
    d = frame["target_date"]
    train, val, test = (frame[d.isin(s)].reset_index(drop=True) for s in (train_set, val_set, test_set))
    info = {
        name: {
            "target_months": [str(pd.Timestamp(x).date()) for x in (s[0], s[-1])],
            "n_months": int(len(s)),
            "rows": int(len(part)),
        }
        for name, s, part in (("train", train_set, train), ("val", val_set, val), ("test", test_set, test))
    }
    return train, val, test, info


def holdout_households(household_ids, fraction: float, seed: int) -> set[str]:
    """Deterministically choose households that are never used for fitting."""
    ids = np.array(sorted(set(household_ids)))
    rng = np.random.default_rng(seed)
    n = int(round(len(ids) * fraction))
    return set(rng.choice(ids, size=n, replace=False).tolist())
