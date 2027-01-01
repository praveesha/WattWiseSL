"""Data ingestion, validation and cleaning for the LIRNEasia non-smart-meter monthly CSV.

Nothing is dropped silently: every operation is counted in the returned quality report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("household_id", "month", "consumption")


def load_raw(csv_path: str | Path) -> pd.DataFrame:
    """Read the CSV with every column as string so that no value is coerced at read time."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. See README for download instructions.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {df.columns.tolist()}")
    return df[list(REQUIRED_COLUMNS)].copy()


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (long-format clean frame, quality report).

    Operations, each counted in the report:
      * thousands separators ("1,159") are removed -- the value is recoverable;
      * blank / unparseable consumption becomes NaN (kept as a row, never imputed);
      * negative consumption becomes NaN (physically invalid for a consumption reading);
      * exact duplicate rows are removed; conflicting duplicates raise an error.
    """
    report: dict = {"rows_in": int(len(raw))}
    df = raw.copy()
    df["household_id"] = df["household_id"].str.strip()

    df["date"] = pd.to_datetime(df["month"].str.strip(), errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        raise ValueError(f"{bad_dates} rows have an unparseable month value; refusing to continue.")
    df["date"] = df["date"] + pd.offsets.MonthEnd(0)  # normalise to month-end
    report["unparseable_dates"] = bad_dates

    s = df["consumption"].str.strip()
    blank = s.eq("")
    with_sep = s.str.contains(",", regex=False)
    num = pd.to_numeric(s.str.replace(",", "", regex=False).where(~blank), errors="coerce")
    unparseable = num.isna() & ~blank
    report["blank_consumption_to_nan"] = int(blank.sum())
    report["thousands_separator_fixed"] = int(with_sep.sum())
    report["unparseable_consumption_to_nan"] = int(unparseable.sum())

    negative = num < 0
    report["negative_consumption_to_nan"] = int(negative.sum())
    num = num.mask(negative)
    df["consumption"] = num.astype(float)

    exact = df.duplicated(["household_id", "date", "consumption"], keep="first")
    report["exact_duplicate_rows_removed"] = int(exact.sum())
    df = df[~exact]
    conflicting = int(df.duplicated(["household_id", "date"]).sum())
    if conflicting:
        raise ValueError(f"{conflicting} household-month keys have conflicting duplicate values.")
    report["conflicting_duplicates"] = conflicting

    out = df[["household_id", "date", "consumption"]].sort_values(["household_id", "date"]).reset_index(drop=True)
    report["rows_out"] = int(len(out))
    report["nan_consumption_rows"] = int(out["consumption"].isna().sum())
    report["zero_consumption_rows"] = int((out["consumption"] == 0).sum())
    return out, report


def to_wide(long: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Households x consecutive-month grid. Missing household-months are NaN, never filled."""
    months = pd.date_range(long["date"].min(), long["date"].max(), freq="ME")
    wide = long.pivot(index="household_id", columns="date", values="consumption").reindex(columns=months)
    wide = wide.sort_index()
    observed = int(long.shape[0])
    info = {
        "households": int(wide.shape[0]),
        "months": int(wide.shape[1]),
        "first_month": str(months[0].date()),
        "last_month": str(months[-1].date()),
        "grid_cells": int(wide.size),
        "household_months_absent_from_file": int(wide.size - observed),
        "nan_cells_in_grid": int(wide.isna().sum().sum()),
    }
    return wide, info


def load_clean_wide(csv_path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Convenience pipeline used by training, evaluation and scripts."""
    long, clean_report = clean(load_raw(csv_path))
    wide, grid_report = to_wide(long)
    return wide, {"cleaning": clean_report, "grid": grid_report}


def save_report(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
