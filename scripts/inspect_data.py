"""Reproducible inspection of the LIRNEasia non-smart-meter monthly consumption CSV.

Read-only: no rows are modified or dropped. Every figure in the report is computed
from the file, and the report is written to reports/data_inspection.json.

Usage:
    python scripts/inspect_data.py [--csv PATH] [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CSV = Path("data/raw/data/consumption_data/non_smart_meter/monthly_consumption.csv")
DEFAULT_OUT = Path("reports/data_inspection.json")
REQUIRED_COLUMNS = {"household_id", "month", "consumption"}
N_LAGS = 3  # lags under consideration for the forecasting formulation


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(csv: Path) -> pd.DataFrame:
    """Load everything as strings so nothing is silently coerced at read time."""
    df = pd.read_csv(csv, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def parse_consumption(raw: pd.Series) -> tuple[pd.Series, dict]:
    """Numeric parse with an explicit account of every value that needed special handling."""
    s = raw.str.strip()
    blank = s.eq("")
    has_comma = s.str.contains(",", regex=False)
    cleaned = s.str.replace(",", "", regex=False)
    num = pd.to_numeric(cleaned.where(~blank), errors="coerce")
    unparseable = num.isna() & ~blank
    info = {
        "blank_values": int(blank.sum()),
        "values_with_thousands_separator": int(has_comma.sum()),
        "unparseable_after_comma_removal": int(unparseable.sum()),
        "unparseable_examples": s[unparseable].unique()[:10].tolist(),
    }
    return num, info


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def window_feasibility(wide: pd.DataFrame) -> dict:
    """Count supervised samples (N_LAGS consecutive valid lags + valid next month)."""
    arr = wide.to_numpy(dtype=float)  # households x months, NaN = missing
    n_hh, n_m = arr.shape
    valid = ~np.isnan(arr)
    per_target_month = {}
    for t in range(N_LAGS, n_m):
        ok = valid[:, t - N_LAGS : t + 1].all(axis=1)
        per_target_month[str(wide.columns[t].date())] = int(ok.sum())
    # Lag-1 relationship on valid consecutive pairs (feasibility signal only, not a model result)
    prev, nxt = arr[:, :-1].ravel(), arr[:, 1:].ravel()
    m = ~np.isnan(prev) & ~np.isnan(nxt)
    corr = float(np.corrcoef(prev[m], nxt[m])[0, 1])
    return {
        "n_lags": N_LAGS,
        "samples_per_target_month": per_target_month,
        "total_samples_complete_windows": int(sum(per_target_month.values())),
        "lag1_pearson_correlation_valid_pairs": corr,
    }


def inspect(csv: Path) -> dict:
    df = load_raw(csv)
    report: dict = {
        "file": str(csv),
        "sha256": sha256(csv),
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
    }

    dates = pd.to_datetime(df["month"], format="%Y-%m-%d", errors="coerce")
    report["month_format"] = {
        "unparseable_dates": int(dates.isna().sum()),
        "all_month_end": bool((dates.dropna() == dates.dropna() + pd.offsets.MonthEnd(0)).all()),
        "min": str(dates.min().date()),
        "max": str(dates.max().date()),
        "distinct_months": int(dates.nunique()),
    }
    df["date"] = dates

    cons, cons_info = parse_consumption(df["consumption"])
    df["cons"] = cons
    report["consumption_parsing"] = cons_info
    v = cons.dropna()
    report["consumption_stats"] = {
        "valid_values": int(v.size),
        "negative": int((v < 0).sum()),
        "zero": int((v == 0).sum()),
        "non_integer": int((v % 1 != 0).sum()),
        "describe": {k: float(x) for k, x in v.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).items()},
    }

    report["duplicates"] = {
        "duplicate_household_month": int(df.duplicated(["household_id", "date"]).sum()),
        "fully_duplicated_rows": int(df.duplicated().sum()),
    }

    hh = df["household_id"].nunique()
    months = df["date"].nunique()
    report["coverage"] = {
        "households": int(hh),
        "months": int(months),
        "expected_rows_if_complete_grid": int(hh * months),
        "missing_household_month_rows": int(hh * months - len(df)),
        "household_id_format_sample": df["household_id"].head(3).tolist(),
    }

    wide = df.pivot(index="household_id", columns="date", values="cons").sort_index(axis=1)
    valid = wide.notna()
    valid_per_hh = valid.sum(axis=1)
    report["missingness"] = {
        "missing_or_unparseable_cells": int((~valid).sum().sum()),
        "valid_months_per_household": {
            "min": int(valid_per_hh.min()),
            "median": float(valid_per_hh.median()),
            "households_with_all_months_valid": int((valid_per_hh == months).sum()),
            "households_with_fewer_than_12_valid": int((valid_per_hh < 12).sum()),
        },
        "longest_missing_run_per_household": {
            "max": int(max(longest_run(~r) for r in valid.to_numpy())),
        },
    }

    zeros = wide.eq(0)
    report["zero_consumption"] = {
        "households_with_any_zero": int(zeros.any(axis=1).sum()),
        "households_with_all_valid_values_zero": int((zeros.sum(axis=1) == valid_per_hh).sum()),
        "households_with_zero_run_ge_3": int(sum(longest_run(r) >= 3 for r in zeros.to_numpy())),
    }

    monthly = df.groupby("date")["cons"].agg(["count", "median", "mean"])
    report["monthly_summary"] = {
        str(k.date()): {"valid": int(r["count"]), "median": float(r["median"]), "mean": float(r["mean"])}
        for k, r in monthly.iterrows()
    }
    report["window_feasibility"] = window_feasibility(wide)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}. See README for download instructions.")
    report = inspect(args.csv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "monthly_summary"}, indent=2))
    print(f"\nReport written to {args.out}")


if __name__ == "__main__":
    main()
