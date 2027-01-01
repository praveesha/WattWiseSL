"""Publish the dataset to the Hugging Face dataset repo (CC BY 4.0 permits redistribution with attribution).

Uploads the unmodified monthly_consumption.csv (checksum-verified against the Zenodo release), the source data dictionary,
and a dataset card whose statistics are read from reports/data_inspection.json.

Usage:
    python scripts/publish_dataset.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SHA256 = "3453dcf06b584582392b002a2f583fc3bca7d388d2bbaec8b825dcc264992906"

CARD = """---
license: cc-by-4.0
task_categories:
  - tabular-regression
  - time-series-forecasting
language:
  - en
tags:
  - electricity
  - energy
  - sri-lanka
  - household
pretty_name: Sri Lankan Residential Monthly Electricity Consumption (non-smart-meter)
size_categories:
  - 100K<n<1M
configs:
  - config_name: default
    data_files: data/monthly_consumption.csv
---

# Sri Lankan residential monthly electricity consumption (non-smart-meter)

An **unmodified copy** of `consumption_data/non_smart_meter/monthly_consumption.csv` from the LIRNEasia dataset
*Residential Electricity Consumption: Dataset Combining Multi-round Longitudinal Surveys and Energy Provider Data*,
redistributed under its **CC BY 4.0** licence (as stated in the Zenodo record). It is used by the
[WattWise SL](https://github.com/{username}/WattWiseSL) project to forecast next-month household consumption.

- **Original source:** https://zenodo.org/records/15023048 (also [GitHub](https://github.com/LIRNEasia/SL_electricity_consumption), [Kaggle](https://www.kaggle.com/datasets/lirneasia/sri-lankan-residential-electricity-consumption))
- **Attribution:** LIRNEasia. Please cite the original dataset when using this data.
- **SHA-256 of `data/monthly_consumption.csv`:** `{sha}`

## Columns
| Column | Meaning |
|---|---|
| `household_ID` | Anonymised household identifier (e.g. `ID0001`) |
| `month` | Month-end date (`YYYY-MM-DD`) |
| `consumption` | Monthly consumption. Units are documented inconsistently ("kilowatts (KW)"); values are consistent with monthly kWh and are treated as such in WattWise SL. |

## Coverage and collection period
Verified from the file by `scripts/inspect_data.py`:
- {households:,} households x {months} month-end dates ({first} to {last}) = {rows:,} rows; every household has a row for every month.
- The source documentation says "20 months"; the file actually contains {months}.
- Understood to cover non-smart-meter households in **LECO service areas** (the file has no location field, so this cannot be verified from the data). It is **not** a nationally representative sample of Sri Lankan households.

## Data quality (as found, nothing corrected in this copy)
- {blank:,} blank consumption values; {sep} values use thousands separators (e.g. `"1,159"`), so a plain numeric parse silently turns them into missing values.
- {zeros:,} zero readings (possible vacancy or disconnection); no negative values; no duplicate household-month rows.
- Maximum {maximum:,.0f}, median {median:.0f}.

## Preprocessing in WattWise SL (not applied to this copy)
Separators removed, blanks kept as missing (never imputed), rows with a missing lag or target excluded from supervised training
and counted in a data-quality report.

## Limitations
Single utility region; about two years; household context (survey data) is not included here.

## Also included
`documentation/data_dictionary.csv`: the source data dictionary.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    hf = cfg["huggingface"]
    repo_id = f"{hf['username']}/{hf['dataset_repo']}"
    raw_dir = ROOT / cfg["paths"]["raw_csv"]
    dictionary = raw_dir.parents[1] / "documentation" / "data_dictionary.csv"
    for p in (raw_dir, dictionary):
        if not p.exists():
            raise SystemExit(f"Missing {p}. Run: python scripts/download_data.py")
    digest = hashlib.sha256(raw_dir.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit("CSV does not match the Zenodo release checksum; refusing to publish.")

    ins = json.loads((ROOT / "reports" / "data_inspection.json").read_text())
    card = CARD.format(
        username=hf["username"], sha=digest,
        households=ins["coverage"]["households"], months=ins["coverage"]["months"], rows=ins["rows"],
        first=ins["month_format"]["min"], last=ins["month_format"]["max"],
        blank=ins["consumption_parsing"]["blank_values"], sep=ins["consumption_parsing"]["values_with_thousands_separator"],
        zeros=ins["consumption_stats"]["zero"],
        maximum=ins["consumption_stats"]["describe"]["max"], median=ins["consumption_stats"]["describe"]["50%"],
    )
    operations = [
        CommitOperationAdd("data/monthly_consumption.csv", str(raw_dir)),
        CommitOperationAdd("documentation/data_dictionary.csv", str(dictionary)),
        CommitOperationAdd("README.md", card.encode()),
    ]
    if args.dry_run:
        print(card)
        print("Would upload:", [o.path_in_repo for o in operations], "->", repo_id)
        return
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    info = api.create_commit(repo_id, repo_type="dataset", operations=operations, commit_message="Add monthly consumption CSV, data dictionary and dataset card")
    print(f"Published https://huggingface.co/datasets/{repo_id}\nCommit SHA: {info.oid}")


if __name__ == "__main__":
    main()
