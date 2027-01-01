"""Download only the files this project needs from the LIRNEasia Zenodo archive (CC BY 4.0).

The full archive is ~1.2 GB; HTTP range requests fetch just the monthly consumption CSV,
its data dictionary and the dataset readme (~2 MB).

Usage:
    python scripts/download_data.py [--dest data/raw]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from remotezip import RemoteZip

ZENODO_URL = "https://zenodo.org/api/records/15023048/files/data.zip/content"
FILES = [
    "data/consumption_data/non_smart_meter/monthly_consumption.csv",
    "data/consumption_data/documentation/data_dictionary.csv",
    "data/readme.md",
]
EXPECTED_SHA256 = "3453dcf06b584582392b002a2f583fc3bca7d388d2bbaec8b825dcc264992906"  # monthly_consumption.csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    with RemoteZip(ZENODO_URL) as archive:
        for name in FILES:
            archive.extract(name, args.dest)
            print(f"extracted {name}")

    csv = args.dest / FILES[0]
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"Checksum mismatch for {csv}: got {digest}. The upstream file may have changed.")
    print(f"OK: {csv} (sha256 verified)")


if __name__ == "__main__":
    main()
