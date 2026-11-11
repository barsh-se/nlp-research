from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from marketnlp.sec import SecEdgarClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official SEC filing documents.")
    parser.add_argument(
        "--cik",
        action="append",
        required=True,
        help="CIK; repeat for multiple issuers",
    )
    parser.add_argument("--form", default="10-K")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--user-agent", required=True, help="Project name and contact email")
    parser.add_argument("--output", default="data/raw/sec")
    args = parser.parse_args()
    client = SecEdgarClient(args.user_agent)
    output = Path(args.output)
    manifests = []
    for cik in args.cik:
        manifest = client.filing_manifest(cik, args.form).head(args.limit)
        for row in manifest.itertuples():
            filename = f"{row.cik}_{row.accessionNumber}_{row.primaryDocument}"
            client.download_primary_document(
                row.cik,
                row.accessionNumber,
                row.primaryDocument,
                output / filename,
            )
        manifests.append(manifest)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(manifests, ignore_index=True).to_csv(output / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
