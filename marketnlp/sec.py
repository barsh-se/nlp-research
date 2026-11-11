from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class SecEdgarClient:
    """Small SEC EDGAR client with identification, throttling and raw caching."""

    user_agent: str
    pause_seconds: float = 0.12

    def _get(self, url: str) -> bytes:
        if "@" not in self.user_agent:
            raise ValueError("Use a descriptive user agent containing a contact email")
        request = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            payload = response.read()
        time.sleep(self.pause_seconds)
        return payload

    def submissions(self, cik: str) -> dict[str, object]:
        cik = str(cik).zfill(10)
        return json.loads(self._get(f"https://data.sec.gov/submissions/CIK{cik}.json"))

    def filing_manifest(self, cik: str, form_type: str = "10-K") -> pd.DataFrame:
        payload = self.submissions(cik)
        recent = pd.DataFrame(payload["filings"]["recent"])
        keep = recent[recent["form"] == form_type].copy()
        keep["cik"] = str(cik).zfill(10)
        keep["ticker"] = (payload.get("tickers") or [None])[0]
        return keep[
            [
                "accessionNumber",
                "cik",
                "ticker",
                "form",
                "filingDate",
                "reportDate",
                "primaryDocument",
            ]
        ]

    def download_primary_document(
        self,
        cik: str,
        accession_number: str,
        primary_document: str,
        destination: str | Path,
    ) -> Path:
        cik_number = str(int(cik))
        accession_path = accession_number.replace("-", "")
        url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik_number}/"
            f"{accession_path}/{primary_document}"
        )
        output = Path(destination)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(self._get(url))
        return output
