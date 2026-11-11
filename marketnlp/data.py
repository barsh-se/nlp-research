from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

REQUIRED_DOCUMENT_COLUMNS = {
    "document_id",
    "cik",
    "ticker",
    "form_type",
    "period_end",
    "accepted_at",
    "text",
}


@dataclass(frozen=True)
class ResearchDataset:
    """Canonical boundary between document, market-data and research code."""

    documents: pd.DataFrame
    returns: pd.DataFrame
    market_returns: pd.Series


class ResearchDataProvider(Protocol):
    """Interface implemented by synthetic, CSV and institutional data providers."""

    def load(self) -> ResearchDataset: ...


def validate_documents(documents: pd.DataFrame) -> pd.DataFrame:
    """Validate and sort the point-in-time document table."""
    missing = REQUIRED_DOCUMENT_COLUMNS - set(documents.columns)
    if missing:
        raise ValueError(f"Missing document columns: {sorted(missing)}")
    out = documents.copy()
    out["accepted_at"] = pd.to_datetime(out["accepted_at"], utc=True)
    out["period_end"] = pd.to_datetime(out["period_end"])
    if out["document_id"].duplicated().any():
        raise ValueError("document_id must be unique")
    if (out["accepted_at"].dt.tz_convert(None) < out["period_end"]).any():
        raise ValueError("accepted_at cannot precede period_end")
    return out.sort_values(["accepted_at", "document_id"]).reset_index(drop=True)


def synthetic_dataset(
    n_issuers: int = 36,
    n_periods: int = 18,
    seed: int = 17,
) -> ResearchDataset:
    """Create deterministic filings and returns for software validation.

    The generated language contains a noisy latent risk signal. It is intentionally
    imperfect: the model should beat a constant baseline without producing a
    suspiciously perfect research result.
    """
    rng = np.random.default_rng(seed)
    tickers = [f"C{i:03d}" for i in range(n_issuers)]
    ciks = [f"{1000000 + i:010d}" for i in range(n_issuers)]
    event_dates = pd.bdate_range("2013-02-15", periods=n_periods, freq="65B")
    calendar = pd.bdate_range(
        event_dates.min() - pd.Timedelta(days=20),
        event_dates.max() + pd.Timedelta(days=30),
    )
    market = pd.Series(rng.normal(0.0002, 0.009, len(calendar)), index=calendar, name="market")
    asset_returns = pd.DataFrame(index=calendar, columns=tickers, dtype=float)
    for ticker in tickers:
        beta = rng.uniform(0.7, 1.3)
        asset_returns[ticker] = beta * market + rng.normal(0.0001, 0.014, len(calendar))

    positive = ["resilient", "expanding", "disciplined", "improved", "durable", "efficient"]
    negative = ["uncertain", "pressure", "adverse", "weakness", "volatile", "challenging"]
    neutral = ["operations", "customers", "capital", "markets", "strategy", "supply", "demand"]
    rows: list[dict[str, object]] = []
    issuer_state = rng.normal(0, 0.5, n_issuers)
    for event_date in event_dates:
        macro_state = rng.normal(0, 0.5)
        for i, (ticker, cik) in enumerate(zip(tickers, ciks, strict=True)):
            innovation = rng.normal(0, 0.8)
            latent = 0.45 * issuer_state[i] + 0.35 * macro_state + innovation
            issuer_state[i] = 0.55 * issuer_state[i] + 0.45 * innovation
            pos_count = int(np.clip(9 + 3 * latent + rng.normal(0, 2), 2, 20))
            neg_count = int(np.clip(9 - 3 * latent + rng.normal(0, 2), 2, 20))
            words = (
                list(rng.choice(positive, pos_count))
                + list(rng.choice(negative, neg_count))
                + list(rng.choice(neutral, 32))
            )
            rng.shuffle(words)
            text = (
                "Item 1. Business. Management reviews the company and its operating environment. "
                + " ".join(words)
                + " Item 7. Management Discussion and Analysis. Results reflect current conditions "
                + "and estimates available as of the filing date."
            )
            accepted = pd.Timestamp(event_date).tz_localize("UTC") + pd.Timedelta(hours=21)
            rows.append(
                {
                    "document_id": f"{cik}-{event_date:%Y%m%d}",
                    "cik": cik,
                    "ticker": ticker,
                    "form_type": "10-K",
                    "period_end": event_date - pd.Timedelta(days=45),
                    "accepted_at": accepted,
                    "text": text,
                    "source_url": "synthetic://software-validation",
                }
            )
            future_days = calendar[(calendar > event_date)][:5]
            shock = 0.0018 * latent + rng.normal(0, 0.003)
            asset_returns.loc[future_days, ticker] += shock / len(future_days)
    return ResearchDataset(validate_documents(pd.DataFrame(rows)), asset_returns, market)


class CsvResearchDataProvider:
    """Load canonical tables exported by a licensed or internal data platform."""

    def __init__(self, documents_path: str, returns_path: str, market_column: str = "MARKET"):
        self.documents_path = documents_path
        self.returns_path = returns_path
        self.market_column = market_column

    def load(self) -> ResearchDataset:
        documents = validate_documents(pd.read_csv(self.documents_path))
        returns = pd.read_csv(self.returns_path, index_col=0, parse_dates=True)
        if self.market_column not in returns:
            raise ValueError(f"Missing market column {self.market_column!r}")
        market = returns.pop(self.market_column)
        return ResearchDataset(documents, returns, market)
