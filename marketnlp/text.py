from __future__ import annotations

import re

import pandas as pd

UNCERTAINTY_WORDS = frozenset(
    {"adverse", "challenging", "pressure", "uncertain", "volatile", "weakness"}
)
POSITIVE_WORDS = frozenset(
    {"disciplined", "durable", "efficient", "expanding", "improved", "resilient"}
)


def normalize_text(text: str) -> str:
    """Normalize filing text without using information from future documents."""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"\b\d+(?:\.\d+)?\b", " <num> ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def extract_item(text: str, item: str = "7") -> str:
    """Extract a coarse SEC item section, falling back to the complete document."""
    clean = re.sub(r"<[^>]+>", " ", str(text).lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    pattern = rf"item\s+{re.escape(item)}\.?\s+(.*?)(?=item\s+\d+[a-z]?\.?\s+|$)"
    match = re.search(pattern, clean, flags=re.IGNORECASE | re.DOTALL)
    return normalize_text(match.group(1).strip() if match else clean)


def lexical_features(documents: pd.DataFrame) -> pd.DataFrame:
    """Build interpretable, document-level language features."""
    records = []
    for text in documents["text"].map(normalize_text):
        tokens = re.findall(r"[a-z<>]+", text)
        n = max(len(tokens), 1)
        uncertainty = sum(token in UNCERTAINTY_WORDS for token in tokens)
        positive = sum(token in POSITIVE_WORDS for token in tokens)
        records.append(
            {
                "log_word_count": float(__import__("math").log1p(n)),
                "uncertainty_share": uncertainty / n,
                "positive_share": positive / n,
                "net_tone": (positive - uncertainty) / n,
                "numeric_share": sum(token == "<num>" for token in tokens) / n,
            }
        )
    return pd.DataFrame(records, index=documents.index)
