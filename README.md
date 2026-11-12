# SEC Filing NLP Research

I started this project to learn how unstructured financial text can be handled with the
same care as market data. The question is deliberately narrow: **does a change in the
language of a corporate filing contain information about short-horizon event risk?**
The repository follows that question from raw SEC documents to out-of-sample
predictions, diagnostics and a simple cost-adjusted event portfolio.

There is no attempt to turn a filing into a magic sentiment score. Financial disclosures
are long, repetitive and shaped by regulation. The interesting part is building a
process that respects document timestamps, extracts consistent sections, learns only
from past language and makes weak or unstable results visible.

## What the project covers

| Area | Evidence in the repository |
|---|---|
| Natural language processing | section extraction, normalization, n-grams, TF–IDF, lexical tone and coefficient audits |
| Machine learning | regularized regression, historical refitting, baseline comparison and clustered bootstrap intervals |
| Quantitative research | abnormal-return labels, rank information coefficient, event portfolios and cost sensitivity |
| Bias control | acceptance-time alignment, post-event labels, expanding windows, purge/embargo and fold-local vocabularies |
| Platform design | canonical data contract, provider interface, configuration, CLI, raw-data cache and reproducible outputs |
| Software engineering | typed modules, unit tests, linting, pre-commit checks and two-version CI |

## Research sequence

```text
SEC or provider documents
        |
        v
timestamp validation -> text parsing -> fold-local feature fitting
        |                                      |
        v                                      v
post-filing abnormal-return labels       regularized model
        |                                      |
        +------------> OOS predictions <-------+
                              |
                              v
           rank IC, errors, drift, cost-adjusted spread,
           coefficient audit and parameter sensitivity
```

The sequence matters. A sophisticated model cannot rescue a label that was available
before the filing could have been traded, or a vocabulary fitted on future documents.
The project therefore treats data timing and evaluation design as part of the model.

## Quick start

On macOS, open the folder in Cursor, then run:

```bash
cd /path/to/nlp-research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
ruff check .
python -m research.run_research --config configs/demo.yml --output results
```

The final command creates:

- `results/summary.csv` — aggregate out-of-sample metrics;
- `results/oos_predictions.csv` — one row per genuinely held-out filing;
- `results/walk_forward_metrics.csv` — stability by historical fold;
- `results/coefficient_audit.csv` — the largest model coefficients in each fold;
- `results/feature_drift.csv` — train/test feature-distribution diagnostics;
- `results/sensitivity_grid.csv` — regularization and vocabulary-size checks;
- `results/research_caveats.csv` — implemented controls and remaining data gaps.

## Package map

- `marketnlp/data.py` defines the canonical document and return tables, validates
  timestamps and supplies deterministic synthetic fixtures.
- `marketnlp/sec.py` accesses official EDGAR submission metadata and filing documents
  using an identified, throttled client.
- `marketnlp/text.py` normalizes text, extracts filing items and creates transparent
  tone and composition features.
- `marketnlp/features.py` fits TF–IDF and numeric scaling inside each training fold.
- `marketnlp/labels.py` creates cumulative abnormal returns strictly after acceptance.
- `marketnlp/split.py` creates purged, embargoed expanding-window folds.
- `marketnlp/model.py` wraps an interpretable ridge model.
- `marketnlp/evaluation.py` measures forecast error, ranking, direction, uncertainty and
  an implementation-cost-adjusted event spread.
- `marketnlp/pipeline.py` composes the point-in-time walk-forward experiment.
- `marketnlp/research.py` creates robustness tables and persists the research pack.

## Data policy

The default demo is synthetic. It exists so tests and CI are deterministic and so the
entire pipeline can be reviewed without a data licence. Synthetic results validate
software behavior; they are not evidence of an investable signal.

The repository supports two real-data boundaries:

1. Public filing text and submission metadata from the SEC EDGAR APIs. These endpoints
   require no API key, but automated requests must identify the caller and follow SEC
   fair-access guidance.
2. A canonical CSV/provider boundary for point-in-time security returns, historical
   identifiers, delistings and benchmark returns. A licensed source is the appropriate
   extension for a serious empirical study.

To download a small official filing sample:

```bash
python scripts/fetch_sec_filings.py \
  --cik 0000320193 \
  --form 10-K \
  --limit 3 \
  --user-agent "Filing research your-email@example.com"
```

Raw downloads are ignored by Git because filing archives can be large and are
replaceable. Keep a manifest and checksums when building a durable dataset.

## Research caveats

A production study still needs historical security-master mappings, amendments,
delistings, corporate actions, trading calendars, bid/ask data, borrow constraints and
a decision about when a filing was actually observable. EDGAR acceptance time is a
better starting point than report period or filing date, but the SEC notes that web
availability can lag acceptance. The code starts labels on the next business day to
avoid claiming same-instant execution.

The sensitivity grid is diagnostic. Selecting the best row and reporting its Sharpe or
rank IC as though it were a single pre-specified test would understate multiple-testing
risk. The clustered bootstrap resamples issuers because repeat filings from one company
are not independent observations.

See `docs/research_design.md`, `docs/model_math.md`, `docs/system_design.md`,
`docs/results_interpretation.md` and `docs/project_notes.md` for the full rationale and
the choices made along the way.

## References

- [SEC EDGAR application programming interfaces](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
- [SEC guidance on accessing EDGAR data](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)
- [SEC explanation of EDGAR timestamps](https://www.sec.gov/about/webmaster-frequently-asked-questions)

