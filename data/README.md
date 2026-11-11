# Data directory

`data/raw/` contains replaceable source snapshots and is ignored by Git. The SEC
download script writes filing documents and a manifest there. `data/processed/` is for
canonical document and return tables produced from raw snapshots.

The required document schema is:

| Column | Meaning |
|---|---|
| `document_id` | Stable unique identifier, normally derived from accession number |
| `cik` | SEC Central Index Key as a zero-padded string |
| `ticker` | Historical tradable identifier, mapped point in time |
| `form_type` | Filing form such as `10-K` or `8-K` |
| `period_end` | End of the reporting period; not the information timestamp |
| `accepted_at` | Timestamp at which EDGAR accepted the submission |
| `text` | Raw or consistently extracted filing text |
| `source_url` | Provenance for audit and re-download |

The returns table uses business dates as rows and historical tickers or permanent
security identifiers as columns. A separate `MARKET` column is used by the CSV adapter
to calculate abnormal returns.

Do not commit licensed data, credentials or personal contact details. Real research
should preserve vendor snapshot dates, mapping tables, amendments and delisted names.

