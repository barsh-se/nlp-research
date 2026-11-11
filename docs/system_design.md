# System design

The package is organized around replaceable boundaries. `ResearchDataset` is the
contract between data acquisition and modeling. Any provider can supply the same three
objects: a document table, an asset-return matrix and a benchmark-return series. Model
code does not need to know whether those came from synthetic fixtures, flat files or a
licensed research platform.

Raw acquisition is intentionally separate from experiments. The EDGAR client identifies
the caller, throttles requests and caches documents on disk. A production downloader
would add retry policies, response hashes, resumable manifests, metrics, structured
logs, idempotent object storage and a scheduler.

The research runner is a batch job. Configuration controls data size, horizon, embargo,
vocabulary, regularization and portfolio assumptions. Outputs are plain tables so they
can be reviewed, compared in CI or loaded into a notebook without rerunning the model.

For larger scale, document parsing can be partitioned by accession number because it is
embarrassingly parallel. Vocabulary fitting and model training require coordinated
state, so their artifacts should be versioned by training cutoff, configuration hash and
source-manifest hash. A feature store is useful only after point-in-time semantics and
lineage are explicit.

Operational checks should cover missing filings, duplicate accession numbers, malformed
HTML, timestamp zones, identifier changes, late amendments, unexpected vocabulary drift,
prediction distribution shifts and stale model cutoffs. The current tests encode the
highest-risk local invariants: unique documents, valid times, post-event labels and
chronological embargoes.

