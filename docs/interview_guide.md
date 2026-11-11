# Interview guide

## Two-minute explanation

I built a point-in-time NLP pipeline for SEC filings. The research question is whether
filing language helps rank short-horizon abnormal returns or flag event risk. I start
from EDGAR acceptance timestamps, normalize and vectorize text, then fit a regularized
linear model in expanding historical windows. Every fold refits its vocabulary and
scaler, and an embargo separates training labels from the test period. I evaluate error,
rank IC, directional accuracy, coefficient stability, feature drift and a cost-adjusted
event spread. The demo uses synthetic returns so the repository is reproducible; the
data interface is designed for survivorship-free institutional prices and historical
security mappings.

## Design decisions worth defending

**Why not begin with a transformer?** The main research risks are timing, labels and
evaluation. TF–IDF with ridge is fast, interpretable and difficult to beat unless a more
complex model adds genuine out-of-sample information. It is the correct benchmark before
spending model and infrastructure complexity.

**Why use acceptance time?** Report period and filing date do not tell us when the text
became usable. Acceptance time is closer to the information event. I still begin returns
on the following business day because public availability and executable prices may lag.

**Why an embargo?** Adjacent event labels overlap when the forecast horizon spans several
days. A gap reduces leakage from outcomes touching both sides of a fold boundary.

**Why ridge?** Sparse n-grams are numerous and correlated. L2 shrinkage reduces variance,
retains groups of related terms and produces coefficients that can be audited.

**Why synthetic data?** It gives deterministic tests and proves the software path without
redistributing licensed data. It cannot establish alpha. I would use SEC text plus a
survivorship-free vendor security master, total returns, delistings and liquidity data for
the empirical study.

## Questions to expect

- How would you prevent company identity from becoming a shortcut feature?
- How would you distinguish language information from earnings surprise?
- What happens when vocabulary changes across regimes?
- How would you evaluate a nonlinear model without reusing the test set?
- How would you handle amended filings and late acceptance times?
- How do overlapping event portfolios change inference and capacity?
- Which artifacts would you persist to reproduce a model trained six months ago?
- How would you parallelize parsing while preserving deterministic model training?

Strong answers should identify a measurable risk, a specific control and the limitation
that remains after the control.

