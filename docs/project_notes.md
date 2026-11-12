# Project notes

## What I wanted to learn

I built this project to understand the full path from financial text to a research
result. The starting question was whether filing language can help rank short-horizon
abnormal returns or flag events that deserve closer attention. The harder and more
useful questions turned out to be about timing: when was the document actually known,
which observations were available during training, and how should a result be tested
without allowing future language into the model?

The pipeline starts from EDGAR acceptance timestamps, normalizes and vectorizes the
text, then fits a regularized linear model in expanding historical windows. Every fold
refits its vocabulary and scaler. An embargo separates training labels from the next
test period. Evaluation includes forecast error, rank IC, directional accuracy,
coefficient stability, feature drift and a cost-adjusted event spread.

The included returns are synthetic. That keeps tests deterministic and makes the entire
workflow reproducible without redistributing licensed data. It also places a firm limit
on what can be concluded: the results validate the software and research process, not an
investment strategy. The data interface is designed so a future study can use
survivorship-free prices and historical security mappings without rewriting the model.

## Why I made these choices

**Why start with TF–IDF rather than a larger language model?** The main risks in this
study are timestamp errors, weak labels and misleading evaluation. TF–IDF with ridge
regression is quick to refit, easy to inspect and strong enough to establish a serious
baseline. A more complex model should earn its extra complexity by improving locked,
out-of-sample results.

**Why use EDGAR acceptance time?** The reporting period describes the accounts, not when
the filing became available. Acceptance time is closer to the information event. The
return window still begins on the following business day because public availability
and executable prices may lag the recorded acceptance time.

**Why include an embargo?** A multi-day return label can overlap the boundary between
training and testing. Leaving a gap reduces the chance that adjacent outcome windows
share information across that boundary.

**Why ridge regression?** Filing n-grams are sparse, numerous and correlated. L2
regularization reduces unstable coefficients while retaining related phrases, and the
resulting weights can be audited directly.

**Why keep synthetic data?** It provides a small, deterministic fixture for tests and
continuous integration. It cannot establish real-world predictive power. A serious
empirical extension needs SEC text together with a point-in-time security master, total
returns, delistings, liquidity and corporate-action data.

## Questions I use when reviewing the project

- Could issuer identity become an accidental shortcut feature?
- Does language add information beyond earnings or accounting surprises?
- Are vocabulary and coefficient changes stable across market regimes?
- Is the final test set genuinely untouched by model and parameter selection?
- How should amendments and filings accepted outside market hours be handled?
- How do overlapping events affect inference, capital use and capacity?
- Which data and model artifacts are needed to reproduce an older result exactly?
- Which parsing tasks can run in parallel without changing deterministic model fitting?

These questions are not presented as solved problems. They are a checklist for deciding
which conclusions are supported by the current implementation and what should be built
next.
