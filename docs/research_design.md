# Research design

## Hypothesis

Corporate filings contain incremental information in wording, emphasis and changes in
risk language. If markets do not absorb every aspect immediately, a model trained only
on information available at the time may rank subsequent abnormal returns. A second,
often more defensible use is event-risk triage: language that forecasts unusually large
or adverse moves can prioritize analyst attention even when it is not directly traded.

## Why start with an interpretable model

TF–IDF plus ridge regression is a serious baseline for sparse financial text. It can
represent phrases, handles many correlated terms through regularization, trains quickly
inside every historical fold, and exposes coefficients for review. A large neural model
would add infrastructure and nonlinear capacity, but it would not fix timestamp errors,
survivorship bias or weak labels. Those controls come first.

## Point-in-time protocol

1. Use EDGAR acceptance time as the document information timestamp.
2. Start the return window strictly after the acceptance calendar date.
3. Sort events by acceptance time.
4. Fit vocabulary, inverse document frequencies, numeric scaling and regression
   coefficients on the training fold only.
5. Purge an embargo interval at the training boundary equal to the label horizon.
6. Evaluate every event once while it is out of sample.
7. Compare against a training-mean baseline and inspect stability by fold.

The embargo reduces overlap between the outcome window of late training observations
and early test observations. For real data, issuer-level overlap, concurrent filings and
cross-listed securities require additional grouping rules.

## Evaluation hierarchy

RMSE and MAE measure magnitude calibration. Rank IC measures whether the model orders
events correctly, which is often closer to portfolio use. Directional accuracy is easy
to explain but can hide poor magnitude forecasts. The event spread translates ranking
into an equal-count long/short thought experiment and subtracts an explicit cost.

No single statistic is decisive. A credible result should show a stable sign across
historical folds, improvement over baseline, a confidence interval that acknowledges
repeat issuers, sensible coefficients and tolerable feature drift.

## Real-data extension

The next experiment should use 8-K or 10-Q filings with a survivorship-free equity
universe and permanent security identifiers. Freeze the research protocol before
examining final test results. Add filing amendments, market-cap and liquidity filters,
sector-neutral portfolio construction, bid/ask costs, earnings-announcement controls
and issuer-clustered inference.

