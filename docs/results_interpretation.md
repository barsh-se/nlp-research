# Interpreting the demo results

The demo produced 468 out-of-sample event predictions across four expanding-window
folds. Its aggregate rank IC is about 0.086, while directional accuracy is about 51.9%.
The issuer-cluster bootstrap interval for rank IC spans roughly -0.02 to 0.18. The honest
interpretation is that the software recovers a deliberately weak synthetic relationship,
but the sample does not establish a statistically reliable signal.

Fold-level rank IC varies from approximately 0.005 to 0.146. This variation is useful:
it prevents a single aggregate statistic from disguising instability. Model RMSE beats
the constant training-mean baseline in three of four folds, although the improvements
are small. The third fold underperforms its baseline, which is a natural prompt to inspect
language drift, changed label variance and coefficient stability.

The equal-count long/short event diagnostic reports an average gross spread of roughly
1.18% per fold and 0.88% after the configured 30 basis points covering both sides. All
four synthetic folds are positive net of this simple cost. This is not a portfolio
return series: events overlap, capital is not allocated through time, and the calculation
does not model bid/ask spreads, market impact, borrow, sector neutrality or beta. Its role
is to test whether ranking quality could have economic relevance before building a fuller
backtest.

The coefficient audit should be read as a debugging tool, not a causal explanation.
Positive and negative phrases appear among large coefficients, but correlated n-grams can
share or reverse weight. A stable economic story would require grouping related terms,
tracking coefficient signs through time, controlling for issuer and sector, and comparing
against earnings and accounting surprises.

The sensitivity grid varies L2 regularization and vocabulary size. A credible conclusion
should not depend on one isolated cell. Because the synthetic language is intentionally
small, the lower vocabulary settings are more informative here than the production-sized
limit in the main configuration. On real filings, the grid should be selected using an
inner validation period, then evaluated once on a locked final test period.

The correct interview conclusion is therefore restrained: the repository demonstrates a
point-in-time NLP research process, leakage controls, model diagnostics and production
boundaries. The generated numbers demonstrate expected program behavior. They are not
evidence that SEC filing language earns investment returns in real markets.

