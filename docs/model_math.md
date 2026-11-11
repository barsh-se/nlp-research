# Model mathematics and intuition

## TF–IDF representation

For term or phrase `t` in document `d`, the feature is

```text
tfidf(t, d) = tf(t, d) * log((1 + N) / (1 + df(t)))
```

where `N` is the number of training documents and `df(t)` counts training documents
containing the term. Frequent terms within a filing receive weight, while phrases that
appear in nearly every filing are discounted. The vocabulary and document frequencies
must be fitted on the training sample; otherwise future language influences past
features.

The implementation also uses sublinear term frequency, `1 + log(count)`, so repeating a
word ten times is not treated as ten times as informative as using it once.

## Interpretable lexical features

For `N_d` tokens in a document,

```text
uncertainty_share = uncertainty_tokens / N_d
positive_share    = positive_tokens / N_d
net_tone          = (positive_tokens - uncertainty_tokens) / N_d
```

These features provide an intuitive benchmark alongside thousands of sparse phrases.
They are not assumed to be universally valid sentiment dictionaries; their value is
tested out of sample.

## Abnormal-return label

For asset `i`, filing event `e` and horizon `H`, the label is

```text
y(i,e,H) = product[1 + r(i,t)] - product[1 + r(market,t)]
```

over the first `H` business days strictly after acceptance. This compounds both legs
rather than subtracting daily arithmetic sums. A fuller model could estimate historical
factor betas and subtract a multi-factor expected return.

## Ridge regression

The model estimates coefficients `beta` by minimizing

```text
sum_i (y_i - beta_0 - x_i' beta)^2 + alpha * ||beta||_2^2
```

The penalty stabilizes estimates when correlated words and phrases outnumber events.
Larger `alpha` shrinks coefficients more strongly, trading lower variance for greater
bias. The sensitivity grid checks whether conclusions depend on one convenient value.

## Rank information coefficient

Rank IC is Spearman correlation between predicted and realized abnormal returns:

```text
IC = corr(rank(prediction), rank(realized return))
```

It asks whether higher scores correspond to better outcomes without requiring precise
return magnitudes. Serial correlation and repeated issuers mean a naive standard error
is inappropriate, so the project reports an issuer-cluster bootstrap interval.

## Event portfolio

Within each out-of-sample fold, the top score quantile is long and the bottom quantile
is short. The gross spread is

```text
mean(return_top) - mean(return_bottom)
```

and the reported net spread subtracts a stated round-trip cost for both sides. This is a
diagnostic bridge from predictions to economic relevance, not a deployable backtest:
overlapping events, capital allocation, borrow, liquidity and daily mark-to-market still
need to be modeled.

