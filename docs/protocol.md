# Research protocol

Written and committed **before** the long-history prices were downloaded. The commit history shows the order.

## Question

A portfolio optimiser needs expected returns and covariances, and both must be estimated. Do rules that correct the estimates beat an equally weighted portfolio out of sample, after costs?

## What was already known

The rules come from earlier work on 12 ETFs, tested from May 2012 to November 2026. There, Black-Litterman had the highest Sharpe ratio, and much of its advantage came from US equity. So:

- results **since May 2012** are not new evidence: the period has been seen;
- results **before May 2012** are the real test: these rules had not been run on these funds. The general history of markets is of course known to everyone.

An exploratory run on index proxies since 1991 had also been seen (Black-Litterman above 1/N, not significant). This weakens the claim of a fully untouched sample.

## Fixed choices

| Choice | Value |
|:--|:--|
| Assets | The seven funds in `configs/long_history.toml` |
| Rebalancing | Every 3 months, at the close of the last trading day of the month |
| Expected returns | Last 1,260 trading days (about 5 years) |
| Covariances | Last 252 trading days |
| Risk aversion | 5 |
| Constraints | Long only, fully invested, at most 40% per asset |
| Costs | 10 basis points on every unit bought or sold |
| Black-Litterman | Prior from equal weights, `tau` = 0.05 |

## Hypotheses and tests

1. **Main:** each of Markowitz, Bayes-Stein and Black-Litterman has a net Sharpe ratio different from 1/N. Test of Ledoit and Wolf (2008) with autocorrelation-robust errors, 5% level, Holm correction for three comparisons.
2. Errors in expected returns cost more than errors in covariances (simulations with known parameters).
3. Correcting expected returns recovers part of that loss.

Inverse volatility and minimum variance are shown for context and are not tested.

## Reporting rules

- Every result is published, including unfavourable ones.
- Parameters are not changed after seeing the results. Alternatives appear only in the sensitivity table, and each counts as a trial in the deflated Sharpe ratio.
- If the data turn out to have errors, the correction is described below, with its effect.

## Deviations

Both were decided after checking the data and **before** running any backtest on them.

1. **Four daily returns corrected.** Yahoo's adjusted prices miss two year-end distributions of VTRIX (29 December 1987: −39.7%; 29 December 1988: −12.6%), while no other fund moved that day by a comparable amount. The true distributions are not in the source, so both returns are set to zero; the error left is about one ordinary day's move. For VUSTX a distribution of $0.632 is dated 31 December 1992, but the price fell on 11 December: it is moved to that day. The corrections are listed in the configuration file.
2. **One sensitivity check added.** High-yield bond prices adjust slowly: the fund's price is unchanged on 42% of days, and its volatility is 4.7% from daily returns against 7.0% from monthly ones. Daily covariances therefore understate its risk. The base case stays as planned; a check with 5-day returns is added.
