# Results: long_history

Out of sample from 02 January 1992 to 30 November 2026. Benchmark: 1/N. Trials counted in the deflated Sharpe ratio: 50.

## Performance after costs

|  | annual return | volatility | sharpe | max drawdown | final value of 1 | gross sharpe | turnover | average largest weight |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 1/N | 7.4% | 8.3% | 0.60 | -32.1% | 12.20 | 0.61 | 0.14 | 14.3% |
| Inverse volatility | 6.4% | 6.3% | 0.61 | -20.9% | 8.58 | 0.61 | 0.23 | 30.0% |
| Minimum variance | 6.0% | 5.2% | 0.66 | -18.0% | 7.62 | 0.66 | 0.34 | 40.0% |
| Markowitz | 6.9% | 9.2% | 0.50 | -32.2% | 10.42 | 0.52 | 1.38 | 40.0% |
| Bayes-Stein | 7.1% | 8.3% | 0.56 | -29.3% | 10.83 | 0.58 | 1.26 | 39.5% |
| Black-Litterman | 7.8% | 8.9% | 0.61 | -32.7% | 13.86 | 0.62 | 1.03 | 36.3% |

## Tests against the benchmark

|  | difference | std error | p value | p holm | deflated sharpe |
|:--|--:|--:|--:|--:|--:|
| Markowitz | -0.10 | 0.11 | 0.35 | 1.00 | 0.98 |
| Bayes-Stein | -0.04 | 0.10 | 0.69 | 1.00 | 0.99 |
| Black-Litterman | 0.01 | 0.06 | 0.89 | 1.00 | 1.00 |

## Sub-periods

| period | strategy | annual return | volatility | sharpe | max drawdown | final value of 1 | difference | std error | p value |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Before May 2012 | 1/N | 8.6% | 8.0% | 0.69 | -32.1% | 5.38 |  |  |  |
| Before May 2012 | Markowitz | 7.5% | 8.8% | 0.52 | -32.2% | 4.36 | -0.18 | 0.17 | 0.29 |
| Before May 2012 | Bayes-Stein | 7.9% | 8.1% | 0.61 | -29.3% | 4.72 | -0.09 | 0.16 | 0.59 |
| Before May 2012 | Black-Litterman | 8.7% | 8.7% | 0.65 | -32.7% | 5.42 | -0.04 | 0.09 | 0.61 |
| Since May 2012 | 1/N | 5.8% | 8.8% | 0.49 | -24.5% | 2.27 |  |  |  |
| Since May 2012 | Markowitz | 6.2% | 9.7% | 0.49 | -25.8% | 2.39 | 0.00 | 0.12 | 1.00 |
| Since May 2012 | Bayes-Stein | 5.9% | 8.6% | 0.51 | -22.6% | 2.30 | 0.02 | 0.11 | 0.88 |
| Since May 2012 | Black-Litterman | 6.7% | 9.2% | 0.56 | -24.8% | 2.56 | 0.07 | 0.07 | 0.33 |
| Dot-com crash | 1/N | 2.3% | 6.0% | -0.20 | -8.5% | 1.06 |  |  |  |
| Dot-com crash | Markowitz | 0.8% | 6.5% | -0.41 | -12.2% | 1.02 | -0.21 | 0.49 | 0.66 |
| Dot-com crash | Bayes-Stein | 2.7% | 5.6% | -0.14 | -8.3% | 1.07 | 0.06 | 0.58 | 0.92 |
| Dot-com crash | Black-Litterman | 1.9% | 5.2% | -0.30 | -7.8% | 1.05 | -0.10 | 0.28 | 0.71 |
| Financial crisis | 1/N | -23.2% | 16.8% | -1.54 | -30.1% | 0.71 |  |  |  |
| Financial crisis | Markowitz | -20.6% | 14.9% | -1.54 | -30.8% | 0.74 | 0.00 | 0.48 | 0.99 |
| Financial crisis | Bayes-Stein | -18.3% | 13.9% | -1.46 | -27.7% | 0.77 | 0.09 | 0.49 | 0.86 |
| Financial crisis | Black-Litterman | -23.3% | 17.0% | -1.53 | -30.3% | 0.70 | 0.02 | 0.17 | 0.92 |
| 2022 bond losses | 1/N | -19.0% | 15.3% | -1.42 | -24.5% | 0.81 |  |  |  |
| 2022 bond losses | Markowitz | -19.5% | 16.8% | -1.31 | -23.6% | 0.81 | 0.12 | 0.26 | 0.64 |
| 2022 bond losses | Bayes-Stein | -18.3% | 13.9% | -1.51 | -21.9% | 0.82 | -0.09 | 0.21 | 0.68 |
| 2022 bond losses | Black-Litterman | -20.8% | 15.8% | -1.51 | -24.7% | 0.79 | -0.10 | 0.19 | 0.62 |

## Net Sharpe ratio, one change at a time

|  | 1/N | Markowitz | Bayes-Stein | Black-Litterman |
|:--|--:|--:|--:|--:|
| base case | 0.60 | 0.50 | 0.56 | 0.61 |
| start 1 month later | 0.59 | 0.57 | 0.61 | 0.62 |
| start 2 months later | 0.59 | 0.56 | 0.59 | 0.63 |
| rebalance every month | 0.59 | 0.54 | 0.58 | 0.60 |
| rebalance every 6 months | 0.60 | 0.51 | 0.55 | 0.59 |
| rebalance every 12 months | 0.61 | 0.43 | 0.48 | 0.54 |
| costs 0 bps | 0.61 | 0.52 | 0.58 | 0.62 |
| costs 25 bps | 0.60 | 0.48 | 0.54 | 0.59 |
| costs 50 bps | 0.59 | 0.44 | 0.50 | 0.56 |
| risk aversion 3 | 0.60 | 0.48 | 0.50 | 0.59 |
| risk aversion 10 | 0.60 | 0.55 | 0.59 | 0.62 |
| maximum weight 30% | 0.60 | 0.52 | 0.55 | 0.62 |
| no maximum weight | 0.60 | 0.49 | 0.54 | 0.60 |
| mean window 3 years | 0.60 | 0.52 | 0.58 | 0.64 |
| covariance window 2 years | 0.60 | 0.52 | 0.58 | 0.62 |
| covariance from 5-day returns | 0.60 | 0.50 | 0.52 | 0.60 |

## Utility lost to estimation error, % per year

| world | portfolio | loss | std error |
|:--|--:|--:|--:|
| normal returns | both estimated | 1.31 | 0.04 |
| normal returns | only mean estimated | 1.30 | 0.04 |
| normal returns | only covariance estimated | 0.02 | 0.00 |
| normal returns | Ledoit-Wolf covariance | 1.32 | 0.04 |
| normal returns | Bayes-Stein + Ledoit-Wolf | 1.05 | 0.03 |
| normal returns | Black-Litterman + Ledoit-Wolf | 0.63 | 0.02 |
| normal returns | equal weights | 0.65 | 0.00 |
| resampled history | both estimated | 1.48 | 0.04 |
| resampled history | only mean estimated | 1.23 | 0.03 |
| resampled history | only covariance estimated | 0.71 | 0.03 |
| resampled history | Ledoit-Wolf covariance | 1.51 | 0.04 |
| resampled history | Bayes-Stein + Ledoit-Wolf | 1.20 | 0.03 |
| resampled history | Black-Litterman + Ledoit-Wolf | 0.77 | 0.02 |
| resampled history | equal weights | 0.65 | 0.00 |
