# Robust allocation

**Do smarter portfolio rules beat simply splitting your money equally?** Tested on seven asset classes over 35 years, after costs: not reliably.

A portfolio optimiser needs expected returns and risks, and nobody knows them: they are estimated from the past, with errors. This project measures how much those errors cost and whether three well-known corrections help. It is also a small Python library to run the same test on your own assets and estimators.

![Growth of $10,000 and drawdowns](results/long_history/growth.png)

## Results

Out of sample from January 1992 to November 2026, rebalanced every three months, 10 basis points of costs on every trade.

| | Annual return | Volatility | Sharpe | Largest loss | Turnover per year | p-value vs 1/N |
|:--|--:|--:|--:|--:|--:|--:|
| **1/N** (equal weights) | 7.4% | 8.3% | 0.60 | −32% | 0.14 | |
| **Markowitz** (sample estimates) | 6.9% | 9.2% | 0.50 | −32% | 1.38 | 0.35 |
| **Bayes-Stein** + Ledoit-Wolf | 7.1% | 8.3% | 0.56 | −29% | 1.26 | 0.69 |
| **Black-Litterman** + Ledoit-Wolf | 7.8% | 8.9% | 0.61 | −33% | 1.03 | 0.89 |

1. **No optimised portfolio beats 1/N.** Black-Litterman ends with more money, but it also took more risk: the Sharpe ratios are the same. None of the differences is statistically significant.
2. **Corrections do help the optimiser.** Black-Litterman beats plain Markowitz in all 16 variants tested, and Bayes-Stein does too.
3. **Expected returns are the weak point.** In simulations where the truth is known, using estimated means alone costs 1.2–1.3% of utility a year; estimated covariances alone cost 0.0–0.7%, depending on how returns are simulated. Black-Litterman recovers about half of the total loss.
4. **A good recent decade is not proof.** Since May 2012 Black-Litterman has a higher Sharpe ratio than 1/N (0.56 against 0.49). In the 20 years before it does not (0.65 against 0.69).
5. **Lower risk, not higher return, did best on risk-adjusted terms.** Minimum variance, shown only for context, has a Sharpe ratio of 0.66 with a largest loss of 18%. It was not one of the planned tests. It also held mostly bonds during a long fall in interest rates, with 40% in high-yield bonds, whose risk daily prices understate.

![Utility lost to estimation error](results/long_history/attribution.png)

Every table is in [results/long_history](results/long_history/README.md).

<details>
<summary><b>How much do the results depend on the choices?</b></summary>

One change at a time from the base case. Black-Litterman is above 1/N in 10 of 16 variants, always by a small margin; plain Markowitz never is.

![Net Sharpe ratio in every variant](results/long_history/sensitivity.png)

</details>

## Why trust the numbers

- **Rules fixed first.** The [protocol](docs/protocol.md) was written before the long price history was downloaded, and lists every later deviation.
- **No look-ahead.** A test changes all future prices and checks that past weights stay the same.
- **Independent checks.** The backtest is compared with a day-by-day simulation, Ledoit-Wolf with scikit-learn, Black-Litterman with its general matrix formula, the optimiser with its optimality conditions.
- **Honest statistics.** Sharpe ratios are compared with the Ledoit-Wolf (2008) test, robust to autocorrelation, with Holm's correction for multiple comparisons.
- **Data problems shown, not hidden.** Four wrong fund returns in the source are corrected in the open, in the configuration file.

## Quick start

```bash
git clone https://github.com/niccololorenzoni/robust-allocation
cd robust-allocation
pip install -e ".[yahoo]"

robustalloc download configs/long_history.toml   # prices, saved in data/
robustalloc check configs/long_history.toml      # data quality
robustalloc run configs/long_history.toml        # tables and figures, about 15 seconds
```

Prices are not included, because they belong to their providers. Yahoo sometimes revises its history, so small differences are possible.

## Use it for your own study

**Other assets.** Copy `configs/long_history.toml`, change the tickers and the rules, run the same three commands. For your own data, pass a CSV with dates in the first column and one price column per asset: `robustalloc run my_study.toml --prices my_prices.csv`.

**Another estimator.** Write one function and register it:

```python
from robustalloc import register_mean


def half_shrinkage(history, cov, gamma):
    mean = 252 * history.mean(axis=0)
    return 0.5 * mean + 0.5 * mean.mean()


register_mean("half_shrinkage", half_shrinkage)
```

[examples/custom_estimator.py](examples/custom_estimator.py) is a complete version that runs without downloading anything.

| Module | What it does |
|:--|:--|
| `data` | Download, cleaning, quality checks |
| `estimators` | Sample, Bayes-Stein, Black-Litterman means; sample, Ledoit-Wolf, EWMA covariances |
| `optimizers` | Mean-variance, minimum variance, inverse volatility, 1/N |
| `backtest` | Walk-forward engine with drifting weights and costs |
| `statistics` | Sharpe ratio tests, Holm correction, deflated Sharpe ratio, drawdowns |
| `attribution` | Simulations that split the loss between means and covariances |

## Limits

- Seven US-listed funds that survived until today: funds that closed are not in the sample.
- Taxes and the trading limits of mutual funds are ignored. Rebalancing them every three months at 10 basis points is a simplification.
- High-yield bond prices adjust slowly, so daily data understate their risk. A check with 5-day returns gives the same conclusions.
- The rules come from earlier work on 12 ETFs since 2012, so results after May 2012 are not new evidence.
- The deflated Sharpe ratio in the full tables asks whether a Sharpe ratio is better than luck, not whether it is better than 1/N.

This is research, not investment advice.

## References

- Bailey, D. and López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management*.
- Black, F. and Litterman, R. (1992). Global portfolio optimization. *Financial Analysts Journal*.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy? *Review of Financial Studies*.
- Jorion, P. (1986). Bayes-Stein estimation for portfolio analysis. *Journal of Financial and Quantitative Analysis*.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*.
- Ledoit, O. and Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*.

## License

[MIT](LICENSE)
