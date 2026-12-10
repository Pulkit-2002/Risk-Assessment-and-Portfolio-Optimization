# Risk Assessment & Portfolio Optimization

**Given a handful of stocks, how should I split my money, and how much risk am I really taking?**

This project answers that with two complementary methods and then checks the answer honestly:

| Step | What it does |
|---|---|
| **Monte Carlo simulation** | Samples tens of thousands of random long-only portfolios to *see* the whole risk-return landscape |
| **Markowitz optimisation** | Finds the *exact* best portfolios (max Sharpe, min volatility) and traces the efficient frontier |
| **Risk assessment** | Volatility, Value-at-Risk, Expected Shortfall (CVaR), max drawdown, Sortino/Calmar, and which asset drives the risk |
| **Walk-forward backtest** | Re-optimises every quarter on past data only, and grades each strategy on data it never saw, net of trading costs |

It is for quantitative-minded investors, people learning Python for finance, and anyone studying Monte Carlo methods and mean-variance optimisation.

<p align="center">
  <img src="docs/demo_efficient_frontier.png" width="760" alt="Efficient frontier"><br>
  <sub>Output on <b>synthetic demo data</b> (see <i>Data</i> below), not real market results.</sub>
</p>

## Quick start

```bash
git clone https://github.com/Pulkit-2002/Risk-Assessment-and-Portfolio-Optimization
cd Risk-Assessment-and-Portfolio-Optimization
pip install -r requirements.txt

python -m portfolio_opt                                   # live Yahoo Finance data, default 6 stocks
python -m portfolio_opt --tickers AAPL MSFT JNJ XOM KO --start 2015-01-01 --max-weight 0.4 --risk-free 0.04
python -m portfolio_opt --demo                            # offline, synthetic data
python -m portfolio_opt --help                            # every option
```

It prints the allocations and risk tables and writes charts and CSVs to `outputs/`.
For a narrated walkthrough open **`Portfolio Optimization using Monte Carlo Simulation.ipynb`**
(set `USE_DEMO_DATA = True` in the first cell to run without internet).

Useful options: `--max-weight 0.4` (cap any one stock at 40%), `--risk-free 0.04`, `--no-shrinkage`,
`--n-portfolios 100000`, `--cost-bps 10`, `--prices-csv my_prices.csv`, `--benchmark`.

## How it works

1. **Data**: split/dividend-adjusted closes from Yahoo Finance (cached to `.cache/`), restricted to the window where *all* assets exist.
2. **Estimation**: annualised expected returns `mu` and covariance `Sigma`; covariance uses **Ledoit-Wolf shrinkage** by default, which is more stable than the raw sample matrix.
3. **Monte Carlo**: weights drawn uniformly over all long-only, fully-invested portfolios (flat Dirichlet); return = `w'mu`, volatility = `sqrt(w'Σw)`, Sharpe = `(return - rf) / volatility`.
4. **Optimisation**: SciPy SLSQP with multiple starting points, weights ≥ 0, sum = 1, optional per-asset cap. The efficient frontier is the minimum-variance portfolio at each target return.
5. **Risk**: historical VaR/CVaR at 95% and 99%, a normal-distribution VaR for comparison, a 10-day Monte Carlo VaR, max drawdown, and each asset's **risk contribution** (share of portfolio variance, which is often very different from its capital weight).
6. **Backtest**: every 63 trading days, estimate from the previous 756 days, hold the optimised weights over the next unseen quarter, charge transaction costs on turnover, repeat.

## Findings worth knowing

* **Vectorising beat parallelising.** The same 30,000-portfolio simulation, timed here (2-core cloud machine, `--benchmark` reproduces it on yours):

  | Portfolios | Python loop | Vectorised NumPy | Joblib parallel |
  |---:|---:|---:|---:|
  | 30,000 | 0.08 s | **0.004 s** | 1.2 s |
  | 1,000,000 | n/a | **0.17 s** | 0.27 s |
  | 20,000,000 | n/a | **3.3 s** | 4.5 s |

  Each portfolio is a few microseconds of arithmetic, so process start-up and data transfer cost more than the work saved. (The first version of this project, which launched one Joblib task per portfolio, reported a 1.99x speedup over a loop; the vectorised version is far faster than either.) `simulate_parallel` is still included, with independent random streams so results are reproducible and identical for any `n_jobs`; I did not find a size where it wins on 2 cores.
* **Always judge an optimiser out-of-sample.** In-sample, Max Sharpe looks best by construction. Expected returns are noisy estimates, so max-Sharpe portfolios are concentrated and often disappoint on unseen data. The backtest compares them with simple equal-weighting and minimum volatility. Run it on your own tickers before trusting an allocation.
* **Capital weight is not risk weight.** Check `risk_contributions.png`.

## Data

* Live data needs internet access to Yahoo Finance via `yfinance`. Prices are cached after the first run.
* `--demo` / `demo_prices()` generates **synthetic** prices calibrated to the daily statistics of the original six stocks. It exists so the project runs offline and so the tests are deterministic. **Results on it say nothing about real markets.** The images in `docs/` come from it.
* `yfinance` now adjusts prices by default and no longer returns an `Adj Close` column; the loader handles both old and new layouts.
* The notebook is committed without outputs because they depend on the data you run it on.

## Project layout

```
portfolio_opt/
  data.py        download / cache / clean prices, returns, mu & Sigma estimation, demo data
  simulation.py  Monte Carlo: loop, vectorised and parallel implementations + benchmark
  optimize.py    max Sharpe, min volatility, equal weight, efficient frontier
  risk.py        VaR, CVaR, drawdown, Sharpe/Sortino/Calmar, risk contributions
  backtest.py    walk-forward out-of-sample backtest with costs
  plotting.py    all charts
  cli.py         `python -m portfolio_opt`
tests/           30 tests: maths checked against independent calculations and known cases
Portfolio Optimization using Monte Carlo Simulation.ipynb   narrated walkthrough
```

Run the tests with `python -m pytest`.

## What changed from the first version

* Fixed the `Adj Close` crash on current `yfinance`.
* Fixed inconsistent estimation windows (assets that IPO'd later had statistics from different periods).
* Replaced the per-portfolio Joblib loop (which also discarded the weights and Sharpe ratios) with correct, reproducible vectorised and chunked-parallel simulation.
* Added the efficient frontier curve, minimum-volatility and equal-weight portfolios, per-asset caps, risk-free rate and covariance shrinkage.
* Added the actual *risk assessment* (VaR, CVaR, drawdown, risk contributions) and the out-of-sample backtest.
* Added a CLI, tests, `requirements.txt`, and this documentation.

## Limitations

Long-only, single-period mean-variance; expected returns are historical averages; returns are assumed to be well described by their mean and covariance (the normal-VaR vs historical-VaR comparison shows where that breaks down); no taxes, slippage or short selling. This is an educational analysis, **not investment advice**.

**Keywords:** portfolio optimization, Monte Carlo simulation, Markowitz, efficient frontier, Value at Risk, CVaR, backtesting, Python
