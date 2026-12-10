"""Command-line pipeline:  python -m portfolio_opt --help"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from . import data, optimize, risk, simulation
from .backtest import default_strategies, walk_forward

DEFAULT_TICKERS = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA", "META"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m portfolio_opt",
        description="Monte Carlo + Markowitz portfolio optimisation with risk assessment and walk-forward backtest.",
    )
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS, help="Yahoo Finance tickers")
    p.add_argument("--start", default="2012-06-01")
    p.add_argument("--end", default="2022-12-31", help="exclusive end date")
    p.add_argument("--prices-csv", help="use this CSV (Date index, one column per ticker) instead of downloading")
    p.add_argument("--demo", action="store_true", help="use SYNTHETIC demo prices (offline; not real market data)")
    p.add_argument("--cache-dir", default=".cache", help="where downloaded prices are cached ('' to disable)")
    p.add_argument("--n-portfolios", type=int, default=30_000)
    p.add_argument("--risk-free", type=float, default=0.0, help="annual risk-free rate, e.g. 0.04")
    p.add_argument("--max-weight", type=float, default=1.0, help="cap on any single asset, e.g. 0.4")
    p.add_argument("--no-shrinkage", action="store_true", help="use the raw sample covariance")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-days", type=int, default=756, help="backtest estimation window")
    p.add_argument("--rebalance-days", type=int, default=63)
    p.add_argument("--cost-bps", type=float, default=5.0, help="backtest transaction cost per unit turnover")
    p.add_argument("--no-backtest", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="time loop vs vectorised vs parallel simulation")
    p.add_argument("--out-dir", default="outputs")
    return p


def _pct(x):
    return f"{x * 100:6.2f}%"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- data ------------------------------------------------------------ #
    if args.demo:
        prices = data.demo_prices(args.tickers)
        print("NOTE: using SYNTHETIC demo prices - results are illustrative, not real market results.\n")
    elif args.prices_csv:
        prices = data.load_prices_csv(args.prices_csv)
    else:
        prices = data.download_prices(args.tickers, args.start, args.end, args.cache_dir or None)
    prices = data.prepare_prices(prices)
    returns = data.compute_returns(prices)
    mu, cov = data.estimate_inputs(returns, shrinkage=not args.no_shrinkage)
    rf = args.risk_free
    print(f"Assets: {', '.join(prices.columns)}")
    print(f"Window: {prices.index[0]:%Y-%m-%d} -> {prices.index[-1]:%Y-%m-%d} ({len(returns)} daily returns)\n")

    # ---- optimisation ---------------------------------------------------- #
    cap = args.max_weight
    portfolios = {
        "Max Sharpe": optimize.max_sharpe(mu, cov, rf, cap),
        "Min Volatility": optimize.min_volatility(mu, cov, rf, cap),
        "Equal Weight": optimize.equal_weight(mu, cov, rf),
    }
    sim = simulation.simulate_parallel(mu, cov, args.n_portfolios, rf, seed=args.seed,
                                       max_weight=cap, n_jobs=args.n_jobs)
    frontier = optimize.efficient_frontier(mu, cov, 40, rf, cap)

    print("Optimal allocations (in-sample)")
    print(pd.DataFrame({k: p.weights for k, p in portfolios.items()}).map(lambda v: f"{v * 100:5.1f}%").to_string())
    print()
    table = pd.DataFrame({k: {"Return": p.expected_return, "Volatility": p.volatility, "Sharpe": p.sharpe}
                          for k, p in portfolios.items()}).T
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    best = sim.best("sharpe")
    print(f"\nBest of {len(sim):,} random portfolios: Sharpe {best['sharpe']:.3f} "
          f"(optimiser: {portfolios['Max Sharpe'].sharpe:.3f})\n")

    # ---- risk ------------------------------------------------------------ #
    risk_rows, contribs = {}, {}
    for name, p in portfolios.items():
        daily = risk.portfolio_returns(returns, p.weights)
        s = risk.performance_summary(daily, rf)
        mc95, mccv95 = risk.monte_carlo_var(returns.mean().values, returns.cov().values, p.weights.values,
                                            horizon=10, level=0.95, seed=args.seed)
        s.update({"var_95_10d_mc": mc95, "cvar_95_10d_mc": mccv95,
                  "var_95_1d_normal": risk.parametric_var(daily, 0.95)})
        risk_rows[name] = s
        contribs[name] = risk.risk_contributions(p.weights, cov)
    risk_df = pd.DataFrame(risk_rows)
    print("Risk assessment (in-sample, daily rebalanced)")
    print(risk_df.map(lambda v: f"{v:.3f}").to_string())
    print()

    # ---- backtest -------------------------------------------------------- #
    bt_summary = None
    if not args.no_backtest:
        try:
            daily, turnover = walk_forward(returns, default_strategies(rf, cap), args.train_days,
                                           args.rebalance_days, not args.no_shrinkage, args.cost_bps, rf, cap)
            bt_summary = pd.DataFrame({c: risk.performance_summary(daily[c], rf) for c in daily}).T
            bt_summary["avg_turnover"] = turnover
            print(f"Walk-forward backtest (out-of-sample, {args.cost_bps:g} bps costs): "
                  f"{daily.index[0]:%Y-%m-%d} -> {daily.index[-1]:%Y-%m-%d}")
            cols = ["cagr", "volatility", "sharpe", "sortino", "max_drawdown", "cvar_95_1d", "avg_turnover"]
            print(bt_summary[cols].to_string(float_format=lambda v: f"{v:.3f}"))
            print()
        except ValueError as exc:
            print(f"Backtest skipped: {exc}\n")
            daily = None
    else:
        daily = None

    if args.benchmark:
        bench = simulation.benchmark(mu, cov, n_jobs=args.n_jobs)
        print("Simulation speed (lower is faster)")
        print(bench.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        bench.to_csv(out / "benchmark.csv", index=False)
        print()

    # ---- artefacts ------------------------------------------------------- #
    from . import plotting  # imported late so --help stays fast

    plotting.plot_prices(prices, out / "prices.png")
    plotting.plot_correlation(returns, out / "correlation.png")
    plotting.plot_frontier(sim, frontier, mu, cov, portfolios, rf, out / "efficient_frontier.png")
    plotting.plot_weights(portfolios, out / "allocations.png")
    plotting.plot_risk_contributions(portfolios["Max Sharpe"].weights, contribs["Max Sharpe"], "Max Sharpe",
                                     out / "risk_contributions.png")
    if daily is not None:
        plotting.plot_backtest(daily, out / "backtest.png")
    risk_df.to_csv(out / "risk_report.csv")
    frontier.to_csv(out / "efficient_frontier.csv", index=False)
    if bt_summary is not None:
        bt_summary.to_csv(out / "backtest_summary.csv")
    summary = {
        "assets": list(prices.columns),
        "window": [str(prices.index[0].date()), str(prices.index[-1].date())],
        "risk_free": rf,
        "max_weight": cap,
        "synthetic_data": bool(args.demo),
        "portfolios": {k: p.as_dict() for k, p in portfolios.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Charts and tables written to {out.resolve()}/")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
