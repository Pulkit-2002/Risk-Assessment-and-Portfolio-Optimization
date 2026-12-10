"""Walk-forward (out-of-sample) backtest.

Optimising and evaluating on the same data always flatters the optimiser. Here, weights are
re-estimated every ``rebalance_days`` using only the previous ``train_days`` of data and then
held (drifting with prices) over the next, unseen period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import estimate_inputs
from .optimize import equal_weight, max_sharpe, min_volatility


def default_strategies(rf: float = 0.0, max_weight: float = 1.0) -> dict:
    return {
        "Max Sharpe": lambda mu, cov: max_sharpe(mu, cov, rf, max_weight).weights,
        "Min Volatility": lambda mu, cov: min_volatility(mu, cov, rf, max_weight).weights,
        "Equal Weight": lambda mu, cov: equal_weight(mu, cov, rf).weights,
    }


def walk_forward(log_returns: pd.DataFrame, strategies: dict | None = None, train_days: int = 756,
                 rebalance_days: int = 63, shrinkage: bool = True, cost_bps: float = 0.0,
                 rf: float = 0.0, max_weight: float = 1.0):
    """Run the backtest.

    Returns ``(daily_returns, turnover)``: a DataFrame of daily portfolio returns per strategy
    (out-of-sample only) and the average one-way turnover per rebalance for each strategy.
    ``cost_bps`` is charged on turnover at every rebalance.
    """
    strategies = strategies or default_strategies(rf, max_weight)
    n = len(log_returns)
    if n <= train_days + rebalance_days:
        raise ValueError(f"Need more than train_days + rebalance_days = {train_days + rebalance_days} rows; got {n}.")
    simple = np.expm1(log_returns)
    out = {name: [] for name in strategies}
    turn = {name: [] for name in strategies}
    prev_w = {name: None for name in strategies}

    for t in range(train_days, n, rebalance_days):
        mu, cov = estimate_inputs(log_returns.iloc[t - train_days:t], shrinkage)
        block = simple.iloc[t:t + rebalance_days]
        for name, fn in strategies.items():
            w = fn(mu, cov).reindex(block.columns).fillna(0.0)
            cost = 0.0
            if prev_w[name] is not None:
                tv = float(0.5 * np.abs(w.values - prev_w[name]).sum())
                turn[name].append(tv)
                cost = tv * cost_bps / 1e4
            # buy-and-hold inside the block: asset values drift with their own returns
            values = (1 + block).cumprod().mul(w, axis=1)
            total = values.sum(axis=1) * (1 - cost)
            daily = total.pct_change()
            daily.iloc[0] = total.iloc[0] - 1.0
            out[name].append(daily)
            prev_w[name] = (values.iloc[-1] / values.iloc[-1].sum()).values  # weights after drift

    result = pd.DataFrame({name: pd.concat(parts) for name, parts in out.items()})
    avg_turnover = pd.Series({name: float(np.mean(v)) if v else 0.0 for name, v in turn.items()})
    return result, avg_turnover
