"""Risk assessment: VaR, CVaR, drawdown, risk contributions and summary statistics.

Convention: VaR and CVaR are reported as positive loss fractions (0.02 = a 2% loss).
Daily portfolio returns assume daily rebalancing to the target weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import TRADING_DAYS


def portfolio_returns(log_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily simple returns of a constant-weight portfolio built from daily log returns."""
    simple = np.expm1(log_returns[weights.index])
    return simple @ weights


def historical_var_cvar(port: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Historical-simulation VaR and Expected Shortfall (CVaR) at ``level`` confidence."""
    q = np.quantile(port, 1 - level)
    tail = port[port <= q]
    return float(-q), float(-tail.mean())


def parametric_var(port: pd.Series, level: float = 0.95) -> float:
    """Normal-distribution VaR (understates tail risk when returns are fat-tailed)."""
    return float(-(port.mean() + norm.ppf(1 - level) * port.std(ddof=1)))


def max_drawdown(port: pd.Series) -> float:
    """Largest peak-to-trough fall of cumulative wealth, as a positive fraction."""
    wealth = (1 + port).cumprod()
    return float(-(wealth / wealth.cummax() - 1).min())


def drawdown_series(port: pd.Series) -> pd.Series:
    wealth = (1 + port).cumprod()
    return wealth / wealth.cummax() - 1


def monte_carlo_var(mu_daily: np.ndarray, cov_daily: np.ndarray, weights: np.ndarray, horizon: int = 10,
                    level: float = 0.95, n: int = 100_000, seed=None) -> tuple[float, float]:
    """Multi-day VaR/CVaR from simulated multivariate-normal asset returns (log returns summed over the horizon)."""
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(mu_daily * horizon, cov_daily * horizon, size=n)
    pnl = np.expm1(draws) @ weights
    q = np.quantile(pnl, 1 - level)
    return float(-q), float(-pnl[pnl <= q].mean())


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Share of total portfolio variance contributed by each asset (sums to 1)."""
    w = weights.values
    cv = cov.loc[weights.index, weights.index].values
    contrib = w * (cv @ w)
    return pd.Series(contrib / contrib.sum(), index=weights.index)


def performance_summary(port: pd.Series, rf: float = 0.0, periods: int = TRADING_DAYS) -> dict:
    """Headline performance and risk numbers for a daily return series."""
    n = len(port)
    wealth = (1 + port).cumprod()
    cagr = float(wealth.iloc[-1] ** (periods / n) - 1)
    vol = float(port.std(ddof=1) * np.sqrt(periods))
    excess = port - rf / periods
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)) * np.sqrt(periods)
    mdd = max_drawdown(port)
    var95, cvar95 = historical_var_cvar(port, 0.95)
    var99, cvar99 = historical_var_cvar(port, 0.99)
    return {
        "cagr": cagr,
        "volatility": vol,
        "sharpe": float(excess.mean() * periods / vol) if vol > 0 else np.nan,
        "sortino": float(excess.mean() * periods / downside) if downside > 0 else np.nan,
        "max_drawdown": mdd,
        "calmar": cagr / mdd if mdd > 0 else np.nan,
        "var_95_1d": var95,
        "cvar_95_1d": cvar95,
        "var_99_1d": var99,
        "cvar_99_1d": cvar99,
    }
