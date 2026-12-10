"""Markowitz mean-variance optimisation (long-only, fully invested)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize


@dataclass
class Portfolio:
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float

    def as_dict(self) -> dict:
        return {
            "weights": {k: round(float(v), 6) for k, v in self.weights.items()},
            "expected_return": self.expected_return,
            "volatility": self.volatility,
            "sharpe": self.sharpe,
        }


def portfolio_stats(w, mu, cov, rf: float = 0.0):
    w = np.asarray(w, dtype=float)
    ret = float(w @ np.asarray(mu))
    vol = float(np.sqrt(w @ np.asarray(cov) @ w))
    return ret, vol, (ret - rf) / vol if vol > 0 else np.nan


def _build(w, mu, cov, rf, clean_tol=1e-4) -> Portfolio:
    w = np.where(np.abs(w) < clean_tol, 0.0, w)  # remove solver noise such as 2.6e-17
    w = w / w.sum()
    ret, vol, sharpe = portfolio_stats(w, mu.values, cov.values, rf)
    return Portfolio(pd.Series(w, index=mu.index), ret, vol, sharpe)


def _setup(mu, max_weight, min_weight):
    k = len(mu)
    if max_weight * k < 1 - 1e-12:
        raise ValueError(f"max_weight={max_weight} is infeasible for {k} assets.")
    if min_weight * k > 1 + 1e-12:
        raise ValueError(f"min_weight={min_weight} is infeasible for {k} assets.")
    return [(min_weight, max_weight)] * k, ({"type": "eq", "fun": lambda x: x.sum() - 1.0},)


def _starts(k, n_starts, bounds, seed=0):
    rng = np.random.default_rng(seed)
    starts = [np.full(k, 1.0 / k)] + [rng.dirichlet(np.ones(k)) for _ in range(max(n_starts - 1, 0))]
    lo, hi = bounds[0]
    return [np.clip(s, lo, hi) / np.clip(s, lo, hi).sum() for s in starts]


def _solve(fun, x0s, bounds, cons):
    best = None
    for x0 in x0s:
        res = minimize(fun, x0, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("Optimiser did not converge. Try loosening the weight bounds.")
    return best


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0, max_weight: float = 1.0,
               min_weight: float = 0.0, n_starts: int = 5) -> Portfolio:
    """Tangency portfolio: maximum Sharpe ratio."""
    bounds, cons = _setup(mu, max_weight, min_weight)
    m, c = mu.values, cov.values

    def neg_sharpe(w):
        vol = np.sqrt(w @ c @ w)
        return -(w @ m - rf) / max(vol, 1e-12)

    res = _solve(neg_sharpe, _starts(len(mu), n_starts, bounds), bounds, cons)
    return _build(res.x, mu, cov, rf)


def min_volatility(mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0, max_weight: float = 1.0,
                   min_weight: float = 0.0, n_starts: int = 3) -> Portfolio:
    """Global minimum-variance portfolio."""
    bounds, cons = _setup(mu, max_weight, min_weight)
    c = cov.values
    res = _solve(lambda w: w @ c @ w, _starts(len(mu), n_starts, bounds), bounds, cons)
    return _build(res.x, mu, cov, rf)


def equal_weight(mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0, **_) -> Portfolio:
    return _build(np.full(len(mu), 1.0 / len(mu)), mu, cov, rf)


def efficient_frontier(mu: pd.Series, cov: pd.DataFrame, n_points: int = 40, rf: float = 0.0,
                       max_weight: float = 1.0, min_weight: float = 0.0) -> pd.DataFrame:
    """Minimum-volatility portfolio for each target return between the min-vol and max-return portfolios.

    Returns a DataFrame with columns ``return``, ``volatility``, ``sharpe`` (frontier points,
    lowest to highest return) plus one weight column per asset.
    """
    bounds, cons0 = _setup(mu, max_weight, min_weight)
    m, c = mu.values, cov.values
    k = len(mu)
    lp = linprog(-m, A_eq=np.ones((1, k)), b_eq=[1.0], bounds=bounds, method="highs")
    if not lp.success:
        raise RuntimeError("Could not determine the maximum attainable return.")
    r_hi = float(-lp.fun)
    r_lo = min_volatility(mu, cov, rf, max_weight, min_weight).expected_return
    rows, x0 = [], np.full(k, 1.0 / k)
    for target in np.linspace(r_lo, r_hi, n_points):
        cons = (*cons0, {"type": "eq", "fun": lambda x, t=target: x @ m - t})
        res = minimize(lambda w: w @ c @ w, x0, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        if not res.success:
            warnings.warn(f"Frontier point at return {target:.3f} did not converge; skipped.")
            continue
        x0 = res.x
        ret, vol, sharpe = portfolio_stats(res.x, m, c, rf)
        rows.append({"return": ret, "volatility": vol, "sharpe": sharpe, **dict(zip(mu.index, res.x))})
    return pd.DataFrame(rows)
