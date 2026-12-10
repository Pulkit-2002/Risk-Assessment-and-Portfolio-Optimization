"""Monte Carlo generation of random long-only portfolios.

Three implementations of the same experiment, so the speed claim can be *measured*:

* ``simulate_loop``        - plain Python loop (what the original notebook did)
* ``simulate_vectorized``  - one NumPy call for all portfolios
* ``simulate_parallel``    - vectorised chunks distributed over CPU cores with Joblib

Weights are drawn from a flat Dirichlet distribution, i.e. uniformly over the set of
long-only, fully-invested portfolios. The original ``random() / sum`` approach concentrates
samples near the equal-weight portfolio and rarely explores concentrated portfolios.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


@dataclass
class SimulationResult:
    """Annualised results for ``n`` random portfolios (weights has shape ``(n, k)``)."""

    returns: np.ndarray
    volatility: np.ndarray
    sharpe: np.ndarray
    weights: np.ndarray
    tickers: list

    def __len__(self):
        return len(self.returns)

    def best(self, key: str = "sharpe") -> dict:
        """Return the best sampled portfolio: max Sharpe ('sharpe') or min volatility ('volatility')."""
        i = int(np.argmax(self.sharpe)) if key == "sharpe" else int(np.argmin(self.volatility))
        return {
            "weights": pd.Series(self.weights[i], index=self.tickers),
            "return": float(self.returns[i]),
            "volatility": float(self.volatility[i]),
            "sharpe": float(self.sharpe[i]),
        }


def sample_weights(n: int, k: int, rng: np.random.Generator, max_weight: float | None = None) -> np.ndarray:
    """Uniformly sample ``n`` long-only portfolios of ``k`` assets (optionally capped per asset)."""
    if max_weight is None or max_weight >= 1.0:
        return rng.dirichlet(np.ones(k), size=n)
    if max_weight * k < 1.0 - 1e-12:
        raise ValueError(f"max_weight={max_weight} is infeasible for {k} assets (need max_weight >= 1/{k}).")
    kept: list[np.ndarray] = []
    have = 0
    for _ in range(200):  # rejection sampling
        w = rng.dirichlet(np.ones(k), size=max(n, 1000))
        w = w[(w <= max_weight).all(axis=1)]
        kept.append(w)
        have += len(w)
        if have >= n:
            return np.vstack(kept)[:n]
    raise RuntimeError("max_weight is too tight for rejection sampling; use a looser cap.")


def _evaluate(weights: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float):
    ret = weights @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights))
    return ret, vol, (ret - rf) / vol


def _pack(w, mu, cov, rf, tickers) -> SimulationResult:
    ret, vol, sharpe = _evaluate(w, mu, cov, rf)
    return SimulationResult(ret, vol, sharpe, w, tickers)


def simulate_vectorized(mu: pd.Series, cov: pd.DataFrame, n: int = 30_000, rf: float = 0.0,
                        seed=None, max_weight: float | None = None) -> SimulationResult:
    rng = np.random.default_rng(seed)
    w = sample_weights(n, len(mu), rng, max_weight)
    return _pack(w, mu.values, cov.values, rf, list(mu.index))


def simulate_loop(mu: pd.Series, cov: pd.DataFrame, n: int = 30_000, rf: float = 0.0,
                  seed=None, max_weight: float | None = None) -> SimulationResult:
    """Reference implementation with a Python loop (slow; kept for benchmarking/testing)."""
    rng = np.random.default_rng(seed)
    w = sample_weights(n, len(mu), rng, max_weight)
    m, c = mu.values, cov.values
    ret, vol = np.empty(n), np.empty(n)
    for i in range(n):
        ret[i] = w[i] @ m
        vol[i] = np.sqrt(w[i] @ c @ w[i])
    return SimulationResult(ret, vol, (ret - rf) / vol, w, list(mu.index))


def _chunk(n, k, mu, cov, rf, seed_seq, max_weight):
    rng = np.random.default_rng(seed_seq)
    w = sample_weights(n, k, rng, max_weight)
    return (w, *_evaluate(w, mu, cov, rf))


def simulate_parallel(mu: pd.Series, cov: pd.DataFrame, n: int = 30_000, rf: float = 0.0, seed=None,
                      max_weight: float | None = None, n_jobs: int = -1,
                      chunk_size: int = 250_000) -> SimulationResult:
    """Vectorised chunks run on several CPU cores.

    Each chunk gets an independent RNG stream (``SeedSequence.spawn``), and the chunking
    depends only on ``n`` and ``chunk_size`` - so the result is identical for any ``n_jobs``.
    Process start-up and data transfer cost real time, so this only pays off for very large ``n``.
    """
    sizes = [chunk_size] * (n // chunk_size) + ([n % chunk_size] if n % chunk_size else [])
    seeds = np.random.SeedSequence(seed).spawn(len(sizes))
    out = Parallel(n_jobs=n_jobs)(
        delayed(_chunk)(s, len(mu), mu.values, cov.values, rf, ss, max_weight) for s, ss in zip(sizes, seeds)
    )
    w = np.vstack([o[0] for o in out])
    return SimulationResult(
        np.concatenate([o[1] for o in out]), np.concatenate([o[2] for o in out]),
        np.concatenate([o[3] for o in out]), w, list(mu.index),
    )


def benchmark(mu: pd.Series, cov: pd.DataFrame, sizes=(30_000, 1_000_000), n_jobs: int = -1,
              loop_limit: int = 100_000, seed: int = 0) -> pd.DataFrame:
    """Time the three implementations. The loop is skipped above ``loop_limit`` portfolios."""
    rows = []
    for n in sizes:
        for name, fn in (("loop", simulate_loop), ("vectorized", simulate_vectorized), ("parallel", simulate_parallel)):
            if name == "loop" and n > loop_limit:
                continue
            kwargs = {"n_jobs": n_jobs} if name == "parallel" else {}
            t0 = time.perf_counter()
            fn(mu, cov, n, seed=seed, **kwargs)
            rows.append({"portfolios": n, "method": name, "seconds": time.perf_counter() - t0})
    df = pd.DataFrame(rows)
    base = df[df.method == "vectorized"].set_index("portfolios")["seconds"]
    df["vs_vectorized"] = df.apply(lambda r: r.seconds / base[r.portfolios], axis=1)
    return df
