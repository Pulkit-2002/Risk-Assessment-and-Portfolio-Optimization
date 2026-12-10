"""Charts. Every function returns the Figure and optionally saves it to ``path``."""
from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .risk import drawdown_series


def _finish(fig, path):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_prices(prices: pd.DataFrame, path=None):
    """Prices rebased to 100 so assets are comparable."""
    fig, ax = plt.subplots(figsize=(11, 5))
    (prices / prices.iloc[0] * 100).plot(ax=ax, lw=1.4)
    ax.set_yscale("log")
    ax.set(title="Growth of 100 invested (log scale)", xlabel="", ylabel="Value")
    ax.grid(alpha=0.3)
    return _finish(fig, path)


def plot_correlation(returns: pd.DataFrame, path=None):
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdYlGn_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Correlation")
    ax.set_title("Return correlations")
    return _finish(fig, path)


def plot_frontier(sim, frontier, mu, cov, portfolios: dict, rf: float = 0.0, path=None):
    """Monte Carlo cloud + analytic efficient frontier + individual assets + key portfolios."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sc = ax.scatter(sim.volatility, sim.returns, c=sim.sharpe, cmap="viridis", s=6, alpha=0.5,
                    label=f"{len(sim):,} random portfolios")
    fig.colorbar(sc, ax=ax, label="Sharpe ratio")
    ax.plot(frontier["volatility"], frontier["return"], "r-", lw=2.2, label="Efficient frontier")
    vols = np.sqrt(np.diag(cov.values))
    ax.scatter(vols, mu.values, marker="D", c="white", edgecolors="black", s=45, zorder=4, label="Individual assets")
    for name, v, r in zip(mu.index, vols, mu.values):
        ax.annotate(name, (v, r), textcoords="offset points", xytext=(5, 5), fontsize=8)
    styles = {"Max Sharpe": ("*", "gold"), "Min Volatility": ("P", "deepskyblue"), "Equal Weight": ("s", "orange")}
    for name, p in portfolios.items():
        marker, color = styles.get(name, ("o", "red"))
        ax.scatter(p.volatility, p.expected_return, marker=marker, s=260, c=color, edgecolors="black", zorder=5,
                   label=f"{name} (Sharpe {p.sharpe:.2f})")
    if "Max Sharpe" in portfolios:  # capital market line
        t = portfolios["Max Sharpe"]
        x = np.array([0, frontier["volatility"].max()])
        ax.plot(x, rf + t.sharpe * x, "k--", lw=1, alpha=0.6, label="Capital market line")
    ax.set(title="Efficient frontier", xlabel="Annualised volatility", ylabel="Annualised expected return",
           xlim=(0, None))
    ax.legend(loc="lower right", fontsize=8, markerscale=0.45, labelspacing=0.9)
    ax.grid(alpha=0.3)
    return _finish(fig, path)


def plot_weights(portfolios: dict, path=None):
    df = pd.DataFrame({k: p.weights for k, p in portfolios.items()})
    fig, ax = plt.subplots(figsize=(9, 5))
    df.T.plot(kind="bar", stacked=True, ax=ax, colormap="tab10", width=0.6)
    ax.set(title="Portfolio allocations", ylabel="Weight", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=0)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    return _finish(fig, path)


def plot_risk_contributions(weights: pd.Series, contrib: pd.Series, name: str, path=None):
    df = pd.DataFrame({"Capital weight": weights, "Risk contribution": contrib})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    df.plot(kind="bar", ax=ax, width=0.75)
    ax.set(title=f"{name}: where the risk comes from", ylabel="Share of portfolio")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    return _finish(fig, path)


def plot_backtest(daily: pd.DataFrame, path=None):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    (1 + daily).cumprod().plot(ax=axes[0], lw=1.6)
    axes[0].set(title="Out-of-sample growth of 1 (walk-forward)", ylabel="Wealth")
    axes[0].grid(alpha=0.3)
    # use pandas for both panels: mixing pandas and raw matplotlib date handling on a shared
    # x-axis silently draws the second panel off-screen
    pd.DataFrame({c: drawdown_series(daily[c]) for c in daily.columns}).plot(ax=axes[1], lw=1.2, legend=False)
    axes[1].set(title="Drawdown", ylabel="From peak")
    axes[1].grid(alpha=0.3)
    return _finish(fig, path)
