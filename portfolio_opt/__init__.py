"""Monte Carlo + Markowitz portfolio optimisation with risk assessment."""
from . import backtest, data, optimize, plotting, risk, simulation
from .data import compute_returns, demo_prices, download_prices, estimate_inputs, prepare_prices
from .optimize import efficient_frontier, equal_weight, max_sharpe, min_volatility
from .simulation import simulate_loop, simulate_parallel, simulate_vectorized

__all__ = [
    "backtest", "data", "optimize", "plotting", "risk", "simulation",
    "compute_returns", "demo_prices", "download_prices", "estimate_inputs", "prepare_prices",
    "efficient_frontier", "equal_weight", "max_sharpe", "min_volatility",
    "simulate_loop", "simulate_parallel", "simulate_vectorized",
]
__version__ = "2.0.0"
