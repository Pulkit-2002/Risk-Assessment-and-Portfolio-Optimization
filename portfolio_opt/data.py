"""Data loading and input estimation.

Three ways to get prices:

* ``download_prices``  - live from Yahoo Finance via ``yfinance`` (optionally cached to CSV)
* ``load_prices_csv``  - your own file (Date index, one column per ticker)
* ``demo_prices``      - reproducible *synthetic* prices for offline demos and tests.
                         These are NOT real market data.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Live / file data
# --------------------------------------------------------------------------- #
def download_prices(tickers, start, end, cache_dir=None) -> pd.DataFrame:
    """Download split/dividend-adjusted close prices from Yahoo Finance.

    ``end`` is exclusive (yfinance convention). With ``cache_dir`` set, the result is
    stored as CSV and re-used on later calls, so reruns are instant and offline-safe.
    """
    tickers = [t.strip().upper() for t in tickers]
    cache_file = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.md5(f"{sorted(tickers)}|{start}|{end}".encode()).hexdigest()[:12]
        cache_file = cache_dir / f"prices_{key}.csv"
        if cache_file.exists():
            log.info("Loading cached prices from %s", cache_file)
            return load_prices_csv(cache_file)

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("yfinance is required for live data: pip install yfinance") from exc

    # auto_adjust=True is yfinance's default: 'Close' is already adjusted, and there is
    # no 'Adj Close' column any more (the original notebook's ['Adj Close'] raises KeyError).
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(
            f"No data returned for {tickers} between {start} and {end}. "
            "Check the tickers, the dates and your internet connection."
        )
    prices = _extract_close(raw, tickers)
    if cache_file is not None:
        prices.to_csv(cache_file)
    return prices


def _extract_close(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Pull the Close block out of yfinance output (MultiIndex or flat columns)."""
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        field = "Close" if "Close" in level0 else "Adj Close"
        prices = raw[field]
    else:
        field = "Close" if "Close" in raw.columns else "Adj Close"
        prices = raw[[field]]
        prices.columns = tickers[:1]
    prices = prices.copy()
    prices.columns = [str(c).upper() for c in prices.columns]
    return prices


def load_prices_csv(path) -> pd.DataFrame:
    """Load a price file with a Date index and one column per ticker."""
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def prepare_prices(prices: pd.DataFrame, min_obs: int = 252) -> pd.DataFrame:
    """Clean prices and restrict them to the window where *every* asset has data.

    The original notebook started in 2002 while GOOGL/TSLA/META only began trading in
    2004/2010/2012. Statistics were then computed over different windows per asset, which
    biases the covariance matrix. Using the common window keeps them consistent.
    """
    prices = prices.sort_index()
    prices = prices.loc[:, prices.notna().any()]
    if prices.shape[1] < 2:
        raise ValueError("Need at least two assets with price data.")
    first_valid = prices.apply(pd.Series.first_valid_index)
    log.info("First available date per asset:\n%s", first_valid.to_string())
    prices = prices.dropna(how="any")
    if len(prices) < min_obs:
        raise ValueError(
            f"Only {len(prices)} common trading days across all assets (need >= {min_obs}). "
            "Use a longer date range or fewer/younger tickers."
        )
    return prices


# --------------------------------------------------------------------------- #
# Returns and estimation
# --------------------------------------------------------------------------- #
def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns."""
    return np.log(prices / prices.shift(1)).dropna()


def estimate_inputs(returns: pd.DataFrame, shrinkage: bool = True, periods: int = TRADING_DAYS):
    """Annualised expected returns and covariance matrix.

    Input is daily *log* returns; they are converted to simple returns first, because the
    mean-variance formulas (portfolio return = w'mu, variance = w'Sigma w) are exact for
    simple, not log, returns. This also makes the optimiser's Sharpe ratio agree with the
    Sharpe ratio measured on the portfolio's actual daily returns.

    ``shrinkage=True`` uses Ledoit-Wolf, which markedly reduces the estimation error that
    makes plain sample covariances unstable in mean-variance optimisation.
    """
    simple = np.expm1(returns)
    mu = simple.mean() * periods
    if shrinkage:
        try:
            from sklearn.covariance import LedoitWolf

            cov_daily = LedoitWolf().fit(simple.values).covariance_
            cov = pd.DataFrame(cov_daily * periods, index=returns.columns, columns=returns.columns)
            return mu, cov
        except ImportError:  # pragma: no cover
            log.warning("scikit-learn not installed - falling back to the sample covariance.")
    return mu, simple.cov() * periods


# --------------------------------------------------------------------------- #
# Synthetic demo data
# --------------------------------------------------------------------------- #
# Daily mean / covariance printed by the original notebook (AAPL, AMZN, GOOGL, META, MSFT, TSLA).
_REF_TICKERS = ["AAPL", "AMZN", "GOOGL", "META", "MSFT", "TSLA"]
_REF_MEAN = np.array([0.001117, 0.000952, 0.000770, 0.000429, 0.000461, 0.001381])
_REF_COV = np.array(
    [
        [0.000474, 0.000241, 0.000213, 0.000203, 0.000201, 0.000231],
        [0.000241, 0.000669, 0.000240, 0.000255, 0.000224, 0.000265],
        [0.000213, 0.000240, 0.000371, 0.000233, 0.000188, 0.000208],
        [0.000203, 0.000255, 0.000233, 0.000647, 0.000199, 0.000260],
        [0.000201, 0.000224, 0.000188, 0.000199, 0.000314, 0.000212],
        [0.000231, 0.000265, 0.000208, 0.000260, 0.000212, 0.001286],
    ]
)


def demo_prices(tickers=None, n_days: int = 2520, seed: int = 42, end: str = "2022-12-30") -> pd.DataFrame:
    """Reproducible *synthetic* prices for offline demos and tests (not real data).

    For the six default tickers the generator is calibrated to the daily statistics printed
    in the original notebook; for any other ticker it draws plausible volatilities and
    correlations from a one-factor model.
    """
    tickers = [t.upper() for t in (tickers or _REF_TICKERS)]
    rng = np.random.default_rng(seed)
    k = len(tickers)
    if set(tickers) <= set(_REF_TICKERS):
        idx = [_REF_TICKERS.index(t) for t in tickers]
        mean, cov = _REF_MEAN[idx], _REF_COV[np.ix_(idx, idx)]
    else:
        vol = rng.uniform(0.012, 0.03, k)
        beta = rng.uniform(0.5, 0.9, k)
        corr = np.outer(beta, beta)
        np.fill_diagonal(corr, 1.0)
        cov = corr * np.outer(vol, vol)
        mean = rng.uniform(0.0003, 0.0012, k)
    rets = rng.multivariate_normal(mean, cov, size=n_days)
    dates = pd.bdate_range(end=end, periods=n_days)
    return pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=tickers)
