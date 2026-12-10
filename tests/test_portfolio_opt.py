import numpy as np
import pandas as pd
import pytest

from portfolio_opt import data, optimize, risk, simulation
from portfolio_opt.backtest import default_strategies, walk_forward


@pytest.fixture(scope="module")
def inputs():
    prices = data.demo_prices(seed=7)
    returns = data.compute_returns(data.prepare_prices(prices))
    mu, cov = data.estimate_inputs(returns, shrinkage=True)
    return returns, mu, cov


# ------------------------------- data ------------------------------------ #
def test_prepare_prices_uses_common_window():
    idx = pd.bdate_range("2020-01-01", periods=600)
    p = pd.DataFrame({"A": np.linspace(10, 20, 600), "B": np.linspace(5, 9, 600)}, index=idx)
    p.loc[idx[:100], "B"] = np.nan  # B "lists" 100 days later
    out = data.prepare_prices(p)
    assert len(out) == 500 and out.index[0] == idx[100]


def test_prepare_prices_rejects_short_history():
    idx = pd.bdate_range("2020-01-01", periods=50)
    p = pd.DataFrame({"A": range(1, 51), "B": range(2, 52)}, index=idx, dtype=float)
    with pytest.raises(ValueError):
        data.prepare_prices(p)


def test_extract_close_handles_new_and_old_yfinance_layouts():
    idx = pd.bdate_range("2024-01-01", periods=3)
    multi = pd.DataFrame(
        np.ones((3, 4)), index=idx,
        columns=pd.MultiIndex.from_product([["Close", "Volume"], ["AAA", "BBB"]]),
    )
    assert list(data._extract_close(multi, ["AAA", "BBB"]).columns) == ["AAA", "BBB"]
    flat = pd.DataFrame({"Close": [1.0, 2.0, 3.0], "Volume": [1, 1, 1]}, index=idx)
    assert list(data._extract_close(flat, ["ZZZ"]).columns) == ["ZZZ"]


def test_demo_prices_reproducible():
    pd.testing.assert_frame_equal(data.demo_prices(seed=1), data.demo_prices(seed=1))


def test_shrinkage_covariance_is_positive_definite(inputs):
    _, _, cov = inputs
    assert np.linalg.eigvalsh(cov.values).min() > 0


# ---------------------------- simulation --------------------------------- #
def test_weights_valid_and_capped():
    w = simulation.sample_weights(5000, 6, np.random.default_rng(0), max_weight=0.4)
    assert np.allclose(w.sum(axis=1), 1) and (w >= 0).all() and (w <= 0.4 + 1e-12).all()


def test_infeasible_cap_raises():
    with pytest.raises(ValueError):
        simulation.sample_weights(10, 6, np.random.default_rng(0), max_weight=0.1)


def test_vectorized_matches_loop_exactly(inputs):
    _, mu, cov = inputs
    a = simulation.simulate_vectorized(mu, cov, 2000, rf=0.02, seed=3)
    b = simulation.simulate_loop(mu, cov, 2000, rf=0.02, seed=3)
    np.testing.assert_allclose(a.returns, b.returns)
    np.testing.assert_allclose(a.volatility, b.volatility)
    np.testing.assert_allclose(a.sharpe, b.sharpe)


def test_parallel_is_reproducible_and_independent_of_n_jobs(inputs):
    _, mu, cov = inputs
    a = simulation.simulate_parallel(mu, cov, 1000, seed=5, n_jobs=1, chunk_size=300)
    b = simulation.simulate_parallel(mu, cov, 1000, seed=5, n_jobs=2, chunk_size=300)
    assert len(a) == 1000
    np.testing.assert_allclose(a.weights, b.weights)
    np.testing.assert_allclose(a.sharpe, b.sharpe)


def test_simulation_stats_are_consistent(inputs):
    _, mu, cov = inputs
    s = simulation.simulate_vectorized(mu, cov, 500, seed=1)
    i = 17
    ret, vol, sharpe = optimize.portfolio_stats(s.weights[i], mu, cov)
    assert (s.returns[i], s.volatility[i], s.sharpe[i]) == pytest.approx((ret, vol, sharpe))


# ---------------------------- optimisation ------------------------------- #
def test_max_sharpe_beats_every_random_portfolio(inputs):
    _, mu, cov = inputs
    sim = simulation.simulate_vectorized(mu, cov, 50_000, seed=0)
    opt = optimize.max_sharpe(mu, cov)
    assert opt.sharpe >= sim.sharpe.max() - 1e-9


def test_min_vol_beats_every_random_portfolio(inputs):
    _, mu, cov = inputs
    sim = simulation.simulate_vectorized(mu, cov, 50_000, seed=0)
    assert optimize.min_volatility(mu, cov).volatility <= sim.volatility.min() + 1e-9


def test_optimised_weights_are_clean_and_valid(inputs):
    _, mu, cov = inputs
    for p in (optimize.max_sharpe(mu, cov), optimize.min_volatility(mu, cov)):
        assert p.weights.sum() == pytest.approx(1.0)
        assert (p.weights >= 0).all()
        assert not ((p.weights > 0) & (p.weights < 1e-4)).any()  # no 1e-17 noise


def test_weight_cap_respected(inputs):
    _, mu, cov = inputs
    p = optimize.max_sharpe(mu, cov, max_weight=0.3)
    assert p.weights.max() <= 0.3 + 1e-6
    assert p.sharpe <= optimize.max_sharpe(mu, cov).sharpe + 1e-9  # constraint can only hurt


def test_known_two_asset_minimum_variance():
    mu = pd.Series([0.1, 0.1], index=["A", "B"])
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=mu.index, columns=mu.index)
    w = optimize.min_volatility(mu, cov).weights
    assert w["A"] == pytest.approx(0.2, abs=1e-4) and w["B"] == pytest.approx(0.8, abs=1e-4)


def test_frontier_is_monotone_and_bounded_by_special_portfolios(inputs):
    _, mu, cov = inputs
    f = optimize.efficient_frontier(mu, cov, 25)
    assert f["return"].is_monotonic_increasing
    assert f["volatility"].is_monotonic_increasing
    assert f["volatility"].iloc[0] == pytest.approx(optimize.min_volatility(mu, cov).volatility, rel=1e-3)
    assert f["sharpe"].max() <= optimize.max_sharpe(mu, cov).sharpe + 1e-6


# -------------------------------- risk ----------------------------------- #
def test_max_drawdown_known_series():
    port = pd.Series([0.10, -0.20, 0.05, -0.10])
    wealth = np.array([1.1, 0.88, 0.924, 0.8316])
    assert risk.max_drawdown(port) == pytest.approx(1 - wealth.min() / 1.1)


def test_optimiser_and_realised_sharpe_agree_without_shrinkage(inputs):
    returns, _, _ = inputs
    mu, cov = data.estimate_inputs(returns, shrinkage=False)
    p = optimize.max_sharpe(mu, cov)
    realised = risk.performance_summary(risk.portfolio_returns(returns, p.weights))
    assert realised["sharpe"] == pytest.approx(p.sharpe, rel=1e-3)
    assert realised["volatility"] == pytest.approx(p.volatility, rel=1e-3)


def test_cvar_at_least_var_and_99_at_least_95(inputs):
    returns, mu, cov = inputs
    port = risk.portfolio_returns(returns, optimize.max_sharpe(mu, cov).weights)
    v95, c95 = risk.historical_var_cvar(port, 0.95)
    v99, c99 = risk.historical_var_cvar(port, 0.99)
    assert c95 >= v95 > 0 and c99 >= v99 >= v95 and c99 >= c95


def test_risk_contributions_sum_to_one(inputs):
    _, mu, cov = inputs
    rc = risk.risk_contributions(optimize.equal_weight(mu, cov).weights, cov)
    assert rc.sum() == pytest.approx(1.0)


def test_monte_carlo_var_close_to_parametric_for_normal_data():
    rng = np.random.default_rng(0)
    mu_d, cov_d = np.array([0.0005, 0.0004]), np.array([[1e-4, 2e-5], [2e-5, 2e-4]])
    w = np.array([0.5, 0.5])
    var_mc, cvar_mc = risk.monte_carlo_var(mu_d, cov_d, w, horizon=1, n=400_000, seed=1)
    sigma = np.sqrt(w @ cov_d @ w)
    expected = -(w @ mu_d - 1.6449 * sigma)
    assert var_mc == pytest.approx(expected, rel=0.03) and cvar_mc > var_mc


# ------------------------------- plotting -------------------------------- #
def _lines_inside_axes(fig):
    """True if every plotted line lies within its axis' x-range (pandas stores dates as Periods)."""
    for ax in fig.axes:
        lo, hi = ax.get_xlim()
        if not ax.lines:
            return False
        for line in ax.lines:
            x = np.array([getattr(v, "ordinal", v) for v in line.get_xdata()], dtype=float)
            if x.min() < lo - 1 or x.max() > hi + 1:
                return False
    return True


def test_backtest_plot_draws_data_inside_every_axis(inputs):
    """Regression: the drawdown panel used to be drawn off-screen (empty chart)."""
    from portfolio_opt import plotting

    returns, _, _ = inputs
    daily, _ = walk_forward(returns, default_strategies(), 500, 63)
    assert _lines_inside_axes(plotting.plot_backtest(daily))


def test_the_off_screen_check_really_detects_the_old_bug(inputs):
    """Guard the guard: re-create the old mixed pandas/matplotlib plot and make sure it is flagged."""
    import matplotlib.pyplot as plt

    from portfolio_opt.risk import drawdown_series

    returns, _, _ = inputs
    daily, _ = walk_forward(returns, default_strategies(), 500, 63)
    fig, axes = plt.subplots(2, 1, sharex=True)
    (1 + daily).cumprod().plot(ax=axes[0])
    for col in daily.columns:
        axes[1].plot(drawdown_series(daily[col]))  # the old, broken way
    assert not _lines_inside_axes(fig)


# ------------------------------- backtest -------------------------------- #
def test_walk_forward_is_out_of_sample_only(inputs):
    returns, _, _ = inputs
    daily, turnover = walk_forward(returns, default_strategies(), train_days=500, rebalance_days=63)
    assert daily.index[0] == returns.index[500]  # nothing before the first training window ends
    assert len(daily) == len(returns) - 500
    assert not daily.isna().any().any()
    # equal weight only trades back the price drift, so it must turn over far less than the optimisers
    assert 0 < turnover["Equal Weight"] < 0.10
    assert turnover["Equal Weight"] < turnover["Max Sharpe"]


def test_walk_forward_costs_reduce_returns(inputs):
    returns, _, _ = inputs
    free, _ = walk_forward(returns, default_strategies(), 500, 63, cost_bps=0)
    costly, _ = walk_forward(returns, default_strategies(), 500, 63, cost_bps=100)
    assert (1 + costly["Max Sharpe"]).prod() <= (1 + free["Max Sharpe"]).prod()


def test_walk_forward_needs_enough_data(inputs):
    returns, _, _ = inputs
    with pytest.raises(ValueError):
        walk_forward(returns.iloc[:300], train_days=756)


# ----------------------- live-download path & CLI ------------------------ #
def test_download_prices_parses_yfinance_output_and_caches(tmp_path, monkeypatch):
    """Yahoo is unreachable in CI, so fake yfinance's modern MultiIndex output."""
    import sys
    import types

    idx = pd.bdate_range("2020-01-01", periods=5)
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["MSFT", "AAPL"]], names=["Price", "Ticker"])
    fake = pd.DataFrame(np.arange(20, dtype=float).reshape(5, 4) + 1, index=idx, columns=cols)
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append(kwargs)
        return fake

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    p1 = data.download_prices(["aapl", "msft"], "2020-01-01", "2020-02-01", cache_dir=tmp_path)
    p2 = data.download_prices(["aapl", "msft"], "2020-01-01", "2020-02-01", cache_dir=tmp_path)
    assert sorted(p1.columns) == ["AAPL", "MSFT"] and "Volume" not in p1.columns
    assert len(calls) == 1 and calls[0]["auto_adjust"] is True  # second call served from cache
    pd.testing.assert_frame_equal(p1, p2, check_freq=False)


def test_download_prices_empty_result_gives_clear_error(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda *a, **k: pd.DataFrame()))
    with pytest.raises(RuntimeError, match="No data returned"):
        data.download_prices(["ZZZZ"], "2020-01-01", "2020-02-01")


@pytest.mark.parametrize("source", ["demo", "csv"])
def test_cli_end_to_end(tmp_path, source, capsys):
    from portfolio_opt.cli import main

    out = tmp_path / "out"
    args = ["--out-dir", str(out), "--n-portfolios", "2000", "--n-jobs", "1", "--max-weight", "0.5",
            "--train-days", "500"]
    if source == "demo":
        args.append("--demo")
    else:
        csv = tmp_path / "prices.csv"
        data.demo_prices(["AAA", "BBB", "CCC", "DDD"], seed=3).to_csv(csv)
        args += ["--prices-csv", str(csv)]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "Max Sharpe" in text and "Walk-forward backtest" in text
    for name in ("efficient_frontier.png", "backtest.png", "risk_report.csv", "summary.json"):
        assert (out / name).stat().st_size > 0
    import json

    summary = json.loads((out / "summary.json").read_text())
    assert max(summary["portfolios"]["Max Sharpe"]["weights"].values()) <= 0.5 + 1e-6
