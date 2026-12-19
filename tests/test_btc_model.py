import numpy as np
import pandas as pd
import pytest

from btc import model as m


def _bars(prices_high_low_close, start="2026-01-01 00:00"):
    idx = pd.date_range(start, periods=len(prices_high_low_close), freq="h", tz="UTC")
    h, l, c = zip(*prices_high_low_close)
    return pd.DataFrame({"open": c, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx)


def _random_walk(n=40_000, seed=1, vol=0.004):
    rng = np.random.default_rng(seed)
    # volatility regimes so the forecast has something to learn
    regime = np.repeat(rng.choice([0.5, 1.0, 2.0], size=n // 500 + 1), 500)[:n]
    r = rng.standard_t(5, size=n) * vol * regime / np.sqrt(5 / 3)
    close = 30_000 * np.exp(np.cumsum(r))
    idx = pd.date_range("2020-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999, "close": close,
                         "volume": 1.0}, index=idx)


def test_interval_score_matches_definition():
    lo, hi, y = pd.Series([0.0]), pd.Series([1.0]), pd.Series([1.5])
    assert m.interval_score(lo, hi, y, 0.2).iloc[0] == pytest.approx(1.0 + (2 / 0.2) * 0.5)
    assert m.interval_score(lo, hi, pd.Series([0.5]), 0.2).iloc[0] == pytest.approx(1.0)


def test_newey_west_reduces_to_plain_t_without_lags():
    x = np.random.default_rng(0).normal(0.1, 1, 2000)
    t, n = m.newey_west_t(x, lags=0)
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert n == 2000 and t == pytest.approx(plain)


def test_fhs_quantiles_do_not_look_ahead():
    k = _random_walk(n=20_000)
    bars = m.report_bars(k)
    sigma, y, q = m.forecast_table(k, 24, "R1", bars)
    cut = bars[-200]
    y2 = y.copy()
    y2.loc[y2.index > cut - pd.Timedelta(hours=24)] = 9.0  # outcomes not yet known at `cut`
    q2 = m.fhs_quantiles(sigma, y2, 24)
    pd.testing.assert_series_equal(q.loc[:cut, 0.9], q2.loc[:cut, 0.9])


def test_har_uses_only_closed_targets():
    k = _random_walk(n=20_000)
    bars = m.report_bars(k)
    r = m.log_returns(k)
    s1 = m.sigma_har(r, 24, bars)
    k2 = k.copy()
    k2.iloc[-500:, k2.columns.get_loc("close")] *= 1.5  # shock in the last ~20 days
    s2 = m.sigma_har(m.log_returns(k2), 24, bars)
    month = bars[-1].floor("D").replace(day=1)
    early = bars[bars < month - pd.Timedelta(days=40)]
    pd.testing.assert_series_equal(s1.loc[early], s2.loc[early])


def test_fhs_is_calibrated_on_a_random_walk():
    k = _random_walk()
    bars = m.report_bars(k)
    _, y, q = m.forecast_table(k, 4, "R1", bars)
    ok = q.notna().all(axis=1) & y.notna()
    lo, hi = m.band(q[ok], 0.2)
    cover = ((y[ok] >= lo) & (y[ok] <= hi)).mean()
    assert 0.77 <= cover <= 0.83


def test_aci_widens_after_misses():
    idx = pd.date_range("2020-01-01", periods=6000, freq="4h", tz="UTC")
    sigma = pd.Series(1.0, index=idx)
    rng = np.random.default_rng(3)
    y = pd.Series(rng.normal(0, 1, len(idx)), index=idx)
    y.iloc[4000:] *= 3  # regime change the static quantiles miss
    lo, hi, level, _ = m.aci_bands(sigma, y, 4, 0.2)
    assert level.iloc[-1] < level.iloc[3990]          # lower miscoverage level = wider band
    late = slice(5000, None)
    cover = ((y.iloc[late] >= lo.iloc[late]) & (y.iloc[late] <= hi.iloc[late])).mean()
    assert cover > 0.70


def _levels(bars, P=100.0, L=99.0, U=101.0, C=100.0, SL=98.0, SS=102.0):
    return pd.DataFrame({"P": P, "L": L, "U": U, "C": C, "S_long": SL, "S_short": SS}, index=bars)


def _flat(n=30):
    return [(100.2, 99.8, 100.0)] * n


def test_long_stop_on_entry_bar_beats_target():
    rows = _flat()
    rows[4] = (100.5, 97.0, 99.5)      # first bar after report (report bar = index 3): entry and stop together
    k = _bars(rows)
    bars = k.index[[3]]
    trades = m.simulate_trades(k, bars, _levels(bars), pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
    t = trades[trades.side == "long"].iloc[0]
    assert t.reason == "stop" and t.exit == 98.0


def test_target_ignored_on_entry_bar_and_both_touch_counts_as_stop():
    rows = _flat()
    rows[4] = (100.5, 98.9, 99.5)       # entry at 99, target touch ignored on entry bar
    rows[5] = (100.5, 97.5, 99.0)       # touches target and stop -> stop
    k = _bars(rows)
    bars = k.index[[3]]
    trades = m.simulate_trades(k, bars, _levels(bars), pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
    t = trades[trades.side == "long"].iloc[0]
    assert t.reason == "stop"


def test_long_target_and_funding_sign():
    rows = _flat()
    rows[4] = (99.6, 98.9, 99.2)        # entry at 99
    rows[6] = (100.3, 99.4, 100.1)      # target 100
    k = _bars(rows)
    bars = k.index[[3]]
    funding = pd.Series([0.001], index=pd.DatetimeIndex([k.index[5]]))
    trades = m.simulate_trades(k, bars, _levels(bars), funding)
    long = trades[trades.side == "long"].iloc[0]
    assert long.reason == "target"
    assert long.net == pytest.approx(100 / 99 - 1 - m.COST - 0.001)
    assert (trades.side == "short").sum() == 0   # high never reached 101


def test_no_entry_after_entry_window():
    rows = _flat()
    rows[9] = (100.2, 98.5, 99.0)       # touches L only after the 4-bar entry window
    k = _bars(rows)
    bars = k.index[[3]]
    trades = m.simulate_trades(k, bars, _levels(bars), pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
    assert trades.empty


def test_value_area_contains_point_of_control():
    high = np.array([101, 101, 101, 105.0])
    low = np.array([99, 99, 99, 104.0])
    close = np.array([100, 100, 100, 104.5])
    vol = np.array([10, 10, 10, 1.0])
    lo, hi = m.value_area(high, low, close, vol, 100.0)
    assert lo <= 100.0 <= hi and hi < 104
