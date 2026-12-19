"""Range forecasts, zone/action simulation and scoring (docs/prereg/btc_range_v1.md).

Conventions
- Hourly series are indexed by bar *open* time; a bar opened at b closes at b+1h.
- A report at time T (UTC hour % 4 == 0) sees bars up to the one opened at T-1h.
- Forecasts are for the log return from P_T (close of bar T-1h) to the close of
  bar T+h-1h, for h in HORIZONS.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
HORIZONS = (4, 24)
STEP_H = 4
EWMA_LAMBDA = 0.97
B0_WINDOW = 720
HAR_WINDOWS = (24, 168, 720)
FHS_WINDOW_H = 17_520
FHS_MIN_H = 8_760
ACI_GAMMA = 0.005
COST = 0.0015
ENTRY_BARS = 4
HOLD_BARS = 24
INTERVALS = (0.5, 0.2)  # nominal miscoverage alpha of the central 50% and 80% bands
_EPS = 1e-12


def log_returns(klines):
    return np.log(klines["close"]).diff()


def report_bars(klines, start=None, end=None):
    """Open times b of the last complete bar for each report T = b + 1h."""
    bars = klines.index[((klines.index + pd.Timedelta(hours=1)).hour % STEP_H) == 0]
    if start is not None:
        bars = bars[bars + pd.Timedelta(hours=1) >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        bars = bars[bars + pd.Timedelta(hours=1) <= pd.Timestamp(end, tz="UTC")]
    return bars


def forward_log_return(klines, h):
    """At bar b: log(close[b+h]) - log(close[b]) (NaN where the future is not stored yet)."""
    logc = np.log(klines["close"])
    return logc.shift(-h) - logc


def sigma_b0(r, h):
    return r.rolling(B0_WINDOW, min_periods=B0_WINDOW).std() * np.sqrt(h)


def sigma_ewma(r, h, lam=EWMA_LAMBDA):
    var1 = (r ** 2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var1 * h)


def _har_frame(r, h):
    r2 = r ** 2
    d, w, m = HAR_WINDOWS
    x = pd.DataFrame({
        "rv_d": np.log(r2.rolling(d).sum() + _EPS),
        "rv_w": np.log(r2.rolling(w).sum() * d / w + _EPS),
        "rv_m": np.log(r2.rolling(m).sum() * d / m + _EPS),
    })
    y = np.log(r2.rolling(h).sum().shift(-h) + _EPS)
    return x, y


def sigma_har(r, h, bars):
    """HAR-RV sigma at report bars; refit on expanding history at each month start."""
    x, y = _har_frame(r, h)
    out = pd.Series(np.nan, index=bars)
    months = pd.date_range(bars[0].floor("D").replace(day=1), bars[-1] + pd.offsets.MonthBegin(1), freq="MS")
    train_x, train_y = x.loc[bars], y.loc[bars]
    for start, stop in zip(months[:-1], months[1:]):
        target = bars[(bars >= start) & (bars < stop)]
        if len(target) == 0:
            continue
        known = (bars + pd.Timedelta(hours=h)) < start  # target window closed before the fit date
        fx, fy = train_x[known], train_y[known]
        ok = fx.notna().all(axis=1) & fy.notna()
        if ok.sum() < 500:
            continue
        design = np.column_stack([np.ones(ok.sum()), fx[ok].to_numpy()])
        beta, *_ = np.linalg.lstsq(design, fy[ok].to_numpy(), rcond=None)
        resid = fy[ok].to_numpy() - design @ beta
        s2 = resid.var(ddof=design.shape[1])
        px = x.loc[target]
        pred = beta[0] + px.to_numpy() @ beta[1:]
        out.loc[target] = np.sqrt(np.exp(pred + 0.5 * s2))
    return out


def sigma_at(r, h, bars, model):
    if model == "B0":
        return sigma_b0(r, h).reindex(bars)
    if model == "R1":
        return sigma_ewma(r, h).reindex(bars)
    if model == "R2":
        return sigma_har(r, h, bars)
    raise ValueError(model)


def _lag_steps(h):
    return h // STEP_H


def fhs_quantiles(sigma, realized, h, levels=LEVELS):
    """Empirical quantiles of standardized realized returns, using only outcomes known at T."""
    z = (realized / sigma).replace([np.inf, -np.inf], np.nan)
    window, minimum = FHS_WINDOW_H // STEP_H, FHS_MIN_H // STEP_H
    known = z.shift(_lag_steps(h))
    zq = pd.DataFrame({lv: known.rolling(window, min_periods=minimum).quantile(lv) for lv in levels})
    return zq.mul(sigma, axis=0)


def gaussian_quantiles(sigma, levels=LEVELS):
    return pd.DataFrame({lv: sigma * norm.ppf(lv) for lv in levels})


def interval_score(lo, hi, y, alpha):
    width = hi - lo
    below = (lo - y).clip(lower=0) * (2 / alpha)
    above = (y - hi).clip(lower=0) * (2 / alpha)
    return width + below + above


def band(q, alpha):
    return q[alpha / 2], q[1 - alpha / 2]


def mean_interval_score(q, y):
    scores = [interval_score(*band(q, a), y, a) for a in INTERVALS]
    return sum(scores) / len(scores)


def aci_bands(sigma, realized, h, alpha, gamma=ACI_GAMMA, alpha0=None, method="fhs"):
    """Adaptive conformal (Gibbs & Candes 2021) on the quantile level; delayed updates.

    method "fhs": empirical quantiles of past standardized outcomes; "gauss": normal quantiles (B0).
    """
    z = (realized / sigma).replace([np.inf, -np.inf], np.nan).to_numpy()
    sig = sigma.to_numpy()
    y = realized.to_numpy()
    lag = _lag_steps(h)
    window, minimum = FHS_WINDOW_H // STEP_H, FHS_MIN_H // STEP_H
    n = len(z)
    lo, hi, levels = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    a = alpha if alpha0 is None else alpha0
    for i in range(n):
        j = i - lag  # forecast whose outcome closes exactly at this report
        if j >= 0 and np.isfinite(lo[j]) and np.isfinite(y[j]):
            err = float(y[j] < lo[j] or y[j] > hi[j])
            a = a + gamma * (alpha - err)
        if not np.isfinite(sig[i]):
            continue
        level = float(np.clip(a, 0.002, 0.998))
        if method == "gauss":
            lo[i], hi[i] = norm.ppf([level / 2, 1 - level / 2]) * sig[i]
        else:
            hist = z[max(0, i - lag - window + 1): i - lag + 1] if i - lag >= 0 else z[:0]
            hist = hist[np.isfinite(hist)]
            if len(hist) < minimum:
                continue
            lo[i], hi[i] = np.quantile(hist, [level / 2, 1 - level / 2]) * sig[i]
        levels[i] = level
    idx = sigma.index
    return pd.Series(lo, idx), pd.Series(hi, idx), pd.Series(levels, idx), a


def newey_west_t(x, lags=6):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan, n
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    if var <= 0:
        return np.nan, n
    return x.mean() / np.sqrt(var / n), n


def diebold_mariano(loss_a, loss_b, lags=6):
    """Negative t means model a has lower loss. Two-sided normal p-value."""
    t, n = newey_west_t(np.asarray(loss_a) - np.asarray(loss_b), lags)
    p = 2 * norm.sf(abs(t)) if np.isfinite(t) else np.nan
    return {"t": t, "p": p, "n": n}


def _funding_cum(funding):
    times = funding.index.asi8
    return times, np.concatenate([[0.0], np.cumsum(funding.to_numpy())])


def _funding_between(times, cum, start_ns, end_ns):
    """Sum of funding rates with start < time <= end."""
    i = np.searchsorted(times, start_ns, side="right")
    j = np.searchsorted(times, end_ns, side="right")
    return cum[j] - cum[i]


def simulate_trades(klines, bars, levels, funding, cost=COST):
    """Zone-fade rule of prereg §5 with conservative fills. levels: DataFrame at report bars with
    columns P, L, U, C, S_long, S_short (prices)."""
    idx = klines.index
    pos = idx.get_indexer(bars)
    high, low, close = (klines[c].to_numpy() for c in ("high", "low", "close"))
    opens_ns = idx.asi8
    hour = np.int64(3_600_000_000_000)
    ftimes, fcum = _funding_cum(funding)
    rows = []
    for k, b in enumerate(bars):
        first = pos[k] + 1  # first bar after the report
        last = first + HOLD_BARS - 1
        if pos[k] < 0 or last >= len(idx):
            continue
        lv = levels.iloc[k]
        if not np.all(np.isfinite(lv[["L", "U", "C", "S_long", "S_short"]].to_numpy(dtype=float))):
            continue
        for side in ("long", "short"):
            entry_px = lv["L"] if side == "long" else lv["U"]
            stop = lv["S_long"] if side == "long" else lv["S_short"]
            target = lv["C"]
            entry = None
            for e in range(first, first + ENTRY_BARS):
                if (side == "long" and low[e] <= entry_px) or (side == "short" and high[e] >= entry_px):
                    entry = e
                    break
            if entry is None:
                continue
            exit_px, reason, exit_bar = None, None, last
            for j in range(entry, last + 1):
                stop_hit = low[j] <= stop if side == "long" else high[j] >= stop
                target_hit = high[j] >= target if side == "long" else low[j] <= target
                if stop_hit:
                    exit_px, reason, exit_bar = stop, "stop", j
                    break
                if j > entry and target_hit:
                    exit_px, reason, exit_bar = target, "target", j
                    break
            if exit_px is None:
                exit_px, reason = close[last], "time"
            gross = (exit_px / entry_px - 1) if side == "long" else (1 - exit_px / entry_px)
            fund = _funding_between(ftimes, fcum, opens_ns[entry], opens_ns[exit_bar] + hour)
            net = gross - cost - fund if side == "long" else gross - cost + fund
            rows.append({"report": b + pd.Timedelta(hours=1), "side": side, "entry_time": idx[entry],
                         "exit_time": idx[exit_bar] + pd.Timedelta(hours=1), "reason": reason,
                         "entry": entry_px, "exit": exit_px, "gross": gross, "funding": fund, "net": net})
    return pd.DataFrame(rows)


def value_area(high, low, close, volume, ref_price, share=0.70, bin_frac=0.001):
    typical = (high + low + close) / 3
    width = ref_price * bin_frac
    edges_lo = np.floor(typical.min() / width) * width
    bins = np.floor((typical - edges_lo) / width).astype(int)
    hist = np.bincount(bins, weights=volume)
    if hist.sum() <= 0:
        return np.nan, np.nan
    poc = int(np.argmax(hist))
    lo_i = hi_i = poc
    acc, total = hist[poc], hist.sum()
    while acc < share * total:
        left = hist[lo_i - 1] if lo_i > 0 else -1
        right = hist[hi_i + 1] if hi_i < len(hist) - 1 else -1
        if left < 0 and right < 0:
            break
        if right >= left:
            hi_i += 1
            acc += hist[hi_i]
        else:
            lo_i -= 1
            acc += hist[lo_i]
    return edges_lo + lo_i * width, edges_lo + (hi_i + 1) * width


def dwell_difference(klines, bars, lookback=168, horizon=HOLD_BARS):
    """Per report: share of next-24h closes inside the value area minus inside an equal-width
    band centred on the report price."""
    idx = klines.index
    pos = idx.get_indexer(bars)
    h, l, c, v = (klines[k].to_numpy() for k in ("high", "low", "close", "volume"))
    out = []
    for k, b in enumerate(bars):
        p = pos[k]
        if p < lookback or p + horizon >= len(idx):
            out.append(np.nan)
            continue
        sl = slice(p - lookback + 1, p + 1)
        lo, hi = value_area(h[sl], l[sl], c[sl], v[sl], c[p])
        if not np.isfinite(lo):
            out.append(np.nan)
            continue
        half = (hi - lo) / 2
        future = c[p + 1: p + 1 + horizon]
        va = np.mean((future >= lo) & (future <= hi))
        centred = np.mean((future >= c[p] - half) & (future <= c[p] + half))
        out.append(va - centred)
    return pd.Series(out, index=bars)


def forecast_table(klines, h, model, bars):
    """sigma, realized and level quantiles (log-return space) at report bars."""
    r = log_returns(klines)
    sigma = sigma_at(r, h, bars, model)
    realized = forward_log_return(klines, h).reindex(bars)
    q = gaussian_quantiles(sigma) if model == "B0" else fhs_quantiles(sigma, realized, h)
    return sigma, realized, q


def live_bands(klines, model, h):
    """Bands for the newest report, with ACI replayed over the whole stored history.

    ACI only ever uses outcomes that closed before each report, so replaying it is the
    same online procedure; replaying instead of persisting state keeps it deterministic.
    Returns log-return offsets for the last report bar plus the history used for grading.
    """
    bars = report_bars(klines)
    r = log_returns(klines)
    sigma = sigma_at(r, h, bars, model)
    realized = forward_log_return(klines, h).reindex(bars)
    method = "gauss" if model == "B0" else "fhs"
    out = {"sigma": float(sigma.iloc[-1]), "bar": bars[-1]}
    for a in INTERVALS:
        lo, hi, level, _ = aci_bands(sigma, realized, h, a, method=method)
        key = int(round((1 - a) * 100))
        out[f"lo{key}"], out[f"hi{key}"], out[f"level{key}"] = float(lo.iloc[-1]), float(hi.iloc[-1]), float(level.iloc[-1])
    if method == "gauss":
        out["median"] = 0.0
    else:
        out["median"] = float(fhs_quantiles(sigma, realized, h, levels=(0.5,))[0.5].iloc[-1])
    return out


def trade_levels(price, q24):
    """Prices of the zone/action rule from 24h log-return quantiles."""
    return pd.DataFrame({
        "P": price,
        "L": price * np.exp(q24[0.25]), "U": price * np.exp(q24[0.75]),
        "C": price * np.exp(q24[0.50]),
        "S_long": price * np.exp(q24[0.10]), "S_short": price * np.exp(q24[0.90]),
    })
