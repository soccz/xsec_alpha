#!/usr/bin/env python3
"""Phase 0 of docs/prereg/btc_range_v1.md.

--select        in-sample only: pick R1 vs R2 per horizon by mean interval score
--open-holdout  evaluate the pre-registered criteria on the holdout, ONCE
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from btc import data, model as m  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PREREG = ROOT / "docs/prereg/btc_range_v1.md"
SELECTION = ROOT / "output/btc/phase0_selection.json"
RESULT = ROOT / "docs/prereg/btc_range_v1_holdout_result.json"
IN_SAMPLE = ("2021-01-01", "2025-06-30 23:59")
HOLDOUT = ("2025-07-01", "2026-12-19 16:00")


def _load():
    with closing(data.connect()) as conn:
        return data.load_klines(conn), data.load_funding(conn)


def _non_overlapping(bars, h):
    """4h: every report; 24h: reports at 00 UTC only."""
    if h == 4:
        return bars
    return bars[((bars + pd.Timedelta(hours=1)).hour == 0)]


def _between(bars, span):
    t = bars + pd.Timedelta(hours=1)
    return bars[(t >= pd.Timestamp(span[0], tz="UTC")) & (t <= pd.Timestamp(span[1], tz="UTC"))]


def _range_stats(q, y, bars):
    q, y = q.loc[bars], y.loc[bars]
    ok = q.notna().all(axis=1) & y.notna()
    q, y = q[ok], y[ok]
    out = {"n": int(ok.sum()), "mean_interval_score": float(m.mean_interval_score(q, y).mean())}
    for a in m.INTERVALS:
        lo, hi = m.band(q, a)
        out[f"coverage_{int(round((1 - a) * 100))}"] = float(((y >= lo) & (y <= hi)).mean())
    return out, ok


def _trade_stats(trades):
    out = {}
    for side in ("long", "short"):
        t = trades[trades["side"] == side].sort_values("entry_time")
        if t.empty:
            out[side] = {"n": 0}
            continue
        tstat, n = m.newey_west_t(t["net"].to_numpy(), lags=6)
        half = len(t) // 2
        out[side] = {
            "n": int(n), "mean_net_pct": float(t["net"].mean() * 100), "nw_t": float(tstat),
            "first_half_mean_net_pct": float(t["net"].iloc[:half].mean() * 100),
            "second_half_mean_net_pct": float(t["net"].iloc[half:].mean() * 100),
            "target_rate": float((t["reason"] == "target").mean()),
            "stop_rate": float((t["reason"] == "stop").mean()),
            "time_rate": float((t["reason"] == "time").mean()),
            "mean_gross_pct": float(t["gross"].mean() * 100),
            "mean_funding_pct": float(t["funding"].mean() * 100),
            "worst_net_pct": float(t["net"].min() * 100),
        }
    return out


def select():
    klines, funding = _load()
    bars = m.report_bars(klines)
    ins = _between(bars, IN_SAMPLE)
    result = {"in_sample": IN_SAMPLE, "horizons": {}}
    for h in m.HORIZONS:
        nb = _non_overlapping(ins, h)
        tables = {name: m.forecast_table(klines, h, name, bars) for name in ("B0", "R1", "R2")}
        common = None
        for _, y, q in tables.values():
            ok = q.loc[nb].notna().all(axis=1) & y.loc[nb].notna()
            common = ok if common is None else common & ok
        common = nb[common.to_numpy()]  # amendment 1: compare on windows every candidate covers
        scores = {name: _range_stats(q, y, common)[0] for name, (_, y, q) in tables.items()}
        choice = min(("R1", "R2"), key=lambda k: scores[k]["mean_interval_score"])
        result["horizons"][str(h)] = {"scores": scores, "selected": choice}
    # descriptive only: the action rule has no free parameter, so in-sample trades cannot tune it
    sigma, y, q24 = m.forecast_table(klines, 24, result["horizons"]["24"]["selected"], bars)
    price = klines["close"].reindex(bars)
    levels = m.trade_levels(price, q24)
    trades = m.simulate_trades(klines, ins, levels.loc[ins], funding)
    result["in_sample_trades_descriptive"] = _trade_stats(trades)
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(result, indent=2))
    return result


def _prereg_committed():
    rel = str(PREREG.relative_to(ROOT))
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", rel], capture_output=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", rel], capture_output=True, text=True)
    head = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", rel],
                          capture_output=True, text=True).stdout.strip()
    return tracked.returncode == 0 and not dirty.stdout.strip(), head


def open_holdout():
    if RESULT.exists():
        raise SystemExit(f"Holdout already opened: {RESULT}")
    ok, prereg_commit = _prereg_committed()
    if not ok:
        raise SystemExit("Pre-registration must be committed and unmodified before opening the holdout")
    selection = json.loads(SELECTION.read_text())
    klines, funding = _load()
    bars = m.report_bars(klines)
    hold = _between(bars, HOLDOUT)
    result = {"prereg_commit": prereg_commit, "holdout": HOLDOUT, "opened_at": pd.Timestamp.utcnow().isoformat(),
              "data": {"bars": len(klines), "last_bar": str(klines.index[-1])}, "range": {}, "verdict": {}}
    q24_selected = None
    for h in m.HORIZONS:
        chosen = selection["horizons"][str(h)]["selected"]
        _, y, q = m.forecast_table(klines, h, chosen, bars)
        _, _, q0 = m.forecast_table(klines, h, "B0", bars)
        nb = _non_overlapping(hold, h)
        stats, ok_rows = _range_stats(q, y, nb)
        base, ok_base = _range_stats(q0, y, nb)
        common = nb[(ok_rows & ok_base).to_numpy()]
        loss_m = m.mean_interval_score(q.loc[common], y.loc[common])
        loss_b = m.mean_interval_score(q0.loc[common], y.loc[common])
        dm = m.diebold_mariano(loss_m.to_numpy(), loss_b.to_numpy())
        improvement = 1 - loss_m.mean() / loss_b.mean()
        sigma, _, _ = m.forecast_table(klines, h, chosen, bars)
        aci = {}
        for a in m.INTERVALS:
            lo, hi, lv, _ = m.aci_bands(sigma, y, h, a)
            sel = nb[(lo.loc[nb].notna() & y.loc[nb].notna()).to_numpy()]
            aci[f"coverage_{int(round((1 - a) * 100))}"] = float(((y.loc[sel] >= lo.loc[sel]) & (y.loc[sel] <= hi.loc[sel])).mean())
        cov_ok = (0.76 <= stats["coverage_80"] <= 0.84) and (0.46 <= stats["coverage_50"] <= 0.54)
        skill_ok = improvement >= 0.05 and dm["p"] < 0.05 and dm["t"] < 0
        result["range"][str(h)] = {"model": chosen, "stats": stats, "baseline_B0": base,
                                   "interval_score_improvement": float(improvement), "dm": dm,
                                   "aci_variant_descriptive": aci, "coverage_pass": cov_ok, "skill_pass": skill_ok}
        result["verdict"][f"range_{h}h"] = ("shown" if cov_ok and skill_ok else
                                            "shown_calibrating" if skill_ok else "baseline_B0")
        if h == 24:
            q24_selected = q
    price = klines["close"].reindex(bars)
    levels = m.trade_levels(price, q24_selected)
    trades = m.simulate_trades(klines, hold, levels.loc[hold], funding)
    stats = _trade_stats(trades)
    result["trades"] = stats
    for side in ("long", "short"):
        s = stats[side]
        passed = (s.get("n", 0) >= 50 and s["mean_net_pct"] > 0 and s["nw_t"] >= 2.3
                  and s["first_half_mean_net_pct"] > 0 and s["second_half_mean_net_pct"] > 0)
        result["verdict"][f"action_{side}"] = "shown" if passed else "not_shown"
    daily = _non_overlapping(hold, 24)
    dwell = m.dwell_difference(klines, daily)
    t, n = m.newey_west_t(dwell.to_numpy())
    result["volume_profile_dwell"] = {"n": int(n), "mean_difference": float(np.nanmean(dwell)), "nw_t": float(t)}
    result["verdict"]["volume_profile_zone"] = "used" if (np.nanmean(dwell) > 0 and t > 2) else "not_used"
    trades.to_csv(ROOT / "output/btc/holdout_trades.csv", index=False)
    RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--select", action="store_true")
    group.add_argument("--open-holdout", action="store_true")
    args = parser.parse_args()
    out = select() if args.select else open_holdout()
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
