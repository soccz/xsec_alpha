#!/usr/bin/env python3
"""Coin SHORT basket performance at the venue the user trades (Bitget), incl. funding and a BTC hedge.

Read-only over the forecast-audit ledger (Bitget entry/exit quotes, T+1h -> T+7h) and the
research funding DB. Writes output/coin_venue_performance.json.

Per evaluated 6h window:
  short_net      mean over the 5 selected coins of the quoted short return after 22 bp
  short_funded   short_net + funding received by shorts (sum of settlement rates in the window)
  hedged         short_funded + long BTCUSDT over the same window (mid return - 12 bp - BTC funding)
  actionable_*   the same over the rows the live report marked actionable (if any)
Funding is only available where the funding DB covers the window; such windows are counted separately.
"""
import argparse
from contextlib import closing
import glob
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from btc.model import newey_west_t  # noqa: E402

LEDGER = ROOT / "output/forecast_audit/ledger.sqlite"
FUNDING = ROOT / "output/research/bitget_funding/funding.sqlite"
OUT = ROOT / "output/coin_venue_performance.json"
HEDGE_COST = 0.0012


def _ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)


def _payloads(conn, table):
    return {k: json.loads(p) for k, p in conn.execute(f"SELECT key, payload FROM {table}")}


def _actionable(signal_at):
    stamp = pd.Timestamp(signal_at).strftime("%Y%m%dT%H%M")
    path = ROOT / f"output/recommendations_{stamp}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return set(frame.loc[frame["actionable"].astype(str).str.lower() == "true", "market"])


def _funding_sum(fund, symbol, start, end):
    s = fund.get(symbol)
    if s is None or s.empty:
        return None
    if s.index[-1] < end:  # DB does not yet cover the whole window
        return None
    return float(s[(s.index > start) & (s.index <= end)].sum())


def windows():
    with closing(_ro(LEDGER)) as conn:
        intents, outcomes = _payloads(conn, "venue_intents"), _payloads(conn, "venue_outcomes")
    fund = {}
    if FUNDING.exists():
        with closing(_ro(FUNDING)) as fconn:
            frame = pd.read_sql("SELECT symbol, funding_time, funding_rate FROM funding", fconn)
        frame["at"] = pd.to_datetime(frame["funding_time"], unit="ms", utc=True)
        fund = {sym: g.set_index("at")["funding_rate"].sort_index() for sym, g in frame.groupby("symbol")}
    rows = []
    for key, out in sorted(outcomes.items()):
        if out.get("status") != "evaluated":
            continue
        intent = intents.get(out["signal_at"]) or intents.get(key)
        if not intent or not intent.get("selection_comparable"):
            continue
        per = {r["market"]: r for r in out["rows"]}
        selected = intent["selected"]
        if any(m not in per for m in selected) or "KRW-BTC" not in per:
            continue
        start, end = pd.Timestamp(intent["entry_at"]), pd.Timestamp(intent["exit_at"])
        net = {m: per[m]["quoted_short_cost_proxy"] for m in selected}
        funds = {m: _funding_sum(fund, intent["symbols"].get(m), start, end) for m in selected}
        btc_f = _funding_sum(fund, "BTCUSDT", start, end)
        funded_ok = all(v is not None for v in funds.values()) and btc_f is not None
        short_net = float(np.mean(list(net.values())))
        short_funded = float(np.mean([net[m] + funds[m] for m in selected])) if funded_ok else None
        btc_leg = per["KRW-BTC"]["mid_return"] - HEDGE_COST - (btc_f or 0.0)
        act = _actionable(out["signal_at"])
        act_sel = [m for m in selected if act is not None and m in act]
        rows.append({
            "signal_at": out["signal_at"], "short_net": short_net, "short_funded": short_funded,
            "hedged": None if short_funded is None else short_funded + btc_leg,
            "btc_mid_return": per["KRW-BTC"]["mid_return"],
            "actionable_n": len(act_sel),
            "actionable_short_net": float(np.mean([net[m] for m in act_sel])) if act_sel else None,
            "actionable_short_funded": (float(np.mean([net[m] + funds[m] for m in act_sel]))
                                        if act_sel and funded_ok else None),
        })
    return pd.DataFrame(rows)


def summarize(frame, column, lags=2):
    x = frame[column].dropna()
    if x.empty:
        return {"n": 0}
    t, n = newey_west_t(x.to_numpy(), lags=lags)
    return {"n": int(n), "mean_pct": float(x.mean() * 100), "nw_t": float(t),
            "positive_share": float((x > 0).mean()), "sd_pct": float(x.std() * 100)}


def report(frame):
    cols = ("short_net", "short_funded", "hedged", "actionable_short_net", "actionable_short_funded")
    out = {"windows": int(len(frame)), "first": frame["signal_at"].min(), "last": frame["signal_at"].max(),
           "all": {c: summarize(frame, c) for c in cols}}
    month = pd.to_datetime(frame["signal_at"]).dt.strftime("%Y-%m")
    out["by_month"] = {m: {c: summarize(g, c) for c in ("short_net", "short_funded", "hedged")}
                       for m, g in frame.groupby(month)}
    recent = frame[pd.to_datetime(frame["signal_at"]) >= pd.to_datetime(frame["signal_at"]).max() - pd.Timedelta(days=30)]
    out["last_30d"] = {c: summarize(recent, c) for c in cols}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true")
    args = parser.parse_args()
    frame = windows()
    result = {"generated_at": pd.Timestamp.utcnow().isoformat(), "hedge_cost": HEDGE_COST,
              "venue_cost_bps": 22, **report(frame)}
    OUT.write_text(json.dumps(result, indent=2, default=str))
    if args.print:
        print(json.dumps({k: result[k] for k in ("windows", "first", "last", "all", "last_30d")}, indent=2, default=str))


if __name__ == "__main__":
    main()
