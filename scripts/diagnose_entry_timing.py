#!/usr/bin/env python3
"""Where does the SHORT basket's result come from: entry timing or venue?

For every evaluated forecast-audit window, rebuild the selected 5-coin short basket on Bitget
from public historical candles under two timings:
  message  entry T+5min (when the Telegram report arrives), exit T+6h+5min  (1m candles)
  audit    entry T+1h, exit T+7h (1H candle opens; the audit's quoted window)
Both net of the audit's 22 bp. Read-only; writes output/diagnostics/entry_timing.json.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from btc.model import newey_west_t  # noqa: E402

LEDGER = ROOT / "output/forecast_audit/ledger.sqlite"
OUT = ROOT / "output/diagnostics/entry_timing.json"
CACHE = ROOT / "output/diagnostics/bitget_candle_cache.json"
API = "https://api.bitget.com/api/v2/mix/market/history-candles"
COST = 0.0022
_HEADERS = {"User-Agent": "xsec-diagnostics/1.0"}


def _ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)


def _candle_open(symbol, at, granularity, cache):
    """Open price of the candle starting at `at` (UTC Timestamp)."""
    key = f"{symbol}|{granularity}|{int(at.timestamp() * 1000)}"
    if key in cache:
        return cache[key]
    ms = int(at.timestamp() * 1000)
    step = 60_000 if granularity == "1m" else 3_600_000
    for attempt in range(4):
        try:
            resp = requests.get(API, params={"symbol": symbol, "productType": "USDT-FUTURES",
                                             "granularity": granularity, "startTime": ms,
                                             "endTime": ms + step, "limit": 2},
                                headers=_HEADERS, timeout=(3.05, 10))
            body = resp.json()
            if resp.status_code == 200 and body.get("code") == "00000":
                rows = [r for r in body["data"] if int(r[0]) == ms]
                cache[key] = float(rows[0][1]) if rows else None
                time.sleep(0.12)
                return cache[key]
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 ** attempt)
    return None


def main():
    with closing(_ro(LEDGER)) as conn:
        intents = {k: json.loads(p) for k, p in conn.execute("SELECT key, payload FROM venue_intents")}
        outcomes = {k: json.loads(p) for k, p in conn.execute("SELECT key, payload FROM venue_outcomes")}
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rows = []
    for key, out in sorted(outcomes.items()):
        if out.get("status") != "evaluated":
            continue
        intent = intents.get(out["signal_at"])
        if not intent or not intent.get("selection_comparable"):
            continue
        per = {r["market"]: r for r in out["rows"]}
        signal = pd.Timestamp(out["signal_at"])
        legs = {"message": [], "audit": [], "audit_quotes": []}
        for market in intent["selected"]:
            sym = intent["symbols"].get(market)
            if sym is None or market not in per:
                break
            m_in = _candle_open(sym, signal + pd.Timedelta(minutes=5), "1m", cache)
            m_out = _candle_open(sym, signal + pd.Timedelta(hours=6, minutes=5), "1m", cache)
            a_in = _candle_open(sym, signal + pd.Timedelta(hours=1), "1H", cache)
            a_out = _candle_open(sym, signal + pd.Timedelta(hours=7), "1H", cache)
            if None in (m_in, m_out, a_in, a_out):
                break
            legs["message"].append(1 - m_out / m_in - COST)
            legs["audit"].append(1 - a_out / a_in - COST)
            legs["audit_quotes"].append(per[market]["quoted_short_cost_proxy"])
        else:
            rows.append({"signal_at": out["signal_at"], **{k: float(np.mean(v)) for k, v in legs.items()}})
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    frame = pd.DataFrame(rows)

    def stats(x):
        t, n = newey_west_t(x.to_numpy(), lags=2)
        return {"n": int(n), "mean_pct": float(x.mean() * 100), "nw_t": float(t), "positive_share": float((x > 0).mean())}

    recent = frame[pd.to_datetime(frame["signal_at"]) >= pd.to_datetime(frame["signal_at"]).max() - pd.Timedelta(days=30)]
    result = {"generated_at": pd.Timestamp.utcnow().isoformat(), "cost_bps": 22,
              "all": {c: stats(frame[c]) for c in ("message", "audit", "audit_quotes")},
              "last_30d": {c: stats(recent[c]) for c in ("message", "audit", "audit_quotes")},
              "audit_candle_vs_quote_corr": float(frame["audit"].corr(frame["audit_quotes"]))}
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
