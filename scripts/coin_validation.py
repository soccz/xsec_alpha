#!/usr/bin/env python3
"""Coin SHORT v2 sequential validation (docs/prereg/coin_short_v2.md). Idempotent; run hourly/daily.

Builds one value per 6h signal window from public Bitget data and evaluates the
pre-registered looks. Writes output/coin_validation_v2.json; appends looks to
docs/prereg/coin_short_v2_looks.jsonl; writes a verdict file when a boundary is crossed.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from btc.model import newey_west_t  # noqa: E402

# Registered tests. v2 was superseded by the 2026-12-20 cutover (repaired price DB, closed-bar
# scoring, retrained model): prereg v2 section 4 splits the series at a model/feature change.
VERSIONS = {
    "v2": {"first": "2026-12-19T23:00:00Z", "superseded_from": "2026-12-20T05:00:00Z"},
    "v3": {"first": "2026-12-20T05:00:00Z", "superseded_from": None},
}
FIRST_SIGNAL = pd.Timestamp(VERSIONS["v2"]["first"])  # first anchor strictly after v2 registration (17:00:36Z)
ANCHORS = (5, 11, 17, 23)
COST = 0.0035  # 22 bp fees/slippage + 13 bp measured bid/ask spread (prereg amendment 1)
HEDGE_COST = 0.0012
LOOKS = (120, 240, 360, 480, 600)
EXCLUDE_AFTER = pd.Timedelta(hours=48)
OUT = ROOT / "output/coin_validation_v2.json"
CACHE = ROOT / "output/diagnostics/coin_validation_cache.json"
LOOKS_LOG = ROOT / "docs/prereg/coin_short_v2_looks.jsonl"
VERDICT = ROOT / "docs/prereg/coin_short_v2_verdict.json"


def use_version(version):
    """Point the module-level paths and window range at one registered test."""
    global OUT, LOOKS_LOG, VERDICT, FIRST_SIGNAL, LAST_SIGNAL
    spec = VERSIONS[version]
    OUT = ROOT / f"output/coin_validation_{version}.json"
    LOOKS_LOG = ROOT / f"docs/prereg/coin_short_{version}_looks.jsonl"
    VERDICT = ROOT / f"docs/prereg/coin_short_{version}_verdict.json"
    FIRST_SIGNAL = pd.Timestamp(spec["first"])
    LAST_SIGNAL = pd.Timestamp(spec["superseded_from"]) if spec["superseded_from"] else None


LAST_SIGNAL = None
API = "https://api.bitget.com/api/v2/mix/market"
_HEADERS = {"User-Agent": "xsec-validation/1.0"}


def _get(path, params):
    for attempt in range(4):
        try:
            resp = requests.get(f"{API}/{path}", params={**params, "productType": "USDT-FUTURES"},
                                headers=_HEADERS, timeout=(3.05, 10))
            body = resp.json()
            if resp.status_code == 200 and body.get("code") == "00000":
                time.sleep(0.12)
                return body["data"]
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 ** attempt)
    return None


def candle_open(symbol, at, granularity, cache):
    ms = int(at.timestamp() * 1000)
    key = f"c|{symbol}|{granularity}|{ms}"
    if key not in cache:
        step = 60_000 if granularity == "1m" else 3_600_000
        data = _get("history-candles", {"symbol": symbol, "granularity": granularity,
                                        "startTime": ms, "endTime": ms + step, "limit": 2})
        if data is None:
            return None  # transport failure: do not cache, retry next run
        rows = [r for r in data if int(r[0]) == ms]
        cache[key] = float(rows[0][1]) if rows else None
    return cache[key]


def funding_sum(symbol, start, end, cache):
    """Sum of settlement rates in (start, end]; None if history does not yet reach `end`."""
    key = f"f|{symbol}"
    hist = cache.get(key, {})
    if not hist or max(int(k) for k in hist) < end.timestamp() * 1000:
        data = _get("history-fund-rate", {"symbol": symbol, "pageSize": 100, "pageNo": 1})
        if data:
            hist.update({str(int(r["fundingTime"])): float(r["fundingRate"]) for r in data})
            cache[key] = hist
    if not hist or max(int(k) for k in hist) < end.timestamp() * 1000:
        return None
    lo, hi = start.timestamp() * 1000, end.timestamp() * 1000
    return float(sum(v for k, v in hist.items() if lo < int(k) <= hi))


def window(signal, cache, now):
    path = ROOT / f"output/recommendations_{signal:%Y%m%dT%H%M}.csv"
    if not path.exists():
        return {"status": "excluded", "reason": "missing_recommendations"} if now - signal > EXCLUDE_AFTER else None
    recs = pd.read_csv(path)
    recs = recs[(recs["side"] == "SHORT") & recs["bitget_symbol"].notna()]
    if len(recs) != 5:
        return {"status": "excluded", "reason": f"short_rows_{len(recs)}"}
    entry, exit_ = signal + pd.Timedelta(minutes=5), signal + pd.Timedelta(hours=6, minutes=5)
    a_in, a_out = signal + pd.Timedelta(hours=1), signal + pd.Timedelta(hours=7)
    coins, missing = [], []
    for _, row in recs.iterrows():
        sym = row["bitget_symbol"]
        p_in, p_out = candle_open(sym, entry, "1m", cache), candle_open(sym, exit_, "1m", cache)
        f = funding_sum(sym, entry, exit_, cache)
        q_in, q_out = candle_open(sym, a_in, "1H", cache), candle_open(sym, a_out, "1H", cache)
        if None in (p_in, p_out, f):
            missing.append(sym)
            continue
        coins.append({"market": row["market"], "actionable": str(row["actionable"]).lower() == "true",
                      "value": 1 - p_out / p_in - COST + f,
                      "audit_timing": None if None in (q_in, q_out) else 1 - q_out / q_in - COST})
    if missing:
        return {"status": "excluded", "reason": "data_unavailable", "symbols": missing} if now - exit_ > EXCLUDE_AFTER else None
    b_in, b_out = candle_open("BTCUSDT", entry, "1m", cache), candle_open("BTCUSDT", exit_, "1m", cache)
    b_f = funding_sum("BTCUSDT", entry, exit_, cache)
    x = float(np.mean([c["value"] for c in coins]))
    act = [c["value"] for c in coins if c["actionable"]]
    audit = [c["audit_timing"] for c in coins]
    return {"status": "valid", "x": x, "coins": coins,
            "actionable_x": float(np.mean(act)) if act else None,
            "audit_timing_x": float(np.mean(audit)) if None not in audit else None,
            "hedged_x": None if None in (b_in, b_out, b_f) else x + (b_out / b_in - 1 - HEDGE_COST - b_f)}


def evaluate(values, n):
    x = np.asarray(values[:n], dtype=float)
    t, _ = newey_west_t(x, lags=2)
    mean = float(x.mean())
    se = abs(mean / t) if np.isfinite(t) and t != 0 else float(x.std(ddof=1) / np.sqrt(n))
    upper90 = mean + 1.2816 * se
    final = n == LOOKS[-1]
    if (not final and t >= 2.5) or (final and t >= 2.0):
        verdict = "PASS"
    elif upper90 < 0.0010:
        verdict = "FUTILE"
    else:
        verdict = "INCONCLUSIVE" if final else "CONTINUE"
    return {"n": n, "mean_pct": mean * 100, "nw_t": float(t), "upper90_pct": upper90 * 100, "verdict": verdict}


def run(now=None, notify=False):
    now = pd.Timestamp.utcnow() if now is None else pd.Timestamp(now)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    state = json.loads(OUT.read_text()) if OUT.exists() else {"windows": {}}
    signal = FIRST_SIGNAL
    while signal + pd.Timedelta(hours=6, minutes=10) <= now and (LAST_SIGNAL is None or signal < LAST_SIGNAL):
        key = signal.isoformat()
        if state["windows"].get(key, {}).get("status") not in ("valid", "excluded"):
            result = window(signal, cache, now)
            if result is not None:
                state["windows"][key] = result
        signal += pd.Timedelta(hours=6)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache))
    valid = [w["x"] for _, w in sorted(state["windows"].items()) if w.get("status") == "valid"]
    done = {json.loads(line)["n"] for line in LOOKS_LOG.read_text().splitlines()} if LOOKS_LOG.exists() else set()
    for n in LOOKS:
        if len(valid) >= n and n not in done and not VERDICT.exists():
            look = {**evaluate(valid, n), "evaluated_at": now.isoformat()}
            with LOOKS_LOG.open("a") as fh:
                fh.write(json.dumps(look) + "\n")
            if look["verdict"] in ("PASS", "FUTILE", "INCONCLUSIVE"):
                VERDICT.write_text(json.dumps(look, indent=2) + "\n")
            if notify:
                from btc.notify import send
                send(f"<b>코인 SHORT v2 중간판정 n={n}</b>\n평균 {look['mean_pct']:+.2f}%/회 · t {look['nw_t']:+.2f}\n"
                     f"판정 {look['verdict']} (docs/prereg/coin_short_v2.md)")
    if LAST_SIGNAL is not None and now >= LAST_SIGNAL and not VERDICT.exists():
        # every window before the split must be final (valid or excluded), not merely attempted:
        # a window waiting for funding data would otherwise be left out of the recorded n
        expected = pd.date_range(FIRST_SIGNAL, LAST_SIGNAL, freq="6h", inclusive="left")
        done_windows = signal >= LAST_SIGNAL and all(
            state["windows"].get(t.isoformat(), {}).get("status") in ("valid", "excluded") for t in expected)
        if done_windows:
            VERDICT.write_text(json.dumps({"verdict": "SUPERSEDED", "n": len(valid), "superseded_from": LAST_SIGNAL.isoformat(),
                                           "reason": "model/feature change at the 2026-12-20 cutover (prereg v2 section 4)",
                                           "evaluated_at": now.isoformat()}, indent=2) + "\n")
    excluded = sum(1 for w in state["windows"].values() if w.get("status") == "excluded")
    state["summary"] = {"generated_at": now.isoformat(), "valid": len(valid), "excluded": excluded,
                        "running": ({**evaluate(valid, len(valid)), "verdict": "not_a_look"}
                                    if len(valid) >= 3 else None),
                        "next_look": next((n for n in LOOKS if n > len(valid)), None)}
    OUT.write_text(json.dumps(state, indent=2, default=float))
    return state["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notify", action="store_true")
    parser.add_argument("--version", choices=sorted(VERSIONS), action="append")
    args = parser.parse_args()
    for version in args.version or sorted(VERSIONS):
        use_version(version)
        print(version, json.dumps(run(notify=args.notify), indent=2, default=float))


if __name__ == "__main__":
    main()
