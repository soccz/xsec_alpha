"""Complete-bar BTCUSDT data from public endpoints into a private SQLite file.

Only *closed* candles are stored (close_time < fetch time), so a bar is never
saved half-formed. Writes are upserts keyed by open time, so re-fetching the
tail repairs anything a previous run could not finish.
"""
from contextlib import closing
from pathlib import Path
import sqlite3
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "output" / "btc" / "market.sqlite"
SYMBOL = "BTCUSDT"
FAPI = "https://fapi.binance.com"
BITGET = "https://api.bitget.com"
HISTORY_START = pd.Timestamp("2020-01-01", tz="UTC")
HOUR_MS = 3_600_000
_HEADERS = {"User-Agent": "xsec-btc-report/1.0"}


def connect(path=DB_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS klines(
        open_time INTEGER PRIMARY KEY, open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
        close REAL NOT NULL, volume REAL NOT NULL, quote_volume REAL, trades INTEGER,
        taker_buy_base REAL, taker_buy_quote REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS funding(
        funding_time INTEGER PRIMARY KEY, rate REAL NOT NULL)""")
    return conn


def _get(url, params, attempts=4):
    for attempt in range(attempts):
        try:
            resp = requests.get(url, params=params, headers=_HEADERS, timeout=(3.05, 15))
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code not in (418, 429) and resp.status_code < 500:
                resp.raise_for_status()
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{url} did not answer after {attempts} attempts")


def _last(conn, table, column):
    row = conn.execute(f"SELECT MAX({column}) FROM {table}").fetchone()
    return row[0]


def update_klines(conn, now_ms=None, overlap_bars=3):
    """Append closed 1h candles; re-fetch the last few to repair any earlier gap."""
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    last = _last(conn, "klines", "open_time")
    start = int(HISTORY_START.timestamp() * 1000) if last is None else last - overlap_bars * HOUR_MS
    added = 0
    while start < now_ms:
        batch = _get(f"{FAPI}/fapi/v1/klines",
                     {"symbol": SYMBOL, "interval": "1h", "startTime": start, "limit": 1500})
        if not batch:
            break
        closed = [k for k in batch if int(k[6]) < now_ms]
        conn.executemany(
            "INSERT OR REPLACE INTO klines VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]),
              float(k[7]), int(k[8]), float(k[9]), float(k[10])) for k in closed])
        conn.commit()
        added += len(closed)
        if len(batch) < 1500 or len(closed) < len(batch):
            break
        start = int(batch[-1][0]) + HOUR_MS
        time.sleep(0.25)
    return added


def update_funding(conn, now_ms=None):
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    last = _last(conn, "funding", "funding_time")
    start = int(HISTORY_START.timestamp() * 1000) if last is None else last + 1
    added = 0
    while start < now_ms:
        batch = _get(f"{FAPI}/fapi/v1/fundingRate", {"symbol": SYMBOL, "startTime": start, "limit": 1000})
        if not batch:
            break
        conn.executemany("INSERT OR REPLACE INTO funding VALUES (?,?)",
                         [(int(r["fundingTime"]), float(r["fundingRate"])) for r in batch])
        conn.commit()
        added += len(batch)
        if len(batch) < 1000:
            break
        start = int(batch[-1]["fundingTime"]) + 1
        time.sleep(0.25)
    return added


def load_klines(conn):
    frame = pd.read_sql("SELECT * FROM klines ORDER BY open_time", conn)
    frame.index = pd.to_datetime(frame.pop("open_time"), unit="ms", utc=True)
    return frame


def load_funding(conn):
    frame = pd.read_sql("SELECT * FROM funding ORDER BY funding_time", conn)
    return pd.Series(frame["rate"].to_numpy(), index=pd.to_datetime(frame["funding_time"], unit="ms", utc=True),
                     name="funding")


def check_continuity(klines):
    """Missing hours in the stored history (exchange outages are real; report, never fill)."""
    full = pd.date_range(klines.index[0], klines.index[-1], freq="h")
    return full.difference(klines.index)


def bitget_snapshot():
    """Live Bitget BTCUSDT perpetual price and current funding rate (the venue the user trades)."""
    ticker = _get(f"{BITGET}/api/v2/mix/market/ticker", {"symbol": SYMBOL, "productType": "USDT-FUTURES"})
    row = ticker["data"][0]
    out = {"last": float(row["lastPr"]), "bid": float(row["bidPr"]), "ask": float(row["askPr"]),
           "ts": pd.Timestamp(int(row["ts"]), unit="ms", tz="UTC")}
    try:
        fund = _get(f"{BITGET}/api/v2/mix/market/current-fund-rate",
                    {"symbol": SYMBOL, "productType": "USDT-FUTURES"})
        out["funding_rate"] = float(fund["data"][0]["fundingRate"])
    except (requests.RequestException, RuntimeError, KeyError, IndexError, ValueError, TypeError):
        out["funding_rate"] = None
    return out


def refresh(path=DB_PATH):
    with closing(connect(path)) as conn:
        return {"klines_added": update_klines(conn), "funding_added": update_funding(conn)}
