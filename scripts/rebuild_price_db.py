#!/usr/bin/env python3
"""Build a repaired COPY of the shared price DB (never touches the live file).

Defects repaired (diagnosed 2026-12-20):
1. Upbit 1h bars collected minutes after they opened were stored half-formed and never
   refreshed (collector only appends newer timestamps): every 05/11/17/23 UTC bar and any
   other hour a collection ran. Replaced by complete bars from the research backfill DB
   (closed hours only), where it has them.
2. binance_data has no unique key, so INSERT OR REPLACE appended a second row per
   re-fetched hour (partial + complete). Keep the last-written row per (timestamp, market)
   and add a UNIQUE index.

Usage: nice -n 19 ionice -c3 python scripts/rebuild_price_db.py --source SNAPSHOT --out PATH
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import time

ROOT = Path(__file__).resolve().parent.parent
BACKFILL = ROOT / "output/research/upbit_backfill/upbit_1h.sqlite"
BACKUPS = Path("/home/soccz/22tb/backups/xsec_db")


def latest_snapshot():
    snaps = sorted(BACKUPS.glob("crypto_data_*.db"))
    if not snaps:
        raise SystemExit("no backup snapshot found")
    return snaps[-1]


def apply_repair(conn, backfill=BACKFILL, rel_tol=1e-9):
    """Repair an open connection in place; returns the report dict (same SQL for copy and cutover)."""
    report = {"backfill": str(backfill)}
    conn.execute("ATTACH DATABASE ? AS bf", (f"file:{backfill}?mode=ro",))
    report["upbit_compared"] = conn.execute(
        "SELECT COUNT(*) FROM crypto_data c JOIN bf.candles b ON b.market=c.market AND b.ts_utc=c.timestamp").fetchone()[0]
    # one pass: every stored bar whose values differ from the complete bar
    conn.execute("""CREATE TEMP TABLE fixes AS
        SELECT c.timestamp, c.market, c.volume AS live_volume,
               b.open, b.high, b.low, b.close, b.volume
        FROM crypto_data c JOIN bf.candles b ON b.market = c.market AND b.ts_utc = c.timestamp
        WHERE abs(c.volume - b.volume) > ? * max(abs(b.volume), 1e-12)
           OR c.open != b.open OR c.high != b.high OR c.low != b.low OR c.close != b.close""", (rel_tol,))
    conn.execute("CREATE UNIQUE INDEX temp.fixes_key ON fixes(timestamp, market)")
    report["upbit_replaced"] = conn.execute("SELECT COUNT(*) FROM fixes").fetchone()[0]
    report["upbit_differing_by_hour_utc"] = {
        int(h): n for h, n in conn.execute(
            "SELECT CAST(substr(timestamp, 12, 2) AS INTEGER) AS h, COUNT(*) FROM fixes GROUP BY h ORDER BY h")}
    report["upbit_live_volume_share_at_differing"] = conn.execute(
        "SELECT AVG(live_volume / NULLIF(volume, 0)) FROM fixes").fetchone()[0]
    # Keyed overwrite through the (timestamp, market) primary key. An UPDATE ... FROM over the
    # 7M-row table ran >20 min without writing on 2026-12-20; this path is index-driven.
    conn.execute("""INSERT OR REPLACE INTO crypto_data (timestamp, market, open, high, low, close, volume)
        SELECT timestamp, market, open, high, low, close, volume FROM fixes""")
    conn.commit()
    # Rows the backfill could not confirm (delisted names). Counted by difference: a correlated
    # NOT EXISTS cannot use the TEXT index on bf.ts_utc against this NUMERIC (DATETIME) column
    # and scanned for >20 min on the full table (2026-12-20).
    since = conn.execute("SELECT COUNT(*) FROM crypto_data WHERE timestamp >= '2021-01-01'").fetchone()[0]
    report["upbit_not_in_backfill"] = since - report["upbit_compared"]
    conn.execute("DROP TABLE temp.fixes")
    conn.execute("DETACH DATABASE bf")
    before = conn.execute("SELECT COUNT(*) FROM binance_data").fetchone()[0]
    conn.execute("""DELETE FROM binance_data WHERE rowid NOT IN
        (SELECT MAX(rowid) FROM binance_data GROUP BY timestamp, market)""")
    conn.execute("DROP INDEX IF EXISTS idx_binance_ts_mkt")
    conn.execute("CREATE UNIQUE INDEX idx_binance_ts_mkt ON binance_data(timestamp, market)")
    conn.commit()
    report["binance_rows_before"] = before
    report["binance_duplicates_removed"] = before - conn.execute("SELECT COUNT(*) FROM binance_data").fetchone()[0]
    # quick_check: same page/record checks without the per-index cross-check, which ran >15 min on
    # the busy disk during the live cutover (the full check passed afterwards, read-only).
    report["integrity"] = conn.execute("PRAGMA quick_check").fetchone()[0]
    return report


def repair(source, out, backfill=BACKFILL, rel_tol=1e-9):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite a previous repair")
    started = time.time()
    shutil.copy2(source, out)
    with closing(sqlite3.connect(out)) as conn:
        report = {"source": str(source), "out": str(out), **apply_repair(conn, backfill, rel_tol)}
    report["seconds"] = round(time.time() - started, 1)
    out.with_suffix(".repair.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(repair(args.source or latest_snapshot(), args.out), indent=2))


if __name__ == "__main__":
    main()
