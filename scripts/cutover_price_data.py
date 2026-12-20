#!/usr/bin/env python3
"""Repair the LIVE shared price DB in place (run only after the user approves the cutover).

Same SQL as scripts/rebuild_price_db.py (validated on a copy first). Holds the updater's
`update_data` lock and the `data_access` lock so no collection or IC read overlaps, refuses
to run within 30 minutes of a signal anchor, and takes a SQLite online backup first.

Usage: nice -n 19 python scripts/cutover_price_data.py --confirm
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import config  # noqa: E402
from scripts.rebuild_price_db import BACKFILL, BACKUPS, apply_repair  # noqa: E402
from utils.run_lock import data_access_lock, run_lock  # noqa: E402

ANCHORS_UTC = (5, 11, 17, 23)
# Other jobs that take the data locks. 2026-12-20: the 00:00 UTC measure run waited 480 s on this
# script's data_access lock and failed (exit 75); keep clear of it too.
BUSY_UTC_MINUTES = ((0, 0, 20),)  # (hour, from minute, to minute): xsec-measure at 00:00 UTC


def near_anchor(now, minutes=30):
    """True when `now` (UTC) is within `minutes` of any signal anchor, across midnight too."""
    current = now.hour * 60 + now.minute
    if any(now.hour == h and lo - 15 <= now.minute <= hi for h, lo, hi in BUSY_UTC_MINUTES) or \
            any(now.hour == (h - 1) % 24 and now.minute >= 45 for h, lo, _ in BUSY_UTC_MINUTES if lo < 15):
        return True
    return any(min(abs(current - h * 60), 1440 - abs(current - h * 60)) <= minutes for h in ANCHORS_UTC)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true", help="required: this writes the live DB")
    args = parser.parse_args()
    if not args.confirm:
        raise SystemExit("refusing without --confirm")
    now = datetime.now(timezone.utc)
    if near_anchor(now):
        raise SystemExit("within 30 minutes of a signal anchor; run later")
    live = Path(config.General.DB_PATH).resolve()
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    with run_lock("update_data", timeout_sec=60, exit_code=75), data_access_lock(timeout_sec=60):
        backup = BACKUPS / f"pre_cutover_{stamp}.db"
        with closing(sqlite3.connect(live)) as src, closing(sqlite3.connect(backup)) as dst:
            src.backup(dst)
        with closing(sqlite3.connect(live, timeout=60)) as conn:
            report = {"live": str(live), "backup": str(backup), "started": now.isoformat(),
                      **apply_repair(conn, BACKFILL)}
    report["finished"] = datetime.now(timezone.utc).isoformat()
    out = ROOT / f"output/diagnostics/cutover_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
