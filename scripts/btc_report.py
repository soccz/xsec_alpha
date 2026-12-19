#!/usr/bin/env python3
"""4h BTC range report (docs/prereg/btc_range_v1.md). Runs from xsec-btc-report.timer.

  (no flags)                      refresh data, grade, forecast, send, record
  --dry-run                       same computation, prints the message, writes nothing
  --promote MODEL --horizon H     user-approved challenger promotion
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from btc import report  # noqa: E402


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--promote")
    parser.add_argument("--horizon", type=int, choices=(4, 24))
    args = parser.parse_args()
    if args.promote:
        if args.horizon is None:
            parser.error("--promote needs --horizon")
        print(json.dumps(report.promote(args.promote, args.horizon), indent=2))
        return 0
    for attempt in range(4):
        try:
            if args.dry_run:
                conn = report.connect_ledger(":memory:")
                out = report.run(send=False, conn=conn, champion=report.load_champion())
            else:
                out = report.run(send=True)
            break
        except RuntimeError as exc:
            # the closing bar can lag the boundary by a few seconds on the exchange side
            if "not a report bar" not in str(exc) or attempt == 3:
                raise
            time.sleep(20)
    print(json.dumps({k: v for k, v in out.items() if k != "message"}, indent=2, default=str))
    print(out.get("message", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
