#!/usr/bin/env python3
"""Re-score the frozen 6h SHORT model over a period against a chosen price DB (read-only).

Same pipeline and contract as scripts/track_ic.py (absolute_open_lag1_anchors_v1: unified
factors, cross-sectional z-score, top-100 liquidity universe, Spearman IC of the model score
vs open[t+1h] -> open[t+7h]), but for every anchor in a range and without writing any history.

  --align asof           features at the anchor bar t (as live always did)
  --align last_complete  features at bar t-1h, return open[t] -> open[t+6h]
                         (decision at the anchor using only closed bars; NO gap to entry)
  --align last_complete_lag  features at bar t-1h, return open[t+1h] -> open[t+7h]
                         (closed bars only and the live contract's one-bar gap)

Point XSEC_DB_PATH at the DB to score (the live DB, a backup snapshot or a repaired copy).
Output: JSON with the per-anchor IC series and summary.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import config  # noqa: E402
from data.features import (  # noqa: E402
    UNIFIED_CALENDAR_COLS, build_top_liquidity_universe_index, compute_forward_returns,
    compute_unified_factors, crosssection_zscore, filter_long_frame_by_universe,
    load_and_pivot, load_binance_pivot,
)
from models.xgb_ranker import XSecRanker  # noqa: E402
from btc.model import newey_west_t  # noqa: E402

ANCHORS = (5, 11, 17, 23)


def score(days, start, end, align, model_path):
    model = XSecRanker.load(model_path)
    closes, opens, highs, lows, volumes = load_and_pivot(days=days)
    warmup = config.Data.MIN_ROWS_PER_COIN
    closes, opens, highs, lows, volumes = (f.iloc[warmup:] for f in (closes, opens, highs, lows, volumes))
    binance = load_binance_pivot(closes.columns.tolist(), days=days)
    if not binance.empty:
        binance = binance.iloc[warmup:]
    factors = compute_unified_factors(closes, opens, highs, lows, volumes, binance_closes=binance)
    factors = crosssection_zscore(factors, cols=[c for c in factors.columns if c not in UNIFIED_CALENDAR_COLS])
    selected, _ = build_top_liquidity_universe_index(closes, volumes, top_n=config.Data.LIQUIDITY_TOP_N)
    factors = filter_long_frame_by_universe(factors, selected)
    lag = 2 if align == "last_complete_lag" else 1
    returns = compute_forward_returns(opens, horizon=config.Data.PREDICT_HORIZON, execution_lag=lag)
    stamps = factors.index.get_level_values(0).unique()
    rows = []
    for anchor in stamps:
        if anchor.hour not in ANCHORS or not (start <= anchor <= end):
            continue
        at = anchor - pd.Timedelta(hours=1) if align.startswith("last_complete") else anchor
        if at not in stamps or at not in returns.index:
            continue
        x = factors.loc[at].fillna(0.0)
        x = x[x.any(axis=1)]
        y = returns.loc[at]
        coins = x.index.intersection(y.dropna().index)
        if len(coins) < 5:
            continue
        ic = spearmanr(model.predict(x.loc[coins]), y.loc[coins].to_numpy())[0]
        if np.isfinite(ic):
            rows.append({"anchor": anchor.isoformat(), "ic": float(ic), "n_coins": int(len(coins))})
    return rows


def summary(rows):
    ics = pd.Series([r["ic"] for r in rows], index=pd.to_datetime([r["anchor"] for r in rows]))
    if ics.empty:
        return {"n": 0}
    t, n = newey_west_t(ics.to_numpy(), lags=4)
    month = {m: {"n": int(len(g)), "mean": float(g.mean())} for m, g in ics.groupby(ics.index.strftime("%Y-%m"))}
    return {"n": int(n), "mean": float(ics.mean()), "nw_t": float(t), "negative_share": float((ics < 0).mean()),
            "by_month": month}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-08-02")
    parser.add_argument("--end", default="2026-12-18 23:00")
    parser.add_argument("--days", type=int, default=165)
    parser.add_argument("--align", choices=("asof", "last_complete", "last_complete_lag"), default="asof")
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", type=Path, default=None, help="model pickle to score (default: live 6h model)")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "output/diagnostics")
    args = parser.parse_args()
    model_path = args.model or Path(__file__).resolve().parent.parent / config.Model.MODEL_PATH
    start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
    rows = score(args.days, start, end, args.align, str(model_path))
    result = {"label": args.label, "db": os.environ.get("XSEC_DB_PATH", config.General.DB_PATH),
              "align": args.align, "start": str(start), "end": str(end), "model": str(model_path),
              "summary": summary(rows), "series": rows}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"rescore_{args.label}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "series"}, indent=2))


if __name__ == "__main__":
    main()
