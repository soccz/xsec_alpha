#!/usr/bin/env python3
"""Does scoring the last closed bar (FEATURE_BAR=last_closed) change what the picks EARN at Bitget?

For each evaluated forecast-audit window, rank the audit's tradable pool with the frozen 6h model
two ways (factors at the anchor bar t = live "asof"; factors at t-1h = "last_closed"), take the
5 lowest scores, and price both baskets with the audit's real Bitget quotes (T+1h -> T+7h, 22 bp)
plus funding. Also reports the basket the live run actually chose (model_selected).
Read-only. XSEC_DB_PATH selects the price DB used for factors. Writes output/diagnostics/feature_bar_pnl.json.
"""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import config  # noqa: E402
from data.features import (  # noqa: E402
    UNIFIED_CALENDAR_COLS, compute_unified_factors, crosssection_zscore, load_and_pivot, load_binance_pivot,
)
from models.xgb_ranker import XSecRanker  # noqa: E402
from btc.model import newey_west_t  # noqa: E402
from scripts.coin_venue_performance import FUNDING, _funding_sum, _ro  # noqa: E402

LEDGER = ROOT / "output/forecast_audit/ledger.sqlite"


def main():
    with closing(_ro(LEDGER)) as conn:
        intents = {k: json.loads(p) for k, p in conn.execute("SELECT key, payload FROM venue_intents")}
        outcomes = {k: json.loads(p) for k, p in conn.execute("SELECT key, payload FROM venue_outcomes")}
    with closing(_ro(FUNDING)) as fconn:
        frame = pd.read_sql("SELECT symbol, funding_time, funding_rate FROM funding", fconn)
    frame["at"] = pd.to_datetime(frame["funding_time"], unit="ms", utc=True)
    fund = {sym: g.set_index("at")["funding_rate"].sort_index() for sym, g in frame.groupby("symbol")}

    model = XSecRanker.load(str(ROOT / config.Model.MODEL_PATH))
    closes, opens, highs, lows, volumes = load_and_pivot(days=105)
    warm = config.Data.MIN_ROWS_PER_COIN
    closes, opens, highs, lows, volumes = (f.iloc[warm:] for f in (closes, opens, highs, lows, volumes))
    binance = load_binance_pivot(closes.columns.tolist(), days=105)
    if not binance.empty:
        binance = binance.iloc[warm:]
    factors = compute_unified_factors(closes, opens, highs, lows, volumes, binance_closes=binance)
    factors = crosssection_zscore(factors, cols=[c for c in factors.columns if c not in UNIFIED_CALENDAR_COLS])
    stamps = set(factors.index.get_level_values(0))

    rows = []
    for key, out in sorted(outcomes.items()):
        if out.get("status") != "evaluated":
            continue
        intent = intents.get(out["signal_at"])
        if not intent:
            continue
        t = pd.Timestamp(out["signal_at"])
        if t not in stamps or t - pd.Timedelta(hours=1) not in stamps:
            continue
        per = {r["market"]: r for r in out["rows"]}
        pool = [m for m in per if m in intent["symbols"]]
        start, end = pd.Timestamp(intent["entry_at"]), pd.Timestamp(intent["exit_at"])

        def basket(markets):
            vals = []
            for m in markets:
                f = _funding_sum(fund, intent["symbols"][m], start, end)
                if f is None:
                    return None, None
                vals.append((per[m]["quoted_short_cost_proxy"], f))
            return float(np.mean([v for v, _ in vals])), float(np.mean([v + f for v, f in vals]))

        picks = {}
        for name, at in (("asof", t), ("last_closed", t - pd.Timedelta(hours=1))):
            x = factors.loc[at].fillna(0.0)
            x = x[x.any(axis=1)]
            cand = [m for m in pool if m in x.index]
            if len(cand) < 20:
                break
            scores = pd.Series(model.predict(x.loc[cand]), index=cand)
            picks[name] = list(scores.nsmallest(5).index)
        else:
            live = [m for m in intent["model_selected"] if m in per]
            row = {"signal_at": out["signal_at"], "overlap": len(set(picks["asof"]) & set(picks["last_closed"]))}
            for name, markets in (("live_model_selected", live), *picks.items()):
                net, funded = basket(markets) if len(markets) == 5 else (None, None)
                row[f"{name}_net"], row[f"{name}_funded"] = net, funded
            rows.append(row)
    df = pd.DataFrame(rows)

    def stat(col, frame=df):
        x = frame[col].dropna()
        t, n = newey_west_t(x.to_numpy(), lags=2)
        return {"n": int(n), "mean_pct": float(x.mean() * 100), "nw_t": float(t)}

    ok = df.dropna(subset=["asof_funded", "last_closed_funded"])
    diff = (ok["last_closed_funded"] - ok["asof_funded"])
    t, n = newey_west_t(diff.to_numpy(), lags=2)
    recent = df[pd.to_datetime(df["signal_at"]) >= pd.to_datetime(df["signal_at"]).max() - pd.Timedelta(days=30)]
    result = {
        "db": config.General.DB_PATH, "windows": int(len(df)), "mean_overlap_of_5": float(df["overlap"].mean()),
        "all": {c: stat(c) for c in df.columns if c.endswith(("_net", "_funded"))},
        "last_30d": {c: stat(c, recent) for c in df.columns if c.endswith(("_net", "_funded"))},
        "paired_last_closed_minus_asof_funded": {"n": int(n), "mean_pp": float(diff.mean() * 100), "nw_t": float(t)},
    }
    out_path = ROOT / "output/diagnostics/feature_bar_pnl.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
