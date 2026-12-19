import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from btc import model as m
from btc import report


def _klines(end="2026-12-19 15:00", n=24 * 500, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=n, freq="h")
    close = 40_000 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    return pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close,
                         "volume": 10.0}, index=idx)


CHAMP = {"models": {"4": "B0", "24": "B0"}, "challengers": [{"model": "R1", "h": 4}],
         "actions": {"long": False, "short": False},
         "holdout_trades": {"long": {"mean_net_pct": -0.22}, "short": {"mean_net_pct": -0.26}},
         "source": "test", "prereg_commit": "x"}


def _run(k, conn, now, sent):
    return report.run(now=now, send=True, conn=conn, klines=k, venue=None, champion=json.loads(json.dumps(CHAMP)),
                      sender=lambda text, silent=False: sent.append((text, silent)) or {"ok": True, "message_id": 1})


def test_report_grades_after_horizon_and_is_idempotent():
    conn = report.connect_ledger(":memory:")
    sent = []
    k = _klines()
    first = _run(k, conn, "2026-12-19 16:00:40", sent)
    assert first["issue"].startswith("2026-12-19T16:00") and first["silent"] is True  # 01:00 KST
    assert "롱/숏 제안 없음" in sent[0][0] and "채점 대기" in sent[0][0]
    again = _run(k, conn, "2026-12-19 16:05:00", sent)
    assert again["skipped"] == "already_reported" and len(sent) == 1
    k2 = _klines(end="2026-12-19 19:00")          # four more closed bars
    second = _run(k2, conn, "2026-12-19 20:00:40", sent)
    assert second["graded"] == 2                   # champion B0 4h + challenger R1 4h
    g = conn.execute("SELECT model, h, cover50, cover80 FROM grades ORDER BY model").fetchall()
    assert {(row[0], row[1]) for row in g} == {("B0", 4), ("R1", 4)}
    assert "80%적중" in sent[-1][0]


def test_ledger_is_append_only():
    conn = report.connect_ledger(":memory:")
    _run(_klines(), conn, "2026-12-19 16:00:40", [])
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE forecasts SET lo50 = 0")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM forecasts")


def test_stale_or_misaligned_data_refuses_to_report():
    conn = report.connect_ledger(":memory:")
    with pytest.raises(RuntimeError, match="stale"):
        _run(_klines(), conn, "2026-12-19 18:30:00", [])
    with pytest.raises(RuntimeError, match="not a report bar"):
        _run(_klines(end="2026-12-19 16:00"), conn, "2026-12-19 17:00:40", [])


def test_daytime_report_is_not_silent():
    conn = report.connect_ledger(":memory:")
    out = _run(_klines(end="2026-12-20 03:00"), conn, "2026-12-20 04:00:40", [])
    assert out["silent"] is False  # 13:00 KST


def test_challenger_proposal_needs_enough_better_windows():
    conn = report.connect_ledger(":memory:")
    base = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    for i in range(100):
        t = (base + pd.Timedelta(hours=4 * i)).isoformat()
        rows.append((t, "B0", 4, 0.0, 1, 1, 1.0 + 0.05 * np.sin(i), "x"))
        rows.append((t, "R2", 4, 0.0, 1, 1, 0.8 + 0.05 * np.sin(i), "x"))
    conn.executemany("INSERT INTO grades VALUES (?,?,?,?,?,?,?,?)", rows)
    st = report.challenger_status(conn, "B0", "R2", 4, base.isoformat())
    assert st["n"] == 100 and st["gain"] == pytest.approx(0.2, abs=0.01) and st["eligible"]
    few = report.challenger_status(conn, "B0", "R2", 4, (base + pd.Timedelta(hours=4 * 30)).isoformat())
    assert few["n"] == 70 and not few["eligible"]


def test_default_champion_follows_holdout_verdict(tmp_path):
    verdict = {"prereg_commit": "abc", "verdict": {"range_4h": "baseline_B0", "range_24h": "shown",
                                                    "action_long": "not_shown", "action_short": "shown"},
               "range": {"4": {"model": "R2"}, "24": {"model": "R2"}},
               "trades": {"long": {"mean_net_pct": -0.2}, "short": {"mean_net_pct": 0.3}}}
    path = report.ROOT / "output" / "btc" / "_test_verdict.json"
    path.write_text(json.dumps(verdict))
    try:
        champ = report.default_champion(path)
    finally:
        path.unlink()
    assert champ["models"] == {"4": "B0", "24": "R2"}
    assert champ["challengers"] == [{"model": "R2", "h": 4}]
    assert champ["actions"] == {"long": False, "short": True}


def test_live_bands_match_backtest_aci_on_last_bar():
    k = _klines()
    b = m.live_bands(k, "B0", 4)
    bars = m.report_bars(k)
    sigma = m.sigma_at(m.log_returns(k), 4, bars, "B0")
    y = m.forward_log_return(k, 4).reindex(bars)
    lo, hi, level, _ = m.aci_bands(sigma, y, 4, 0.2, method="gauss")
    assert b["lo80"] == pytest.approx(lo.iloc[-1]) and b["level80"] == pytest.approx(level.iloc[-1])
