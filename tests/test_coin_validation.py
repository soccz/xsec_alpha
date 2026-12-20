import json

import numpy as np
import pandas as pd

from scripts import coin_validation as cv


def test_boundaries():
    rng = np.random.default_rng(0)
    good = list(rng.normal(0.01, 0.02, 600))
    assert cv.evaluate(good, 120)["verdict"] == "PASS"
    bad = list(rng.normal(-0.01, 0.02, 600))
    assert cv.evaluate(bad, 120)["verdict"] == "FUTILE"
    flat = list(rng.normal(0.0012, 0.03, 600))
    assert cv.evaluate(flat, 120)["verdict"] in ("CONTINUE", "PASS", "FUTILE")
    assert cv.evaluate(flat, 600)["verdict"] in ("INCONCLUSIVE", "PASS", "FUTILE")


def test_window_uses_message_time_cost_and_funding(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "ROOT", tmp_path)
    (tmp_path / "output").mkdir()
    signal = pd.Timestamp("2026-12-19T23:00:00Z")
    pd.DataFrame({"market": [f"KRW-C{i}" for i in range(5)], "side": "SHORT",
                  "bitget_symbol": [f"C{i}USDT" for i in range(5)], "actionable": [True, True, False, False, False]}
                 ).to_csv(tmp_path / "output/recommendations_20261219T2300.csv", index=False)
    seen = []

    def fake_open(symbol, at, granularity, cache):
        seen.append((symbol, at, granularity))
        return 100.0 if at.minute == 5 and at.hour == 23 else 99.0 if granularity == "1m" else 100.0

    monkeypatch.setattr(cv, "candle_open", fake_open)
    monkeypatch.setattr(cv, "funding_sum", lambda s, a, b, c: 0.0001)
    w = cv.window(signal, {}, pd.Timestamp("2026-12-20T12:00Z"))
    assert w["status"] == "valid"
    assert w["x"] == pytest_approx(1 - 99 / 100 - cv.COST + 0.0001)
    assert ("C0USDT", signal + pd.Timedelta(minutes=5), "1m") in seen
    assert ("C0USDT", signal + pd.Timedelta(hours=6, minutes=5), "1m") in seen


def pytest_approx(v):
    import pytest
    return pytest.approx(v)


def test_missing_data_waits_then_excludes(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "ROOT", tmp_path)
    signal = pd.Timestamp("2026-12-19T23:00:00Z")
    assert cv.window(signal, {}, signal + pd.Timedelta(hours=7)) is None
    assert cv.window(signal, {}, signal + pd.Timedelta(hours=60))["reason"] == "missing_recommendations"


def test_looks_are_recorded_once(tmp_path, monkeypatch):
    for name in ("OUT", "CACHE", "LOOKS_LOG", "VERDICT"):
        monkeypatch.setattr(cv, name, tmp_path / f"{name}.json")
    rng = np.random.default_rng(1)
    values = iter(rng.normal(-0.01, 0.02, 10_000))
    monkeypatch.setattr(cv, "window", lambda s, c, n: {"status": "valid", "x": float(next(values))})
    now = cv.FIRST_SIGNAL + pd.Timedelta(hours=6 * 130)
    cv.run(now=now)
    cv.run(now=now)
    looks = [json.loads(l) for l in (tmp_path / "LOOKS_LOG.json").read_text().splitlines()]
    assert [l["n"] for l in looks] == [120] and looks[0]["verdict"] == "FUTILE"
    assert json.loads((tmp_path / "VERDICT.json").read_text())["verdict"] == "FUTILE"


def test_v2_is_superseded_at_the_cutover_and_v3_starts_there(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "ROOT", tmp_path)
    (tmp_path / "docs/prereg").mkdir(parents=True)
    (tmp_path / "output/diagnostics").mkdir(parents=True)
    monkeypatch.setattr(cv, "CACHE", tmp_path / "cache.json")
    seen = []
    monkeypatch.setattr(cv, "window", lambda s, c, n: seen.append(s) or {"status": "valid", "x": 0.001})
    now = pd.Timestamp("2026-12-21T12:00Z")
    cv.use_version("v2")
    cv.run(now=now)
    assert all(s < pd.Timestamp("2026-12-20T05:00Z") for s in seen) and len(seen) == 1
    assert json.loads((tmp_path / "docs/prereg/coin_short_v2_verdict.json").read_text())["verdict"] == "SUPERSEDED"
    seen.clear()
    cv.use_version("v3")
    cv.run(now=now)
    assert seen[0] == pd.Timestamp("2026-12-20T05:00Z") and not (tmp_path / "docs/prereg/coin_short_v3_verdict.json").exists()


def test_superseded_verdict_waits_for_pending_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(cv, "ROOT", tmp_path)
    (tmp_path / "docs/prereg").mkdir(parents=True)
    (tmp_path / "output").mkdir()
    monkeypatch.setattr(cv, "CACHE", tmp_path / "cache.json")
    cv.use_version("v2")
    monkeypatch.setattr(cv, "window", lambda s, c, n: None)          # funding not yet available
    cv.run(now=pd.Timestamp("2026-12-20T06:00Z"))
    assert not (tmp_path / "docs/prereg/coin_short_v2_verdict.json").exists()
    monkeypatch.setattr(cv, "window", lambda s, c, n: {"status": "valid", "x": 0.0178})
    cv.run(now=pd.Timestamp("2026-12-20T09:00Z"))
    verdict = json.loads((tmp_path / "docs/prereg/coin_short_v2_verdict.json").read_text())
    assert verdict["verdict"] == "SUPERSEDED" and verdict["n"] == 1
