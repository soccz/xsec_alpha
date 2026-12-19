import json

import pandas as pd

from utils import telegram


def _doc(tmp_path, generated_at, n=60):
    doc = {"generated_at": generated_at,
           "last_30d": {"short_net": {"n": n, "mean_pct": -0.77, "nw_t": -2.31},
                        "short_funded": {"n": 44, "mean_pct": -1.02, "nw_t": -2.33}}}
    path = tmp_path / "perf.json"
    path.write_text(json.dumps(doc))
    return path


def test_venue_tail_reports_bitget_net_and_funding(tmp_path):
    path = _doc(tmp_path, "2026-12-20T00:00:00+00:00")
    text = telegram.venue_tail(path, now="2026-12-20T06:00:00+00:00")
    assert text == "비트겟 30일 -0.77%/회 (t -2.3, 60회, 비용후) · 펀딩포함 -1.02%"


def test_venue_tail_hides_stale_or_missing(tmp_path):
    path = _doc(tmp_path, "2026-12-18T00:00:00+00:00")
    assert telegram.venue_tail(path, now="2026-12-20T06:00:00+00:00") == ""
    assert telegram.venue_tail(tmp_path / "absent.json") == ""
    assert telegram.venue_tail(_doc(tmp_path, "2026-12-20T00:00:00+00:00", n=0),
                               now="2026-12-20T01:00:00+00:00") == ""


def test_rows_show_strength_without_stale_expectation(monkeypatch, tmp_path):
    monkeypatch.setattr(telegram, "VENUE_PERFORMANCE", tmp_path / "absent.json")
    recs = pd.DataFrame([
        {"market": "KRW-MMT", "side": "SHORT", "actionable": True, "sigma": 6.4, "expected_pct": -0.84,
         "tag": "🔥", "trust_tag": "", "entry_price": 274.0, "suppression": ""},
    ])
    text = telegram.format_actionable_signals(recs, "2026-12-19 11:00",
                                              realized_summary={"SHORT": {"d30": {"avg_net": 0.68, "n": 99}}})
    assert "순기대" not in text and "-0.8" not in text and "+0.54" not in text   # no stale per-coin expectation
    assert "6.4σ" in text
    assert "업비트 장부" in text and "모의 묶음" not in text


def test_ic_tail_flags_decay_below_holdout_floor(tmp_path):
    hist = [{"timestamp": f"2026-12-{d:02d}T05:00:00+00:00", "ic": ic, "side": "short",
             "contract_version": "v1"} for d, ic in ((1, 0.02), (10, 0.05), (18, 0.06))]
    hist.insert(0, {"timestamp": "2026-10-01T05:00:00+00:00", "ic": 0.5, "side": "short", "contract_version": "v1"})
    hist.append({"timestamp": "2026-12-18T05:00:00+00:00", "ic": 0.9, "side": "long", "contract_version": "v1"})
    (tmp_path / "h.json").write_text(json.dumps(hist))
    (tmp_path / "o.json").write_text(json.dumps({"short_h6": {"ic": 0.0907}}))
    text = telegram.ic_tail(tmp_path / "h.json", tmp_path / "o.json")
    assert text.startswith("⚠ IC 30일 0.043") and "기준 0.061" in text and "3회" in text
    assert telegram.ic_tail(tmp_path / "missing.json", tmp_path / "o.json") == ""
