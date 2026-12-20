import json

from utils import dashboard_export as de


def test_venue_view_keeps_aggregates_only(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "OUTPUT_DIR", tmp_path)
    block = {"n": 60, "mean_pct": -0.77, "nw_t": -2.3, "positive_share": 0.33, "sd_pct": 2.8}
    (tmp_path / "coin_venue_performance.json").write_text(json.dumps({
        "generated_at": "2026-12-20T00:00Z", "windows": 158, "venue_cost_bps": 22,
        "last_30d": {"short_net": block, "short_funded": block}, "all": {"short_net": block}}))
    view = de._venue_performance_view()
    assert view["last_30d"]["short_net"] == {"n": 60, "mean_pct": -0.77, "nw_t": -2.3, "positive_share": 0.33}
    assert view["last_30d"]["hedged"] == {"n": None, "mean_pct": None, "nw_t": None, "positive_share": None}
    assert "KRW-" not in json.dumps(view)


def test_venue_view_absent_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "OUTPUT_DIR", tmp_path)
    assert de._venue_performance_view() is None
