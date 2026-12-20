import json

from utils import ic_gate


def _rows(spec):
    return [{"timestamp": f"2026-12-{i + 1:02d}T05:00:00+00:00", "ic": ic, "contract_version": c, "side": "short"}
            for i, (c, ic) in enumerate(spec)]


def test_gate_bridges_contract_change_with_previous_real_reads(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(_rows([("absolute_open_lag1_anchors_v1", 0.2), ("absolute_open_lag1_anchors_v1", 0.01), ("absolute_open_lag1_anchors_v1", 0.02), ("absolute_open_lag1_anchors_closedbar_v1", 0.30)])))
    assert ic_gate._load_ics(path) == [0.01, 0.02, 0.30]   # 2 old reads + 1 new keep the freeze evidence


def test_gate_uses_only_new_contract_once_it_has_a_full_window(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(_rows([("absolute_open_lag1_anchors_v1", 0.01), ("absolute_open_lag1_anchors_v1", 0.01), ("absolute_open_lag1_anchors_closedbar_v1", 0.2), ("absolute_open_lag1_anchors_closedbar_v1", 0.21), ("absolute_open_lag1_anchors_closedbar_v1", 0.22)])))
    assert ic_gate._load_ics(path) == [0.2, 0.21, 0.22]


def test_undeclared_contract_change_is_not_bridged(tmp_path):
    path = tmp_path / "h.json"
    path.write_text(json.dumps(_rows([("old", 0.01), ("old", 0.01), ("new", 0.30)])))
    assert ic_gate._load_ics(path) == [0.30]
