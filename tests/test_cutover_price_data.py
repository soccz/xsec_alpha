from datetime import datetime, timezone

from scripts.cutover_price_data import near_anchor


def test_refuses_near_signal_anchors_only():
    at = lambda h, m: datetime(2026, 12, 20, h, m, tzinfo=timezone.utc)
    # anchors 05/11/17/23 UTC, +-30 min
    for h, m in ((17, 5), (16, 40), (23, 25), (22, 45), (5, 30), (4, 30), (0, 5), (0, 19), (23, 50)):
        assert near_anchor(at(h, m)), (h, m)
    for h, m in ((19, 0), (2, 0), (14, 20), (0, 25), (5, 31), (8, 0)):
        assert not near_anchor(at(h, m)), (h, m)
