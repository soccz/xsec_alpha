import pandas as pd

from config import config
from scripts import fetch_and_rank


def _factors():
    idx = pd.MultiIndex.from_product([pd.date_range("2026-12-19 03:00", periods=3, freq="h", tz="UTC"), ["A", "B"]],
                                     names=["timestamp", "market"])
    return pd.DataFrame({"f": range(6)}, index=idx)


def test_default_scores_the_anchor_bar(monkeypatch):
    monkeypatch.setattr(config.Data, "FEATURE_BAR", "asof")
    ts = pd.Timestamp("2026-12-19 05:00", tz="UTC")
    assert fetch_and_rank.feature_timestamp(_factors(), ts) == ts


def test_last_closed_scores_the_previous_bar(monkeypatch):
    monkeypatch.setattr(config.Data, "FEATURE_BAR", "last_closed")
    ts = pd.Timestamp("2026-12-19 05:00", tz="UTC")
    assert fetch_and_rank.feature_timestamp(_factors(), ts) == ts - pd.Timedelta(hours=1)
    first = pd.Timestamp("2026-12-19 03:00", tz="UTC")
    assert fetch_and_rank.feature_timestamp(_factors(), first) == first   # no closed row: fall back
