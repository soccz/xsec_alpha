import sqlite3

from config import config
from data import collector, database


def _candle(ts, close, volume):
    # shape of a real Upbit /v1/candles/minutes/60 row, including its own epoch-ms "timestamp"
    return {"market": "KRW-BTC", "candle_date_time_utc": ts, "candle_date_time_kst": ts, "opening_price": close,
            "high_price": close + 1, "low_price": close - 1, "trade_price": close, "timestamp": 1797746251391,
            "candle_acc_trade_price": close * volume, "candle_acc_trade_volume": volume, "unit": 60}


def test_collection_overwrites_a_half_formed_newest_bar(tmp_path, monkeypatch):
    db = tmp_path / "prices.db"
    monkeypatch.setattr(config.General, "DB_PATH", str(db))
    database.init_db()
    conn = sqlite3.connect(db)
    conn.executemany("INSERT INTO crypto_data VALUES (?,?,?,?,?,?,?)", [
        ("2026-12-19T04:00:00", "KRW-BTC", 10, 11, 9, 10, 50.0),
        ("2026-12-19T05:00:00", "KRW-BTC", 10, 10.1, 9.9, 10.05, 2.5),   # stored minutes after it opened
    ])
    conn.commit()
    conn.close()
    pages = [[_candle("2026-12-19T07:00:00", 12, 40.0), _candle("2026-12-19T06:00:00", 11, 45.0),
              _candle("2026-12-19T05:00:00", 10.9, 61.0), _candle("2026-12-19T04:00:00", 10, 50.0),
              _candle("2026-12-19T01:00:00", 9, 30.0)]]
    monkeypatch.setattr(collector, "_request_upbit_json", lambda url, params, timeout=10: (pages.pop(0) if pages else [], None, None))
    monkeypatch.setattr(collector.time, "sleep", lambda s: None)
    collector.collect_market_data("KRW-BTC", days=1)
    conn = sqlite3.connect(db)
    rows = dict(conn.execute("SELECT timestamp, volume FROM crypto_data WHERE market='KRW-BTC'").fetchall())
    assert rows["2026-12-19T05:00:00"] == 61.0            # completed value replaced the partial one
    assert rows["2026-12-19T07:00:00"] == 40.0            # new bars appended
    assert "2026-12-19T01:00:00" not in rows              # nothing older than the refresh window re-added
    assert conn.execute("SELECT COUNT(*) FROM crypto_data").fetchone()[0] == 4


def test_upsert_candles_is_idempotent(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(config.General, "DB_PATH", str(tmp_path / "p.db"))
    database.init_db()
    frame = pd.DataFrame([{"timestamp": "2026-12-19T05:00:00", "market": "KRW-X", "open": 1, "high": 1, "low": 1,
                           "close": 1, "volume": 1.0}])
    assert database.upsert_candles(frame) == 1
    frame["volume"] = 9.0
    database.upsert_candles(frame)
    conn = sqlite3.connect(tmp_path / "p.db")
    assert conn.execute("SELECT COUNT(*), MAX(volume) FROM crypto_data").fetchone() == (1, 9.0)
