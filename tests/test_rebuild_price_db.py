import sqlite3

import pytest

from scripts import rebuild_price_db as rb


def _source(path):
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE crypto_data (timestamp DATETIME, market TEXT, open REAL, high REAL, low REAL,
        close REAL, volume REAL, PRIMARY KEY (timestamp, market))""")
    conn.execute("CREATE TABLE binance_data(timestamp TEXT, market TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    conn.execute("CREATE INDEX idx_binance_ts_mkt ON binance_data(timestamp, market)")
    rows = [("2026-12-19T04:00:00", "KRW-BTC", 10, 11, 9, 10.5, 50.0),
            ("2026-12-19T05:00:00", "KRW-BTC", 10.5, 10.6, 10.4, 10.55, 2.5),   # half-formed anchor bar
            ("2026-12-19T06:00:00", "KRW-OLD", 1, 1, 1, 1, 1.0)]               # not in backfill
    conn.executemany("INSERT INTO crypto_data VALUES (?,?,?,?,?,?,?)", rows)
    conn.executemany("INSERT INTO binance_data VALUES (?,?,?,?,?,?,?)",
                     [("2026-12-19T05:00:00", "KRW-BTC", 1, 1, 1, 1, 24.0),
                      ("2026-12-19T05:00:00", "KRW-BTC", 1, 2, 0.5, 1.5, 535.0),
                      ("2026-12-19T06:00:00", "KRW-BTC", 1.5, 1.6, 1.4, 1.5, 400.0)])
    conn.commit()
    conn.close()


def _backfill(path):
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE candles (market TEXT NOT NULL, ts_utc TEXT NOT NULL, open REAL, high REAL, low REAL,
        close REAL, volume REAL, value_krw REAL, fetched_at TEXT NOT NULL, PRIMARY KEY (market, ts_utc)) WITHOUT ROWID""")
    conn.executemany("INSERT INTO candles VALUES (?,?,?,?,?,?,?,?,?)",
                     [("KRW-BTC", "2026-12-19T04:00:00", 10, 11, 9, 10.5, 50.0, 0, "x"),
                      ("KRW-BTC", "2026-12-19T05:00:00", 10.5, 11.2, 10.1, 10.9, 61.0, 0, "x")])
    conn.commit()
    conn.close()


def test_repair_replaces_half_formed_bars_and_dedupes_binance(tmp_path):
    src, bf, out = tmp_path / "src.db", tmp_path / "bf.db", tmp_path / "fixed" / "db.db"
    _source(src)
    _backfill(bf)
    report = rb.repair(src, out, backfill=bf)
    assert report["upbit_compared"] == 2 and report["upbit_replaced"] == 1
    assert report["upbit_differing_by_hour_utc"] == {5: 1}
    assert report["binance_duplicates_removed"] == 1 and report["integrity"] == "ok"
    conn = sqlite3.connect(out)
    assert conn.execute("SELECT close, volume FROM crypto_data WHERE timestamp='2026-12-19T05:00:00'").fetchone() == (10.9, 61.0)
    assert conn.execute("SELECT volume FROM crypto_data WHERE market='KRW-OLD'").fetchone() == (1.0,)
    assert conn.execute("SELECT volume FROM binance_data WHERE timestamp='2026-12-19T05:00:00'").fetchall() == [(535.0,)]
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO binance_data VALUES ('2026-12-19T06:00:00','KRW-BTC',1,1,1,1,1)")
    # source untouched
    s = sqlite3.connect(src)
    assert s.execute("SELECT volume FROM crypto_data WHERE timestamp='2026-12-19T05:00:00'").fetchone() == (2.5,)
    with pytest.raises(SystemExit):
        rb.repair(src, out, backfill=bf)
