"""Live 4h BTC report: forecast, grade, self-correct (ACI), shadow challengers, deliver.

Rules come from docs/prereg/btc_range_v1.md (§7) and its holdout verdict file.
"""
from contextlib import closing
import hashlib
from html import escape
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from btc import data, model as m, notify

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "btc"
LEDGER = OUT / "ledger.sqlite"
CHAMPION = OUT / "champion.json"
VERDICT = ROOT / "docs/prereg/btc_range_v1_holdout_result.json"
SILENT_UTC_HOURS = {16, 20}          # 01:00 and 05:00 KST
PROPOSAL_MIN_WINDOWS = 90
PROPOSAL_MIN_GAIN = 0.05
PROPOSAL_ALPHA = 0.05
KST = "Asia/Seoul"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reports(issue_time TEXT PRIMARY KEY, created_at TEXT NOT NULL, price_ref REAL NOT NULL,
    venue_price REAL, venue_funding REAL, payload TEXT NOT NULL, message_sha256 TEXT, sent INTEGER, silent INTEGER);
CREATE TABLE IF NOT EXISTS forecasts(issue_time TEXT NOT NULL, model TEXT NOT NULL, role TEXT NOT NULL, h INTEGER NOT NULL,
    price_ref REAL NOT NULL, sigma REAL, median REAL, lo50 REAL, hi50 REAL, lo80 REAL, hi80 REAL,
    level50 REAL, level80 REAL, PRIMARY KEY(issue_time, model, h));
CREATE TABLE IF NOT EXISTS grades(issue_time TEXT NOT NULL, model TEXT NOT NULL, h INTEGER NOT NULL, realized REAL NOT NULL,
    cover50 INTEGER NOT NULL, cover80 INTEGER NOT NULL, interval_score REAL NOT NULL, graded_at TEXT NOT NULL,
    PRIMARY KEY(issue_time, model, h));
CREATE TABLE IF NOT EXISTS attempt_events(challenger TEXT NOT NULL, h INTEGER NOT NULL, at TEXT NOT NULL,
    event TEXT NOT NULL, detail TEXT, PRIMARY KEY(challenger, h, at, event));
"""
_APPEND_ONLY = ("forecasts", "grades", "attempt_events")


def connect_ledger(path=LEDGER):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    for table in _APPEND_ONLY:
        for op in ("UPDATE", "DELETE"):
            conn.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_{op.lower()} BEFORE {op} ON {table} "
                         f"BEGIN SELECT RAISE(ABORT, 'append-only ledger'); END")
    return conn


def default_champion(verdict_path=VERDICT):
    verdict = json.loads(Path(verdict_path).read_text())
    models, challengers = {}, []
    for h in m.HORIZONS:
        selected = verdict["range"][str(h)]["model"]
        shown = verdict["verdict"][f"range_{h}h"] in ("shown", "shown_calibrating")
        models[str(h)] = selected if shown else "B0"
        if not shown:
            challengers.append({"model": selected, "h": h})
    actions = {side: verdict["verdict"][f"action_{side}"] == "shown" for side in ("long", "short")}
    trades = {side: verdict["trades"][side] for side in ("long", "short")}
    return {"models": models, "challengers": challengers, "actions": actions, "holdout_trades": trades,
            "source": _display_path(verdict_path), "prereg_commit": verdict["prereg_commit"]}


def _display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_champion(path=CHAMPION, verdict_path=VERDICT):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text())
    config = default_champion(verdict_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2))
    return config


def _iso(ts):
    return pd.Timestamp(ts).tz_convert("UTC").isoformat()


def grade(conn, klines, now_iso):
    """Grade every forecast whose horizon has closed; returns number graded."""
    close = klines["close"]
    pending = conn.execute("""SELECT f.issue_time, f.model, f.h, f.price_ref, f.lo50, f.hi50, f.lo80, f.hi80
        FROM forecasts f LEFT JOIN grades g ON g.issue_time=f.issue_time AND g.model=f.model AND g.h=f.h
        WHERE g.issue_time IS NULL""").fetchall()
    rows = []
    for issue, model_name, h, ref, lo50, hi50, lo80, hi80 in pending:
        end_bar = pd.Timestamp(issue) + pd.Timedelta(hours=h - 1)
        if end_bar not in close.index:
            continue
        y = float(np.log(close.loc[end_bar] / ref))
        bands = pd.DataFrame({0.25: [lo50], 0.75: [hi50], 0.10: [lo80], 0.90: [hi80]})
        score = float(m.mean_interval_score(bands, pd.Series([y])).iloc[0])
        rows.append((issue, model_name, h, y, int(lo50 <= y <= hi50), int(lo80 <= y <= hi80), score, now_iso))
    conn.executemany("INSERT INTO grades VALUES (?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    return len(rows)


def recent_scores(conn, model_name, h, since_iso):
    row = conn.execute("""SELECT COUNT(*), AVG(cover50), AVG(cover80) FROM grades
        WHERE model=? AND h=? AND issue_time>=?""", (model_name, h, since_iso)).fetchone()
    return {"n": row[0], "cover50": row[1], "cover80": row[2]}


def challenger_status(conn, champion_model, challenger_model, h, registered_iso):
    """Paired interval scores on non-overlapping windows since registration (prereg §7)."""
    pairs = pd.read_sql("""SELECT a.issue_time, a.interval_score AS champ, b.interval_score AS chal
        FROM grades a JOIN grades b ON a.issue_time=b.issue_time AND a.h=b.h
        WHERE a.model=? AND b.model=? AND a.h=? AND a.issue_time>=? ORDER BY a.issue_time""",
                        conn, params=(champion_model, challenger_model, h, registered_iso))
    if h == 24:
        pairs = pairs[pd.to_datetime(pairs["issue_time"]).dt.hour == 0]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "gain": None, "dm": None, "eligible": False}
    gain = 1 - pairs["chal"].mean() / pairs["champ"].mean()
    dm = m.diebold_mariano(pairs["chal"].to_numpy(), pairs["champ"].to_numpy())
    eligible = (n >= PROPOSAL_MIN_WINDOWS and gain >= PROPOSAL_MIN_GAIN
                and np.isfinite(dm["p"]) and dm["p"] < PROPOSAL_ALPHA and dm["t"] < 0)
    return {"n": n, "gain": float(gain), "dm": dm, "eligible": bool(eligible)}


def _fmt(price):
    return f"{price:,.0f}"


def _pct(x, digits=0):
    return "N/A" if x is None or not np.isfinite(x) else f"{x * 100:.{digits}f}%"


def build_message(issue, price, venue, bands, champion, scores, challengers):
    t_kst = pd.Timestamp(issue).tz_convert(KST)
    show = price if venue is None else venue["last"]
    label = "비트겟" if venue is not None else "바이낸스 종가"
    b4, b24 = bands["4"], bands["24"]

    def rng(b, key):
        return f"{_fmt(show * np.exp(b['lo' + key]))} ~ {_fmt(show * np.exp(b['hi' + key]))}"

    lines = [f"<b>₿ BTC 4h</b> · {t_kst:%m-%d %H:%M} KST",
             f"현재 {_fmt(show)} ({label})" + (
                 f" · 펀딩 {venue['funding_rate'] * 100:+.4f}%" if venue and venue.get("funding_rate") is not None else ""),
             f"안정 가격대(24h 50%) <b>{rng(b24, '50')}</b> · 중심 {_fmt(show * np.exp(b24['median']))}",
             f"4h 범위  50% {rng(b4, '50')} · 80% {rng(b4, '80')}",
             f"24h 범위 50% {rng(b24, '50')} · 80% {rng(b24, '80')}"]
    actions = champion["actions"]
    if not any(actions.values()):
        tr = champion["holdout_trades"]
        lines.append(f"롱/숏 제안 없음 — 과거 검증에서 비용 후 손실 "
                     f"(롱 {tr['long']['mean_net_pct']:+.2f}%, 숏 {tr['short']['mean_net_pct']:+.2f}%/회)")
    models = champion["models"]
    lines.append(f"범위 모델 4h {escape(models['4'])} · 24h {escape(models['24'])} (+자동보정)"
                 + (" · 기준선 수준" if "B0" in models.values() else ""))
    s4, s24 = scores["4"], scores["24"]
    if s4["n"]:
        lines.append(f"채점 최근7일 4h 80%적중 {_pct(s4['cover80'])} · 50% {_pct(s4['cover50'])} (n{s4['n']})"
                     + (f" | 24h 80% {_pct(s24['cover80'])} (n{s24['n']})" if s24["n"] else ""))
    else:
        lines.append("채점 대기 (첫 예측 결과는 4시간 뒤부터)")
    for c in challengers:
        st = c["status"]
        gain = "N/A" if st["gain"] is None else f"{st['gain'] * 100:+.1f}%"
        lines.append(f"도전자 {escape(c['model'])} {c['h']}h 점수개선 {gain} · {st['n']}/{PROPOSAL_MIN_WINDOWS}회")
    return "\n".join(lines)


def run(now=None, send=True, conn=None, klines=None, venue=None, champion=None, sender=None):
    now = pd.Timestamp.utcnow() if now is None else pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    if klines is None:
        data.refresh()
        with closing(data.connect()) as dconn:
            klines = data.load_klines(dconn)
    last_bar = klines.index[-1]
    issue = last_bar + pd.Timedelta(hours=1)
    if issue.hour % m.STEP_H != 0:
        raise RuntimeError(f"Newest closed bar {last_bar} is not a report bar; data stale or early run")
    if now - issue > pd.Timedelta(hours=1):
        raise RuntimeError(f"Data stale: newest report time {issue}, now {now}")
    if venue is None:
        try:
            venue = data.bitget_snapshot()
        except Exception:  # venue is display-only; never block the report on it
            venue = None
    persist = champion is None  # tests pass their own config and must not touch output/btc
    champion = champion or load_champion()
    own = conn is None
    conn = conn or connect_ledger()
    try:
        issue_iso, now_iso = _iso(issue), _iso(now)
        if conn.execute("SELECT 1 FROM reports WHERE issue_time=?", (issue_iso,)).fetchone():
            return {"issue": issue_iso, "skipped": "already_reported"}
        graded = grade(conn, klines, now_iso)
        price = float(klines["close"].iloc[-1])
        bands, rows = {}, []
        models = {(champion["models"][str(h)], h, "champion") for h in m.HORIZONS}
        models |= {(c["model"], c["h"], "challenger") for c in champion["challengers"]}
        for model_name, h, role in sorted(models):
            b = m.live_bands(klines, model_name, h)
            if role == "champion":
                bands[str(h)] = b
            rows.append((issue_iso, model_name, role, h, price, b["sigma"], b["median"], b["lo50"], b["hi50"],
                         b["lo80"], b["hi80"], b["level50"], b["level80"]))
        conn.executemany("INSERT INTO forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        since = _iso(issue - pd.Timedelta(days=7))
        scores = {str(h): recent_scores(conn, champion["models"][str(h)], h, since) for h in m.HORIZONS}
        challengers = []
        for c in champion["challengers"]:
            reg = c.get("registered_at")
            if reg is None:
                reg = c["registered_at"] = issue_iso
                conn.execute("INSERT OR IGNORE INTO attempt_events VALUES (?,?,?,?,?)",
                             (c["model"], c["h"], issue_iso, "registered", json.dumps({"champion": champion["models"][str(c["h"])]})))
                if persist:
                    CHAMPION.write_text(json.dumps(champion, indent=2))
            status = challenger_status(conn, champion["models"][str(c["h"])], c["model"], c["h"], reg)
            challengers.append({**c, "status": status})
        text = build_message(issue, price, venue, bands, champion, scores, challengers)
        silent = issue.hour in SILENT_UTC_HOURS
        result = {"ok": False, "reason": "not_sent"}
        if send:
            sender = sender or notify.send
            result = sender(text, silent=silent)
        payload = {"bands": bands, "scores": scores, "graded": graded, "venue": venue,
                   "challengers": challengers, "delivery": result}
        conn.execute("INSERT INTO reports VALUES (?,?,?,?,?,?,?,?,?)",
                     (issue_iso, now_iso, price, venue and venue["last"], venue and venue.get("funding_rate"),
                      json.dumps(payload, default=str), hashlib.sha256(text.encode()).hexdigest(),
                      int(bool(result.get("ok"))), int(silent)))
        for c in challengers:
            if c["status"]["eligible"] and not conn.execute(
                    "SELECT 1 FROM attempt_events WHERE challenger=? AND h=? AND event='proposed'",
                    (c["model"], c["h"])).fetchone():
                conn.execute("INSERT INTO attempt_events VALUES (?,?,?,?,?)",
                             (c["model"], c["h"], issue_iso, "proposed", json.dumps(c["status"], default=float)))
                if send:
                    sender(f"<b>₿ BTC 모델 교체 제안</b>\n도전자 {escape(c['model'])} {c['h']}h가 사전등록 기준 통과 "
                           f"(점수 {c['status']['gain'] * 100:+.1f}%, {c['status']['n']}회, p={c['status']['dm']['p']:.3f}).\n"
                           f"승인 시: python scripts/btc_report.py --promote {c['model']} --horizon {c['h']}")
        conn.commit()
        if send and not result.get("ok"):
            raise RuntimeError(f"BTC report recorded but Telegram delivery failed: {result.get('reason')}")
        return {"issue": issue_iso, "graded": graded, "message": text, "silent": silent, "delivery": result}
    finally:
        if own:
            conn.close()


def promote(model_name, h):
    """User-approved promotion (prereg §7.3). Logs the event; the old champion becomes a challenger."""
    champion = load_champion()
    key = str(h)
    old = champion["models"][key]
    champion["models"][key] = model_name
    champion["challengers"] = [c for c in champion["challengers"] if not (c["model"] == model_name and c["h"] == h)]
    champion["challengers"].append({"model": old, "h": h})
    with closing(connect_ledger()) as conn:
        conn.execute("INSERT INTO attempt_events VALUES (?,?,?,?,?)",
                     (model_name, h, _iso(pd.Timestamp.utcnow()), "promoted_by_user", json.dumps({"replaced": old})))
        conn.commit()
    CHAMPION.write_text(json.dumps(champion, indent=2))
    return champion
