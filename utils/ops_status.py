"""Read-only operational coverage beyond signal/data freshness."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parent.parent
RECORD_ONLY_CHECKS = {"AUDIT_RUNTIME", "EXECUTION_DIAGNOSTICS", "VENUE_OBSERVATION"}
NOTICE_QUIET = timedelta(hours=6)
SERVICE_FOR_CHECK = {
    "SUPERVISOR": "xsec-experiment-supervisor.service",
    "BACKUP": "xsec-experiment-supervisor.service",
    "REGIME_BACKUP": "xsec-experiment-supervisor.service",
    "ROTATION_BACKUP": "xsec-experiment-supervisor.service",
    "FORECAST_BACKUP": "xsec-experiment-supervisor.service",
    "DB_BACKUP": "xsec-backup.service",
    "EVIDENCE_OFFHOST": "xsec-evidence-offhost.service",
    "BTC_REPORT": "xsec-btc-report.service",
}


def _recent_notice(stamp, now):
    try:
        return timedelta(0) <= now - datetime.fromisoformat(stamp) < NOTICE_QUIET
    except (TypeError, ValueError):
        return False


def _load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _last_db_backup(log_path):
    """UTC time of the newest successful crypto DB snapshot recorded by scripts/backup_db.sh."""
    try:
        lines = log_path.read_text(errors="replace").splitlines()[-400:]
    except OSError:
        return None
    for line in reversed(lines):
        match = re.search(r"\] ok: .*crypto_data_(\d{8}T\d{6}Z)_", line)
        if match:
            return datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).isoformat()
    return None


def _last_btc_report(path):
    """Newest BTC 4h report row: when it was recorded and whether Telegram confirmed it."""
    import sqlite3
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        try:
            row = conn.execute("SELECT created_at, sent FROM reports ORDER BY issue_time DESC LIMIT 1").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return {"checked_at": row[0], "sent": bool(row[1])} if row else {}


def operational_checks(root=ROOT, now=None, secondary=None):
    root = Path(root)
    now = now or datetime.now(timezone.utc)
    secondary = Path(secondary) if secondary is not None else root / "output/prospective_backups"
    rows = []
    for name, path in (("DISK", root), ("BACKUP_DISK", secondary)):
        try:
            free = shutil.disk_usage(path).free / 1024**3
            rows.append({"check": name, "status": "OK" if free >= 5 else "FAIL",
                         "detail": f"{free:.2f} GiB available; 5 GiB reserve required"})
        except OSError:
            rows.append({"check": name, "status": "FAIL", "detail": "storage unavailable"})
    state = _load(root / "output/experiment_supervision/status.json")
    pub = _load(root / "output/dashboard_publication/status.json")
    checks = [
        ("SUPERVISOR", state, "checked_at", 30, not state.get("errors")),
        ("BACKUP", state, "checked_at", 30, (state.get("backup") or {}).get("restore_verified") is True),
        ("PUBLICATION", pub, "checked_at", 90, pub.get("status") == "published"),
    ]
    # Daily jobs: a missed or failing run must surface within ~30 h, not after 20 silent days.
    if (root / "logs/backup.log").exists():
        checks.append(("DB_BACKUP", {"checked_at": _last_db_backup(root / "logs/backup.log")}, "checked_at", 1800, True))
    if (root / "output/evidence_offhost/status.json").exists():
        offhost = _load(root / "output/evidence_offhost/status.json")
        checks.append(("EVIDENCE_OFFHOST", offhost, "checked_at", 1800, offhost.get("ok") is True))
    if (root / "output/regime_observation/ledger.sqlite").exists():
        checks.append(("REGIME_BACKUP", state, "checked_at", 30,
                       (state.get("regime_backup") or {}).get("restore_verified") is True))
    if (root / "output/rotation_pilot/ledger.sqlite").exists():
        pilot = _load(root / "output/rotation_pilot/summary.json")
        checks.append(("ROTATION_PILOT", pilot, "checked_at", 30,
                       pilot.get("status") in ("observing", "insufficient_evidence", "policy_not_exercised",
                                               "pilot_complete_not_confirmatory")))
        checks.append(("ROTATION_BACKUP", state, "checked_at", 30,
                       (state.get("rotation_backup") or {}).get("restore_verified") is True))
    if (root / "output/forecast_audit/ledger.sqlite").exists():
        audit = _load(root / "output/forecast_audit/summary.json")
        checks.append(("FORECAST_AUDIT", audit, "checked_at", 30, audit.get("status") == "monitoring"))
        checks.append(("VENUE_OBSERVATION", audit, "checked_at", 30,
                       audit.get("venue", {}).get("status") == "observing"))
        checks.append(("FORECAST_BACKUP", state, "checked_at", 30,
                       (state.get("forecast_backup") or {}).get("restore_verified") is True))
        if audit.get("execution"):
            checks.append(("EXECUTION_DIAGNOSTICS", audit, "checked_at", 30,
                           audit["execution"].get("status") == "observing"))
        if audit.get("selection", {}).get("status") == "recorded":
            checks.append(("SELECTION_TRACE", audit, "checked_at", 30,
                           audit["selection"].get("replay_matches") is True and audit["selection"].get("report_matches") is True))
        elif audit.get("selection", {}).get("status") == "error":
            checks.append(("SELECTION_TRACE", audit, "checked_at", 30, False))
        if audit.get("timings"):
            timing = audit["timings"]
            checks.append(("AUDIT_RUNTIME", audit, "checked_at", 30,
                           timing.get("capture_seconds", float("inf")) <= 60 and timing.get("total_seconds", float("inf")) <= 120))
        acceptance = state.get("operating_acceptance") or {}
        closed = acceptance.get("closed")
        if closed:
            try:
                overdue = (now - datetime.fromisoformat(closed["closed_at"])).total_seconds() > 1800
            except (KeyError, ValueError, TypeError):
                overdue = True
            if overdue:
                checks.append(("OPERATING_PUBLICATION", state, "checked_at", 30,
                               (acceptance.get("publication") or {}).get("status") == "verified"))
    btc_ledger = root / "output/btc/ledger.sqlite"
    if btc_ledger.exists():  # 4h cadence + one missed slot of slack
        last = _last_btc_report(btc_ledger)
        checks.append(("BTC_REPORT", last, "checked_at", 300, last.get("sent") is True))
    for name, doc, key, max_minutes, good in checks:
        try:
            age = (now - datetime.fromisoformat(doc[key])).total_seconds() / 60
            status = "OK" if good and 0 <= age <= max_minutes else "FAIL"
            detail = f"last check {age:.1f} min ago; {'verified' if good else 'failed'}"
            if name == "BACKUP" and (state.get("backup") or {}).get("mode") == "same_disk":
                detail += "; same-disk recovery only, disk failure not protected"
        except (KeyError, TypeError, ValueError):
            status, detail = "FAIL", "missing or invalid status"
        rows.append({"check": name, "status": status, "detail": detail})
    return rows


def notify_operations(root=ROOT, now=None, secondary=None, sender=None):
    from utils.experiment_supervisor import _write
    from utils.run_lock import run_lock
    from utils.telegram import send_message

    root = Path(root)
    now = now or datetime.now(timezone.utc)
    with run_lock("operations_notice", lock_dir=str(root / "logs/locks")):
        checks = operational_checks(root, now, secondary)
        failed = sorted(row["check"] for row in checks if row["status"] != "OK")
        folder = root / "output/operations_notices"
        previous = _load(folder / "latest.json")
        notify_failed = sorted(set(failed) - RECORD_ONLY_CHECKS)
        # Preserve acknowledged incidents across upgrades and partial recovery.
        legacy_active = previous.get("failed", []) if previous.get("acknowledged") else []
        active = set(previous.get("notified_active", legacy_active)) & set(notify_failed)
        last_notified = dict(previous.get("last_notified") or {})
        if "notified_active" not in previous and previous.get("acknowledged"):
            last_notified.update({check: previous.get("checked_at") for check in active})
        services = _load(root / "output/unit_failures/state.json")
        for check in notify_failed:
            stamp = services.get(SERVICE_FOR_CHECK.get(check))
            if _recent_notice(stamp, now):
                active.add(check)
                last_notified[check] = stamp
        due = [check for check in notify_failed
               if check not in active and not _recent_notice(last_notified.get(check), now)]
        event = {"checked_at": now.isoformat(), "failed": failed, "notify_failed": notify_failed,
                 "notified_active": sorted(active), "last_notified": last_notified,
                 "acknowledged": False,
                 "telegram_state": "pending" if due else "rate_limited" if set(notify_failed) - active else "recorded_only"}
        _write(folder / "latest.json", event)
        if not due:
            if previous.get("failed") != failed or previous.get("telegram_state") != event["telegram_state"]:
                _write(folder / (now.strftime("%Y%m%dT%H%M%S%f") + ".json"), event)
            return True
        # Only new critical categories leave the server; research diagnostics and
        # recovery stay in the operational record instead of generating chatter.
        message = "<b>xsec 운영 점검</b>\n확인 필요: " + ", ".join(due)
        message += '\n정기 코인 보고와 별도 상태입니다.\n<a href="https://soccz.github.io/projects/xsec-alpha/dashboard/">대시보드</a>'
        if secondary is None:
            message += "\n동일 디스크 복구용 사본을 사용합니다. 디스크 자체 고장에는 대비되지 않습니다."
        event["acknowledged"] = bool((sender or send_message)(message))
        event["telegram_state"] = "sent" if event["acknowledged"] else "pending"
        if event["acknowledged"]:
            event["notified_active"] = sorted(active | set(due))
            event["last_notified"].update({check: now.isoformat() for check in due})
        _write(folder / "latest.json", event)
        _write(folder / (now.strftime("%Y%m%dT%H%M%S%f") + ".json"), event)
        return event["acknowledged"]
