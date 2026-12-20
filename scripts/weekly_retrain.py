#!/usr/bin/env python3
"""Registered weekly 6h retraining procedure (docs/prereg/coin_short_v3.md amendment 1).

Runs exactly `retrain_pipeline.py --horizons 6 --min-delta 0`, then reports the outcome to
Telegram (promotion, rejection or release failure). Run by xsec-retrain-weekly.timer.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROCEDURE = ["--horizons", "6", "--min-delta", "0"]
HISTORY = ROOT / "output" / "retrain_history.json"


def summarize(entry):
    result = (entry.get("results") or {}).get("6") or {}
    if entry.get("release_error"):
        return f"6h 재학습: 판정 통과했지만 반영 실패 — 운영 모델 유지 ({entry['release_error'][:120]})"
    if result.get("promoted"):
        return (f"6h 모델 교체 (주간 절차): 홀드아웃 IC {result.get('old_ic')} → {result.get('new_ic')} "
                f"(Δ{result.get('delta'):+.4f}). v3 검증은 이어서 집계")
    if result:
        return (f"6h 재학습: 교체 안 함 — 후보 IC {result.get('new_ic')} < 현행 {result.get('old_ic')} "
                f"(기준 Δ≥0)")
    return f"6h 재학습: 결과 없음 (status={entry.get('status')})"


def main():
    before = len(json.loads(HISTORY.read_text())) if HISTORY.exists() else 0
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "retrain_pipeline.py"), *PROCEDURE], cwd=ROOT)
    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    message = summarize(history[-1]) if len(history) > before else f"6h 재학습: 기록 없음 (exit {proc.returncode})"
    from btc.notify import send
    send(f"<b>xsec 주간 재학습</b>\n{message}")
    print(message)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
