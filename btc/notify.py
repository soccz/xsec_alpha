"""Telegram delivery for the BTC report, with optional silent (no-sound) notifications.

Kept separate from utils/telegram.py on purpose: that module is in the live coin
pipeline's import chain, where an edit deploys instantly. Same bot credentials.
"""
import os
import time

import requests


def send(text, silent=False, token=None, chat_id=None):
    token = token if token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
    chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return {"ok": False, "reason": "not_configured"}
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "HTML",
               "disable_web_page_preview": True, "disable_notification": bool(silent)}
    for attempt in range(3):
        try:
            resp = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json=payload,
                                 timeout=(3.05, 10))
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if resp.status_code == 200 and body.get("ok") is True:
                return {"ok": True, "message_id": (body.get("result") or {}).get("message_id")}
            if resp.status_code != 429 and resp.status_code < 500:
                return {"ok": False, "reason": f"rejected_{resp.status_code}"}
        except (requests.RequestException, ValueError):
            pass  # never log the exception text: the URL contains the bot token
        time.sleep(2 ** attempt)
    return {"ok": False, "reason": "unconfirmed"}
