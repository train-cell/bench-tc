"""
Completion Notifications & Webhooks (`--notify`, ID-26).

Supports:
  - `macos`                : native macOS Notification Center via `osascript`
  - `discord:<webhook_url>`: Discord webhook (multipart/form-data PNG attachment when image_path provided)
  - `slack:<webhook_url>`  : Slack Incoming Webhook JSON payload
  - `telegram`             : Telegram Bot API (`TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`)
"""
from __future__ import annotations

import json
import os
import pathlib
import platform
import subprocess
import urllib.request
import uuid
from typing import Optional


def _encode_multipart(fields: dict[str, str], file_field: str, file_path: pathlib.Path) -> tuple[str, bytes]:
    boundary = f"----BenchTC{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    data = file_path.read_bytes()
    chunks.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{file_field}\"; filename=\"{file_path.name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8")
        + data
        + b"\r\n"
    )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def send_notification(
    target: str,
    title: str,
    body: str,
    *,
    image_path: Optional[pathlib.Path] = None,
    timeout: float = 15.0,
    dry_run: bool = False,
) -> bool:
    """Deliver benchmark completion notification; returns True on success."""
    t = (target or "").strip()
    if not t:
        return False

    if t.lower() == "macos":
        if dry_run:
            return True
        if platform.system() != "Darwin":
            return False
        safe_title = title.replace('"', "'")
        safe_body = body.replace('"', "'")[:240]
        r = subprocess.run(
            ["osascript", "-e", f'display notification "{safe_body}" with title "{safe_title}"'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        return r.returncode == 0

    if t.lower().startswith("discord:"):
        url = t.split(":", 1)[1].strip()
        if dry_run:
            return bool(url)
        if image_path and pathlib.Path(image_path).exists():
            payload_json = json.dumps({"content": f"**{title}**\n{body}"})
            ctype, raw = _encode_multipart({"payload_json": payload_json}, "file", pathlib.Path(image_path))
        else:
            ctype = "application/json"
            raw = json.dumps({"content": f"**{title}**\n{body}"}).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": ctype, "User-Agent": "bench-tc"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300

    if t.lower().startswith("slack:"):
        url = t.split(":", 1)[1].strip()
        if dry_run:
            return bool(url)
        raw = json.dumps({"text": f"*{title}*\n{body}"}).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300

    if t.lower().startswith("telegram"):
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        if dry_run:
            return True
        if not token or not chat_id:
            return False
        if image_path and pathlib.Path(image_path).exists():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            ctype, raw = _encode_multipart({"chat_id": chat_id, "caption": f"{title}\n{body}"[:1000]}, "photo", pathlib.Path(image_path))
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            ctype = "application/json"
            raw = json.dumps({"chat_id": chat_id, "text": f"{title}\n{body}"}).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300

    raise ValueError(f"Unsupported notification target '{target}'. Use macos | discord:<url> | slack:<url> | telegram.")
