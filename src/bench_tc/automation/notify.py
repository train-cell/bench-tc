"""
Completion Notifications & Webhooks (`--notify`, ID-26).

Hardened v2 safeguards:
  - Bound to explicit `run_id` with deduplication guard (`dedup_path`) so
    retried wrappers never spam duplicate notifications for the same run.
  - Strips sensitive trace/prompt/token patterns from notification bodies.
  - Supports `--dry-run` preview (`preview_notification`) without network calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import urllib.request
import uuid
from typing import Any, Dict, Optional

from bench_tc.core.manifest import atomic_write_json

_SENSITIVE_PATTERNS = (
    re.compile(r"(?i)(sk-[A-Za-z0-9_-]{12,}|Bearer\s+[A-Za-z0-9._-]{8,}|omlx-[A-Za-z0-9_-]{8,})"),
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
)


def sanitize_notification_text(text: str, max_len: int = 400) -> str:
    """Remove accidental tokens/keys/traces before sending any external webhook."""
    s = str(text or "")
    for pat in _SENSITIVE_PATTERNS:
        s = pat.sub("[REDACTED]", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:max_len]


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


def _dedup_key(target: str, run_id: str) -> str:
    return hashlib.sha256(f"{target}:{run_id}".encode("utf-8")).hexdigest()[:24]


def _check_and_mark_dedup(dedup_path: Optional[pathlib.Path], key: str, mark: bool = False) -> bool:
    """Return True if already sent; when `mark=True`, record key atomically."""
    if not dedup_path:
        return False
    seen: list[str] = []
    if dedup_path.exists():
        try:
            seen = list(json.loads(dedup_path.read_text(encoding="utf-8")).get("sent_keys") or [])
        except Exception:
            seen = []
    if key in seen:
        return True
    if mark:
        seen.append(key)
        atomic_write_json(dedup_path, {"sent_keys": seen[-500:]})
    return False


def preview_notification(
    target: str,
    title: str,
    body: str,
    *,
    run_id: Optional[str] = None,
    image_path: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Return structured dry-run preview of sanitized notification payload."""
    t = (target or "").strip()
    kind = t.split(":", 1)[0].lower() if ":" in t else t.lower()
    return {
        "dry_run": True,
        "target_kind": kind,
        "run_id": run_id,
        "title": sanitize_notification_text(title, max_len=120),
        "body": sanitize_notification_text(body, max_len=360),
        "has_image": bool(image_path and pathlib.Path(image_path).exists()),
    }


def send_notification(
    target: str,
    title: str,
    body: str,
    *,
    image_path: Optional[pathlib.Path] = None,
    timeout: float = 15.0,
    dry_run: bool = False,
    run_id: Optional[str] = None,
    dedup_path: Optional[pathlib.Path] = None,
) -> bool:
    """Deliver sanitized, deduplicated benchmark completion notification; returns True on success."""
    t = (target or "").strip()
    if not t:
        return False

    clean_title = sanitize_notification_text(title, max_len=120)
    clean_body = sanitize_notification_text(body, max_len=360)
    if run_id and run_id not in clean_title and run_id not in clean_body:
        clean_body = f"[run:{run_id}] {clean_body}"[:360]

    dkey = _dedup_key(t, run_id) if run_id else ""
    if dkey and _check_and_mark_dedup(dedup_path, dkey, mark=False):
        return True  # Deduplicated: already delivered for this run_id

    sent = False
    if t.lower() == "macos":
        if dry_run:
            return True
        if platform.system() != "Darwin":
            return False
        safe_title = clean_title.replace('"', "'")
        safe_body = clean_body.replace('"', "'")[:240]
        r = subprocess.run(
            ["osascript", "-e", f'display notification "{safe_body}" with title "{safe_title}"'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        sent = (r.returncode == 0)
    elif t.lower().startswith("discord:"):
        url = t.split(":", 1)[1].strip()
        if dry_run:
            return bool(url)
        if image_path and pathlib.Path(image_path).exists():
            payload_json = json.dumps({"content": f"**{clean_title}**\n{clean_body}"})
            ctype, raw = _encode_multipart({"payload_json": payload_json}, "file", pathlib.Path(image_path))
        else:
            ctype = "application/json"
            raw = json.dumps({"content": f"**{clean_title}**\n{clean_body}"}).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": ctype, "User-Agent": "bench-tc"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            sent = 200 <= resp.status < 300
    elif t.lower().startswith("slack:"):
        url = t.split(":", 1)[1].strip()
        if dry_run:
            return bool(url)
        raw = json.dumps({"text": f"*{clean_title}*\n{clean_body}"}).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            sent = 200 <= resp.status < 300
    elif t.lower().startswith("telegram"):
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        if dry_run:
            return True
        if not token or not chat_id:
            return False
        if image_path and pathlib.Path(image_path).exists():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            ctype, raw = _encode_multipart({"chat_id": chat_id, "caption": f"{clean_title}\n{clean_body}"[:1000]}, "photo", pathlib.Path(image_path))
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            ctype = "application/json"
            raw = json.dumps({"chat_id": chat_id, "text": f"{clean_title}\n{clean_body}"}).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            sent = 200 <= resp.status < 300
    else:
        raise ValueError(f"Unsupported notification target '{target}'. Use macos | discord:<url> | slack:<url> | telegram.")

    if sent and dkey:
        _check_and_mark_dedup(dedup_path, dkey, mark=True)
    return sent
