"""
Strict Loopback Read-Only Local Runs Dashboard Server (`bench-tc serve`, ID-06, v2).

Security & UX upgrades:
  - Strictly binds ONLY to loopback addresses (`127.0.0.1`, `localhost`, `::1`)
    unless `allow_remote=True` is explicitly requested (prevents accidental LAN exposure).
  - Scans BOTH quality runs (`results.json`) AND speed runs (`speed_results.json`),
    grouped by `protocol_version` (isolating legacy history cleanly).
  - Editorial light theme matching `editorial_report.py` & `speed_report.py`.
"""
from __future__ import annotations

import collections
import html as html_lib
import http.server
import ipaddress
import json
import mimetypes
import pathlib
from typing import Any, Dict, List


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def scan_runs(runs_dir: pathlib.Path) -> List[Dict[str, Any]]:
    root = pathlib.Path(runs_dir)
    out: List[Dict[str, Any]] = []
    if not root.is_dir():
        return out

    # Quality runs
    for res_p in sorted(root.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(res_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rel = res_p.parent.relative_to(root).as_posix()
        proto = str(doc.get("protocol_version") or doc.get("version") or "legacy_unversioned")
        models = [
            {
                "model": m.get("model"),
                "composite": (m.get("summary") or {}).get("indices", {}).get("composite"),
                "backend": m.get("backend"),
                "scored": (m.get("summary") or {}).get("scored_tasks"),
            }
            for m in (doc.get("models") or [])
        ]
        out.append({
            "kind": "quality",
            "run_id": doc.get("run_id") or res_p.parent.name,
            "protocol_version": proto,
            "rel_path": rel,
            "has_report": (res_p.parent / "report.html").exists(),
            "has_social": (res_p.parent / "social").is_dir(),
            "models": models,
        })

    # Local speed runs
    for sp_p in sorted(root.rglob("speed_results.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(sp_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rel = sp_p.parent.relative_to(root).as_posix()
        hl = doc.get("headline") or {}
        out.append({
            "kind": "speed",
            "run_id": doc.get("run_id") or sp_p.parent.name,
            "protocol_version": f"speed-{doc.get('speed_suite_version', '1.0.0')}",
            "rel_path": rel,
            "has_report": (sp_p.parent / "speed_report.html").exists(),
            "has_social": False,
            "models": [{
                "model": doc.get("model"),
                "ttft_p50_ms": hl.get("ttft_p50_ms"),
                "decode_tps_p50": hl.get("per_request_decode_tps_p50") or hl.get("per_request_decode_tps_proxy_p50"),
                "validity_status": doc.get("validity_status"),
            }],
        })
    return out


def create_runs_server(
    runs_dir: pathlib.Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    allow_remote: bool = False,
) -> http.server.ThreadingHTTPServer:
    if not allow_remote and not _is_loopback_host(host):
        raise ValueError(f"Refusing to bind read-only dashboard to non-loopback host '{host}'. Use 127.0.0.1 or localhost.")
    root = pathlib.Path(runs_dir).resolve()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def _send(self, code: int, ctype: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path_part = self.path.split("?", 1)[0]
            if path_part == "/api/runs":
                payload = json.dumps({"runs": scan_runs(root)}, indent=2).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
                return
            if path_part in ("/", "/index.html"):
                runs = scan_runs(root)
                grouped: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
                for r in runs:
                    grouped[str(r.get("protocol_version") or "unknown")].append(r)

                sections = []
                for proto_key, items in grouped.items():
                    cards = []
                    for r in items:
                        if r["kind"] == "speed":
                            m0 = (r["models"] or [{}])[0]
                            m_txt = f"{html_lib.escape(str(m0.get('model')))} · TTFT {m0.get('ttft_p50_ms')} ms · Decode {m0.get('decode_tps_p50')} tok/s ({m0.get('validity_status')})"
                            rep_lnk = f'<a href="/runs/{html_lib.escape(r["rel_path"])}/speed_report.html">Open Speed Report</a>' if r["has_report"] else "JSON only"
                        else:
                            m_txt = ", ".join(f"{html_lib.escape(str(m['model']))} ({m['composite']})" for m in r["models"][:4])
                            rep_lnk = f'<a href="/runs/{html_lib.escape(r["rel_path"])}/report.html">Open Editorial Report</a>' if r["has_report"] else "No HTML report"
                        cards.append(
                            f'<div class="card"><div class="title">{html_lib.escape(r["run_id"])} '
                            f'<span class="tag">{html_lib.escape(r["kind"])}</span></div>'
                            f'<div class="meta">{m_txt}</div><div>{rep_lnk}</div></div>'
                        )
                    sections.append(f'<h2>Protocol: <code>{html_lib.escape(proto_key)}</code> ({len(items)})</h2>{"".join(cards)}')

                page = (
                    "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                    "<title>bench-tc Local Runs Explorer</title>"
                    "<style>body{background:#fcfcf8;color:#142734;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;padding:24px 18px;max-width:980px;margin:auto}"
                    "h1{color:#112e3e;border-bottom:2px solid #112e3e;padding-bottom:8px}h2{color:#112e3e;font-size:17px;margin-top:24px}"
                    ".card{background:#fff;border:1px solid #d6d8d2;border-left:4px solid #00634f;border-radius:10px;padding:13px 16px;margin:10px 0}"
                    ".title{font-weight:700;font-size:15px}.meta{color:#4a5d6a;font-size:13px;margin:4px 0 6px}"
                    ".tag{background:#f4f3ec;color:#112e3e;padding:2px 7px;border-radius:999px;font-size:11px;font-family:monospace;margin-left:6px}"
                    "a{color:#00634f;font-weight:600}</style></head><body>"
                    "<h1>bench-tc — Local Runs Explorer (Loopback Read-Only)</h1>"
                    f"<p style='color:#4a5d6a'>{len(runs)} run(s) grouped by protocol version in <code>{html_lib.escape(str(root))}</code></p>"
                    + ("".join(sections) or "<p>No runs found yet. Try <code>bench-tc speed</code> or <code>bench-tc run</code>.</p>")
                    + "</body></html>"
                ).encode("utf-8")
                self._send(200, "text/html; charset=utf-8", page)
                return
            if path_part.startswith("/runs/"):
                rel = path_part[len("/runs/"):].lstrip("/")
                target = (root / rel).resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    self._send(404, "text/plain", b"Not Found")
                    return
                if not target.is_file():
                    self._send(404, "text/plain", b"Not Found")
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                self._send(200, ctype, target.read_bytes())
                return
            self._send(404, "text/plain", b"Not Found")

    return http.server.ThreadingHTTPServer((host, port), _Handler)


def cmd_serve(runs_dir: pathlib.Path, host: str = "127.0.0.1", port: int = 8765) -> int:
    srv = create_runs_server(runs_dir, host=host, port=port)
    actual_port = srv.server_address[1]
    print(f"[SERVE] bench-tc local loopback explorer at http://{host}:{actual_port}/ (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[SERVE] stopped.")
    finally:
        srv.server_close()
    return 0
