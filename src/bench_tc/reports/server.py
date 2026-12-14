"""
Lightweight Read-Only Local Runs Dashboard Server (`bench-tc serve`, ID-06).

Pure Python stdlib `ThreadingHTTPServer` serving:
  - `/`                          : Dashboard index listing all runs with scores & links
  - `/api/runs`                  : JSON listing of runs and model headline scores
  - `/runs/<run_id>/<artifact>`  : Static serving of report.html, leaderboard.md, social/*.png|svg
"""
from __future__ import annotations

import html as html_lib
import http.server
import json
import mimetypes
import pathlib
from typing import Any, Dict, List


def scan_runs(runs_dir: pathlib.Path) -> List[Dict[str, Any]]:
    root = pathlib.Path(runs_dir)
    out: List[Dict[str, Any]] = []
    if not root.is_dir():
        return out
    for res_p in sorted(root.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(res_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rel = res_p.parent.relative_to(root).as_posix()
        models = [
            {
                "model": m.get("model"),
                "composite": (m.get("summary") or {}).get("indices", {}).get("composite"),
                "backend": m.get("backend"),
            }
            for m in (doc.get("models") or [])
        ]
        out.append({
            "run_id": doc.get("run_id") or res_p.parent.name,
            "rel_path": rel,
            "has_report": (res_p.parent / "report.html").exists(),
            "has_social": (res_p.parent / "social").is_dir(),
            "models": models,
        })
    return out


def create_runs_server(runs_dir: pathlib.Path, host: str = "127.0.0.1", port: int = 8765) -> http.server.ThreadingHTTPServer:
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
                cards = []
                for r in runs:
                    m_txt = ", ".join(f"{html_lib.escape(str(m['model']))} ({m['composite']})" for m in r["models"][:4])
                    rep_lnk = f'<a href="/runs/{html_lib.escape(r["rel_path"])}/report.html" style="color:#38bdf8">Open Interactive Report</a>' if r["has_report"] else "No HTML report"
                    cards.append(
                        f'<div style="background:#111a2e;border:1px solid #334155;border-radius:10px;padding:14px;margin:10px 0">'
                        f'<div style="font-size:16px;font-weight:700;color:#f1f5f9">{html_lib.escape(r["run_id"])}</div>'
                        f'<div style="color:#94a3b8;font-size:13px;margin:4px 0">{m_txt}</div>'
                        f'<div>{rep_lnk}</div></div>'
                    )
                page = (
                    "<!doctype html><meta charset='utf-8'><title>bench-tc Local Runs Explorer</title>"
                    "<body style='background:#0b1220;color:#e2e8f0;font-family:ui-sans-serif,system-ui,sans-serif;padding:28px;max-width:960px;margin:auto'>"
                    "<h1 style='color:#38bdf8'>bench-tc — Local Runs Explorer</h1>"
                    f"<p style='color:#94a3b8'>{len(runs)} run(s) discovered in <code>{html_lib.escape(str(root))}</code></p>"
                    + ("".join(cards) or "<p>No runs found yet. Run <code>bench-tc auto</code> first.</p>")
                    + "</body>"
                ).encode("utf-8")
                self._send(200, "text/html; charset=utf-8", page)
                return
            if path_part.startswith("/runs/"):
                rel = path_part[len("/runs/"):].lstrip("/")
                target = (root / rel).resolve()
                if not str(target).startswith(str(root)) or not target.is_file():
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
    print(f"[SERVE] bench-tc local explorer running at http://{host}:{actual_port}/ (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[SERVE] stopped.")
    finally:
        srv.server_close()
    return 0
