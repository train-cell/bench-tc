"""TDD acceptance tests for Wave 3 (ID-19, ID-20, ID-21, ID-23, ID-26, ID-27)."""
from __future__ import annotations

import http.server
import json
import pathlib
import threading
import xml.etree.ElementTree as ET
from typing import Any

from PIL import Image

from bench_tc import cli as bench_cli
from bench_tc import runner as w6


def _write_two_model_results(run_dir: pathlib.Path) -> pathlib.Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    pillars = list(w6.ALL_16_PILLARS)

    def _mk(model: str, backend: str, bias: int, cost: float, tps: float) -> dict[str, Any]:
        tasks = []
        for idx, pid in enumerate(pillars):
            for k in range(2):
                ok = ((idx + k) % 10) < bias
                tasks.append({
                    "task_id": f"{pid}_t{k+1:02d}",
                    "pillar": pid,
                    "pass_at_1": 1.0 if ok else 0.0,
                    "partial_score": 1.0 if ok else 0.2,
                    "ttft_s": 0.42,
                    "decode_tps": tps,
                    "peak_footprint_gb": 18.5 if cost == 0 else 0.0,
                    "prompt_tokens": 1200,
                    "completion_tokens": 420,
                    "estimated_cost_usd": cost,
                    "failure_reason": "none" if ok else "wrong_answer",
                    "details": "ok" if ok else "expected 42",
                })
        return {
            "model": model,
            "backend": backend,
            "metadata": {
                "engine": "oMLX" if cost == 0 else "OpenAI API",
                "quantization": "MLX 6-bit" if cost == 0 else "cloud-api",
                "hardware_label": "Apple M5 Max 128GB",
            },
            "summary": w6.compute_all_indices(tasks),
            "tasks": tasks,
        }

    payload = {
        "run_id": run_dir.name,
        "version": "5.0.0",
        "seed": 42,
        "seed_label": "2026-W50 (Uncontaminated Weekly)",
        "hardware": {"chip": "Apple M5 Max", "ram_gb": 128.0, "os_name": "darwin"},
        "models": [
            _mk("Qwen4-35B-A3B-oQ6e-mtp", "omlx", 7, 0.0, 96.0),
            _mk("gpt-5.2", "frontier_openai", 9, 0.02, 65.0),
        ],
    }
    p = run_dir / "results.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def test_id19_social_media_graph_and_card_studio(tmp_path: pathlib.Path) -> None:
    """ID-19: export-social generates retina 1600x900 PNGs + valid SVGs across themes & aspects."""
    from bench_tc.reports.social_cards import export_social_pack

    run_dir = tmp_path / "run_social"
    _write_two_model_results(run_dir)
    out = tmp_path / "social_out"
    res = export_social_pack(run_dir, out, theme="dark", formats=("png", "svg"), aspect="16x9")
    assert len(res["files"]) >= 8  # at least 4-5 cards x 2 formats

    for name in ("card_1_overview_radar", "card_2_leaderboard", "card_3_pareto", "card_4_pillar_heatmap", "card_5_versus_battle"):
        png_p = out / f"{name}.png"
        svg_p = out / f"{name}.svg"
        assert png_p.exists() and png_p.stat().st_size > 5000, f"Missing/tiny {png_p}"
        assert svg_p.exists() and svg_p.stat().st_size > 1000, f"Missing/tiny {svg_p}"
        with Image.open(png_p) as im:
            assert im.size == (1600, 900), f"{name}.png wrong dimensions: {im.size}"
        ET.parse(svg_p)  # strictly valid XML

    # Also test light theme + CLI command
    out_light = tmp_path / "social_light"
    assert bench_cli.main(["export-social", str(run_dir), "--out-dir", str(out_light), "--theme", "light", "--aspect", "carousel"]) == 0
    with Image.open(out_light / "card_1_overview_radar.png") as im2:
        assert im2.size == (1080, 1350)


def test_id23_versus_head_to_head_and_battle_card(tmp_path: pathlib.Path) -> None:
    """ID-23: bench-tc versus compares 2 models, outputs McNemar verdict + battle card PNG/SVG."""
    run_dir = tmp_path / "run_vs"
    res_p = _write_two_model_results(run_dir)
    out = tmp_path / "vs_out"
    rc = bench_cli.main(["versus", "Qwen4-35B-A3B-oQ6e-mtp", "gpt-5.2", "--from-results", str(res_p), "--out-dir", str(out)])
    assert rc == 0
    assert (out / "versus.md").exists()
    assert (out / "battle_card.png").exists()
    assert (out / "battle_card.svg").exists()
    md = (out / "versus.md").read_text(encoding="utf-8")
    assert "McNemar" in md and "gpt-5.2" in md and "Qwen4-35B-A3B-oQ6e-mtp" in md


def test_id27_one_command_share_pack(tmp_path: pathlib.Path) -> None:
    """ID-27: bench-tc share produces tweet (<=280 chars), thread, Reddit MD, badge & PNG cards."""
    run_dir = tmp_path / "run_share"
    _write_two_model_results(run_dir)
    rc = bench_cli.main(["share", str(run_dir)])
    assert rc == 0
    sp = run_dir / "share_pack"
    tweet = (sp / "x_post.txt").read_text(encoding="utf-8").strip()
    thread = (sp / "x_thread.txt").read_text(encoding="utf-8")
    reddit = (sp / "reddit_post.md").read_text(encoding="utf-8")
    badge = (sp / "readme_badge.md").read_text(encoding="utf-8")
    assert 40 < len(tweet) <= 280, f"Tweet length out of bounds ({len(tweet)}): {tweet}"
    assert "1/" in thread and "2/" in thread
    assert "|" in reddit and "Composite" in reddit
    assert "img.shields.io/badge/bench--tc" in badge
    assert (sp / "cards" / "card_1_overview_radar.png").exists()


def test_id20_and_id21_auto_runner_sweep_and_watcher(tmp_path: pathlib.Path) -> None:
    """ID-20 & ID-21: Zero-config auto discovery plan, overnight sweep queue & model watcher."""
    from bench_tc.automation.autonomous import build_auto_plan
    from bench_tc.automation.sweep import watch_for_new_models

    # Mock live local server
    class _LiveHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "auto-local-8b-q6", "max_model_len": 131072}]}).encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LiveHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}/v1"
        plan = build_auto_plan(extra_base_url=base, budget="10m")
        assert any(m["id"] == "auto-local-8b-q6" for m in plan["selected_models"])
        assert plan["budget_seconds"] == 600.0

        # Watcher detects new checkpoint file once, then skips on second scan
        wdir = tmp_path / "weights"
        wdir.mkdir()
        (wdir / "model_v1.safetensors").write_bytes(b"weights")
        state = tmp_path / "watch_state.json"
        seen1 = watch_for_new_models(weights_dir=wdir, state_file=state)
        seen2 = watch_for_new_models(weights_dir=wdir, state_file=state)
        assert "model_v1.safetensors" in seen1
        assert seen2 == []

        # CLI dry-runs
        assert bench_cli.main(["auto", "--base-url", base, "--budget", "5m", "--dry-run"]) == 0
        qfile = tmp_path / "queue.txt"
        qfile.write_text("gpt-5.2\nclaude-sonnet-4-5\n", encoding="utf-8")
        assert bench_cli.main(["sweep", "--models-file", str(qfile), "--profile", "quick", "--dry-run"]) == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_id26_completion_notifications_webhook_and_macos(tmp_path: pathlib.Path) -> None:
    """ID-26: Discord/Slack webhook POST + dry-run macOS notification."""
    from bench_tc.automation.notify import send_notification

    received = []

    class _HookHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n)
            received.append((self.headers.get("Content-Type", ""), body))
            self.send_response(204)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HookHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Plain JSON webhook
        ok1 = send_notification(f"slack:http://127.0.0.1:{port}/hook", "bench-tc complete", "Composite 88.4")
        assert ok1 is True and len(received) == 1
        assert b"Composite 88.4" in received[0][1]

        # Multipart webhook WITH PNG attachment
        img_p = tmp_path / "card.png"
        Image.new("RGB", (64, 36), (11, 18, 32)).save(img_p)
        ok2 = send_notification(f"discord:http://127.0.0.1:{port}/hook", "bench-tc complete", "Card attached", image_path=img_p)
        assert ok2 is True and len(received) == 2
        assert "multipart/form-data" in received[1][0]
        assert b"card.png" in received[1][1]

        # macOS dry-run
        assert send_notification("macos", "bench-tc", "done", dry_run=True) is True
    finally:
        srv.shutdown()
        srv.server_close()
