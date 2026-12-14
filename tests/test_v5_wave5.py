"""TDD acceptance tests for Wave 5 (ID-01, ID-06)."""
from __future__ import annotations

import json
import pathlib
import threading
import urllib.request
from typing import Any

from bench_tc import cli as bench_cli
from bench_tc import runner as w6

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_id06_interactive_spa_report_and_local_serve(tmp_path: pathlib.Path) -> None:
    """ID-06: report.html embeds offline interactive filter/trace-diff/CSV SPA & bench-tc serve serves runs."""
    from bench_tc.reports.server import create_runs_server

    run_dir = tmp_path / "runs" / "spa_demo"
    run_dir.mkdir(parents=True)
    tasks_a = [
        {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "failure_reason": "none", "details": "passed", "thinking": "dp ok", "content": "def solve(): ...", "decode_tps": 95.0, "estimated_cost_usd": 0.0},
        {"task_id": "p02_aime_01", "pillar": "p02", "pass_at_1": 0.0, "failure_reason": "wrong_answer", "details": "expected 42 got 41", "thinking": "maybe 41", "content": "FINAL_ANSWER: 41", "decode_tps": 90.0, "estimated_cost_usd": 0.0},
    ]
    tasks_b = [
        {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "failure_reason": "none", "details": "passed", "thinking": "ok", "content": "def solve(): ...", "decode_tps": 60.0, "estimated_cost_usd": 0.02},
        {"task_id": "p02_aime_01", "pillar": "p02", "pass_at_1": 1.0, "failure_reason": "none", "details": "exact 42", "thinking": "checked 42", "content": "FINAL_ANSWER: 42", "decode_tps": 60.0, "estimated_cost_usd": 0.02},
    ]
    m_reps = [
        {"model": "local-mlx", "backend": "omlx", "summary": w6.compute_all_indices(tasks_a), "tasks": tasks_a},
        {"model": "frontier-api", "backend": "frontier_openai", "summary": w6.compute_all_indices(tasks_b), "tasks": tasks_b},
    ]
    (run_dir / "results.json").write_text(json.dumps({"run_id": "spa_demo", "models": m_reps}), encoding="utf-8")
    _, html_txt = w6.render_reports("spa_demo", run_dir, m_reps, {"chip": "Test", "ram_gb": 64})
    assert "Interactive Task &amp; Side-by-Side Trace Diff Explorer" in html_txt or "Interactive Task" in html_txt
    assert "exportTasksCSV" in html_txt
    assert "renderTraceDiff" in html_txt
    assert "p02_aime_01" in html_txt

    # Local read-only dashboard server (`bench-tc serve`)
    srv = create_runs_server(tmp_path / "runs", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r1:
            body = r1.read().decode("utf-8")
            assert r1.status == 200 and "spa_demo" in body
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs", timeout=5) as r2:
            runs_api = json.loads(r2.read().decode("utf-8"))
            assert any(x["run_id"] == "spa_demo" for x in runs_api["runs"])
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/runs/spa_demo/report.html", timeout=5) as r3:
            assert r3.status == 200 and "renderTraceDiff" in r3.read().decode("utf-8")
    finally:
        srv.shutdown()
        srv.server_close()


def test_id01_public_baselines_and_github_pages_leaderboard(tmp_path: pathlib.Path) -> None:
    """ID-01: Verified baselines/ JSON + GitHub Pages leaderboard builder & workflow exist and build cleanly."""
    from bench_tc.reports.pages_builder import build_pages_site

    baselines_dir = ROOT / "baselines"
    assert baselines_dir.is_dir(), "Missing baselines/ directory"
    b_files = sorted(baselines_dir.glob("*.json"))
    assert len(b_files) >= 1, "Expected at least 1 published baseline results JSON in baselines/"

    # Verify zero personal paths in baselines
    for bf in b_files:
        raw = bf.read_text(encoding="utf-8")
        assert "/Users/" not in raw
        doc = json.loads(raw)
        assert len(doc.get("models") or []) >= 2

    out_site = tmp_path / "site"
    info = build_pages_site(baselines_dir, out_site)
    assert info["models_count"] >= 2
    idx_html = (out_site / "index.html").read_text(encoding="utf-8")
    assert "bench-tc" in idx_html and "Leaderboard" in idx_html and "<svg" in idx_html
    assert (ROOT / ".github" / "workflows" / "pages.yml").exists()
