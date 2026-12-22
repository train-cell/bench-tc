"""Non-mocked customer, visual-layout, scoring-math & boundary edge-case tests (Meta-Audit)."""
from __future__ import annotations

import json
import math
import pathlib
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

import yaml
from PIL import Image

from bench_tc import runner as w6
from bench_tc.analysis.canary import compute_gmr
from bench_tc.analysis.diff_gate import diff_runs, render_diff_markdown
from bench_tc.analysis.ecl import build_ecl_analysis, render_ecl_svg_heatmap
from bench_tc.analysis.micro_profiler import compute_micro_profile
from bench_tc.core import engine as w1
from bench_tc.core import stats as st
from bench_tc.integrations.bridges import export_obsidian_vault_note
from bench_tc.reports.pages_builder import build_pages_site
from bench_tc.reports.share_pack import build_share_pack
from bench_tc.reports.social_cards import export_social_pack


def test_cloud_cost_propagates_across_all_reports_and_social_artifacts(tmp_path: pathlib.Path) -> None:
    """Real regression test: cloud total_cost_usd must NOT collapse to $0.00 in cards, share, pages, diff, or Obsidian."""
    tasks = [
        {"task_id": "p01_t1", "pillar": "p01", "pass_at_1": 1.0, "ttft_s": 0.85, "decode_tps": 72.4, "peak_footprint_gb": 0.0, "estimated_cost_usd": 1.20},
        {"task_id": "p02_t1", "pillar": "p02", "pass_at_1": 1.0, "ttft_s": 0.90, "decode_tps": 70.1, "peak_footprint_gb": 0.0, "estimated_cost_usd": 0.80},
        {"task_id": "p08_t1", "pillar": "p08", "pass_at_1": 0.0, "ttft_s": 0.70, "decode_tps": 75.0, "peak_footprint_gb": 0.0, "estimated_cost_usd": 0.45},
    ]
    summ = w6.compute_all_indices(tasks)
    assert summ["telemetry"]["total_cost_usd"] == 2.45
    assert summ["telemetry"]["estimated_cost_usd"] == 2.45

    run_dir = tmp_path / "cloud_run"
    run_dir.mkdir()
    doc = {
        "run_id": "cloud_single",
        "version": w1.BENCH_TC_VERSION,
        "seed": 42,
        "seed_label": "2026-W52 (Uncontaminated Weekly)",
        "hardware": {"chip": "Apple M5 Max", "ram_gb": 128},
        "models": [{
            "model": "claude-sonnet-4-5-super-experimental-long-name-20261221",
            "backend": "frontier_anthropic",
            "summary": summ,
            "tasks": tasks,
        }],
    }
    res_p = run_dir / "results.json"
    res_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    # 1. Share pack must show real $2.45 cost, clean seed (no mid-word slice), "1 model" grammar, and ZERO literal "None"
    sp = build_share_pack(res_p, out_dir=tmp_path / "share_out")
    tweet = (tmp_path / "share_out" / "x_post.txt").read_text(encoding="utf-8").strip()
    thread = (tmp_path / "share_out" / "x_thread.txt").read_text(encoding="utf-8")
    reddit = (tmp_path / "share_out" / "reddit_post.md").read_text(encoding="utf-8")
    assert "$2.45" in tweet and "$0 local" not in tweet
    assert len(tweet) <= 280
    assert "Uncont" not in tweet and "2026-W52" in tweet
    assert "1 model " in thread and "1 models" not in thread
    assert "None" not in thread and "None" not in reddit
    assert "$2.4500" in reddit
    assert "3/ Reproduce" in thread

    # 2. Social SVG cards must actually render $2.450 (not $0.000)
    card_lb_svg = (tmp_path / "share_out" / "cards" / "card_2_leaderboard.svg").read_text(encoding="utf-8")
    assert "$2.450" in card_lb_svg

    # 3. GitHub Pages leaderboard must display real $2.450 cost & preserve explicit 0.0 scores without hiding them as "—"
    bdir = tmp_path / "baselines_test"
    bdir.mkdir()
    zero_tasks = [{"task_id": "p01_t1", "pillar": "p01", "pass_at_1": 0.0}, {"task_id": "p09_t1", "pillar": "p09", "pass_at_1": 0.0}]
    doc["models"].append({"model": "zero-scorer", "backend": "omlx", "summary": w6.compute_all_indices(zero_tasks), "tasks": zero_tasks})
    (bdir / "mixed.json").write_text(json.dumps(doc), encoding="utf-8")
    build_pages_site(bdir, tmp_path / "site")
    html = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "$2.450" in html
    assert "<td>0.0</td>" in html

    # 4. diff_runs telemetry delta must report non-null cost delta
    res_zero = tmp_path / "zero.json"
    res_zero.write_text(json.dumps({"run_id": "z", "models": [doc["models"][1]]}), encoding="utf-8")
    dr = diff_runs(res_zero, res_p)
    assert dr["telemetry_deltas"]["estimated_cost_usd"] == 2.45

    # 5. Obsidian Dataview frontmatter must record 2.45
    note_p = export_obsidian_vault_note(res_p, tmp_path / "vault")
    fm = yaml.safe_load(note_p.read_text(encoding="utf-8").split("---")[1])
    assert fm["estimated_cost_usd"] == 2.45


def test_crowded_10_models_all_aspects_and_themes_valid(tmp_path: pathlib.Path) -> None:
    """Stress-test 10 models with long names & mixed local/cloud costs across all 3 aspects and 3 themes."""
    models: List[Dict[str, Any]] = []
    for i in range(10):
        cost = 0.35 * (3 - i) if i < 3 else 0.0
        acc = max(0.2, 0.98 - i * 0.08)
        ts = [
            {
                "task_id": f"{pid}_t01",
                "pillar": pid,
                "pass_at_1": 1.0 if ((j + 1) / 16.0) <= acc else 0.0,
                "ttft_s": 0.3,
                "decode_tps": 50.0 + i * 20.0,
                "peak_footprint_gb": 0.0 if cost > 0 else 18.0,
                "estimated_cost_usd": cost,
            }
            for j, pid in enumerate(w6.ALL_16_PILLARS)
        ]
        models.append({
            "model": f"stress-model-{i:02d}-very-long-identifier-MLX-6bit-quantized",
            "backend": "frontier_openai" if cost > 0 else "omlx",
            "summary": w6.compute_all_indices(ts),
            "tasks": ts,
        })
    p = tmp_path / "crowded.json"
    p.write_text(json.dumps({"run_id": "crowded", "version": w1.BENCH_TC_VERSION, "seed": 42, "hardware": {"chip": "Apple M5 Max", "ram_gb": 128}, "models": models}), encoding="utf-8")

    expected_px = {"16x9": (1600, 900), "square": (1200, 1200), "carousel": (1080, 1350)}
    for theme, aspect in [("dark", "16x9"), ("light", "square"), ("obsidian", "carousel")]:
        out_d = tmp_path / f"{theme}_{aspect}"
        res = export_social_pack(p, out_d, theme=theme, aspect=aspect, formats=("png", "svg"))
        assert len(res["files"]) == 10
        for f in res["files"]:
            fp = pathlib.Path(f)
            assert fp.exists() and fp.stat().st_size > 1000
            if fp.suffix == ".png":
                with Image.open(fp) as im:
                    assert im.size == expected_px[aspect]
            elif fp.suffix == ".svg":
                ET.parse(fp)  # strictly well-formed XML


def test_scoring_math_and_boundary_invariants(tmp_path: pathlib.Path) -> None:
    """Verify exact weighted indices, N/A renormalization, pass@k, McNemar, empty inputs & crash-truncated checkpoint."""
    # Exact 16-pillar weighted scoring + N/A renormalization
    scores = {
        "p01": 0.80, "p02": 0.50, "p03": 0.60, "p04": 0.90,
        "p05": 0.70, "p06": 0.40, "p07": 0.85, "p08": 1.00,
        "p09": 0.75, "p10": 0.50, "p11": 0.60, "p12": 0.80,
        "p13": 0.90, "p14": 0.40, "p15": 0.30, "p16": 0.65,
    }
    rows = [{"task_id": f"{p}_t1", "pillar": p, "pass_at_1": v} for p, v in scores.items()]
    full = w6.compute_all_indices(rows)
    exp_i = round(sum(scores[p] * 100.0 * w1.INTELLIGENCE_WEIGHTS[p] for p in w1.INTELLIGENCE_WEIGHTS) / sum(w1.INTELLIGENCE_WEIGHTS.values()), 2)
    exp_a = round(sum(scores[p] * 100.0 for p in ["p09", "p10", "p11", "p12", "p13", "p14", "p16"]) / 7.0, 2)
    exp_m = round(scores["p15"] * 100.0, 2)
    assert full["indices"]["intelligence"] == exp_i
    assert full["indices"]["agentic"] == exp_a
    assert full["indices"]["multimodal"] == exp_m
    assert abs(full["indices"]["composite"] - round(0.45 * exp_i + 0.40 * exp_a + 0.15 * exp_m, 2)) < 0.02

    # Text-only N/A renormalization
    nomm = w6.compute_all_indices([r for r in rows if r["pillar"] != "p15"])
    assert nomm["indices"]["multimodal"] is None
    assert abs(nomm["indices"]["composite"] - round((0.45 / 0.85) * exp_i + (0.40 / 0.85) * exp_a, 2)) < 0.02

    # Exact Chen et al. pass@k & exact two-sided McNemar
    for n, c, k in [(5, 0, 1), (5, 2, 2), (10, 3, 4), (5, 5, 3)]:
        exp_pk = 1.0 if (n - c) < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)
        assert abs(st.estimate_pass_at_k(n, c, k) - round(exp_pk, 4)) < 1e-3
    ta = [{"task_id": f"t{i}", "pillar": "p01", "pass_at_1": 1.0} for i in range(10)]
    tb = [{"task_id": f"t{i}", "pillar": "p01", "pass_at_1": 0.0} for i in range(10)]
    assert abs(st.paired_comparison("A", ta, "B", tb)["mcnemar_p"] - (2.0 * (0.5 ** 10))) < 1e-5

    # Empty / skipped / zero-common boundaries
    assert w6.compute_all_indices([])["scored_tasks"] == 0
    assert compute_micro_profile([])["scored_tasks"] == 0
    assert compute_gmr([], [])["common_tasks"] == 0
    ET.fromstring(render_ecl_svg_heatmap(build_ecl_analysis([])))

    pa = tmp_path / "a.json"
    pb = tmp_path / "b.json"
    pa.write_text(json.dumps({"run_id": "a", "models": [{"model": "m1", "summary": w6.compute_all_indices(ta[:1]), "tasks": ta[:1]}]}))
    pb.write_text(json.dumps({"run_id": "b", "models": [{"model": "m2", "summary": w6.compute_all_indices([{"task_id": "other", "pillar": "p02", "pass_at_1": 0.0}]), "tasks": [{"task_id": "other", "pillar": "p02", "pass_at_1": 0.0}]}]}))
    dr = diff_runs(pa, pb)
    assert dr["common_tasks"] == 0 and "0 common" in render_diff_markdown(dr)

    # Crash-truncated trailing JSONL line resilience in CheckpointStore
    ckp = tmp_path / "checkpoint.jsonl"
    ck = w6.CheckpointStore(ckp)
    ck.append("m1", {"task_id": "p01_a", "pillar": "p01", "pass_at_1": 1.0})
    with ckp.open("a", encoding="utf-8") as fh:
        fh.write('{"model": "m1", "task_id": "CORRUPTED_POWER_LOSS')
    assert list(ck.load_for_model("m1").keys()) == ["p01_a"]


def test_probe_host_tools_survives_docker_timeout(monkeypatch: Any) -> None:
    """probe_host_tools must never crash when docker info times out or hangs."""
    import subprocess

    orig_run = subprocess.run

    def _fake_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and cmd[:2] == ["docker", "info"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=5)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(w1.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(w1.subprocess, "run", _fake_run)
    tools = w1.probe_host_tools()
    assert tools["docker_daemon"] is False
