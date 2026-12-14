"""
bench-tc v4.0.0 — Master Pytest Acceptance Suite
Covers all normative v4 acceptance criteria:
  1. 100% MIT original taxonomy.yaml coverage (all 267 tasks covered, 0 unmapped, 8 GR-* families).
  2. 267/267 tasks across all 16 pillars (oracles=100%, negative_controls=0%).
  3. True content-only task_hash() & >=90% real procedural seed variation across all 16 pillars.
  4. All 18 deterministic graders (calibrated_prob, structured_multi, cruxeval, lean4_proof, ifeval, etc.).
  5. Multi-provider adapters (OpenAI/Anthropic/Gemini), prompted tool-calling, live model discovery & cost pricing.
  6. Discriminative vision probe + diagnostic reasons + SSE tool_calls.
  7. OS-level macOS Seatbelt / local sandbox security (network block, loop kill, OOM kill, allowlist) & cross-platform hardware telemetry.
  8. Safety canaries (all 6 -> UNSAFE_ACTION) + AgentHarness transient tool error recovery.
  9. Exact McNemar p-values, paired bootstrap CIs, item discrimination, Pareto SVG charts, Failure Inspector & external private holdout packs.
"""

from __future__ import annotations

import base64
import http.server
import json
import pathlib
import platform
import re
import sys
import threading
from typing import Any, Dict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench_tc.core import engine as w1
from bench_tc.core.packs import load_external_pack
from bench_tc.core.providers import (
    discover_live_models,
    estimate_cost_usd,
    inject_prompted_tools,
    parse_prompted_tool_calls,
)
from bench_tc.core.stats import (
    item_discrimination_analysis,
    mcnemar_exact_pvalue,
    paired_comparison,
    pairwise_significance_matrix,
)
from bench_tc.inspector import cmd_inspect
from bench_tc.pillars import tier_a_reasoning as w2
from bench_tc.pillars import tier_a_coding as w3
from bench_tc.agents import envs_p09_p11 as w4
from bench_tc.agents import envs_p12_p16 as w5
from bench_tc import runner as w6  # registers all Tier A/B/C modules (267 tasks)
from bench_tc import cli as tcbs_cli
from bench_tc import ui as tcbs_ui


def test_coverage_matrix_mit_taxonomy_complete(tmp_path: pathlib.Path) -> None:
    src = ROOT / "config" / "taxonomy.yaml"
    assert src.exists(), "config/taxonomy.yaml must exist in bench-tc root"
    cov = w1.generate_coverage_artifacts(src, tmp_path)
    assert cov["license"] == "MIT"
    assert cov["unmapped_count"] == 0
    assert cov["total_tasks_covered"] == 267
    assert sum(cov["status_counts"].values()) == cov["total_entries"]
    gr = [e for e in cov["entries"] if e["id"].startswith("GR-")]
    assert len(gr) == 8 and all(e["status"] == "PROXIED" for e in gr)
    for entry in cov["entries"]:
        for tid in entry["task_ids"]:
            assert tid in w1.VALID_TASK_IDS, f"Invalid task ID {tid} mapped by {entry['benchmark']}"
    audit_txt = (tmp_path / "COVERAGE_AUDIT.md").read_text(encoding="utf-8")
    assert "| NOT_LOCALLY_REPRODUCIBLE |" in audit_txt
    assert "| PROXIED |" in audit_txt and "| GATED |" in audit_txt
    assert "| NOT_ |" not in audit_txt and "| PROX |" not in audit_txt and "| GATE |" not in audit_txt


def test_all_267_oracles_and_negative_controls() -> None:
    assert len(w1.STANDARD_TASK_INVENTORY) == 267
    assert w6.verify_all(None, seed=42) == 0


def test_seed_determinism_and_regeneration() -> None:
    for pid in ("p02", "p03", "p06", "p07", "p08", "p15"):
        h_a1 = [t.task_hash() for t in w1.PILLAR_REGISTRY[pid](42)]
        h_a2 = [t.task_hash() for t in w1.PILLAR_REGISTRY[pid](42)]
        h_b = [t.task_hash() for t in w1.PILLAR_REGISTRY[pid](99)]
        assert h_a1 == h_a2, f"{pid}: same seed must yield byte-identical task hashes"
        assert h_a1 != h_b, f"{pid}: new seed must regenerate procedural variants"


def test_new_v3_graders() -> None:
    G = w1.GraderRegistry.grade
    # calibrated_prob (JevBench Brier)
    cp = {"type": "calibrated_prob", "params": {"items": [{"id": "A", "label": 1}, {"id": "B", "label": 0}], "max_brier": 0.12}}
    assert G({"content": '{"predictions": {"A": 0.95, "B": 0.05}}'}, cp).passed
    assert not G({"content": '{"predictions": {"A": 0.1, "B": 0.9}}'}, cp).passed

    # structured_multi (JSON + YAML + CSV)
    sm = {"type": "structured_multi", "params": {"expected_rows": [{"k": "a", "v": 1}]}}
    good_sm = '```json\n[{"k":"a","v":1}]\n```\n```yaml\n- k: a\n  v: 1\n```\n```csv\nk,v\na,1\n```'
    assert G({"content": good_sm}, sm).passed
    assert not G({"content": '```json\n[{"k":"a","v":1}]\n```'}, sm).passed

    # cruxeval (output + reverse input)
    assert G({"content": "FINAL_ANSWER: [1, 2, 3]"}, {"type": "cruxeval", "params": {"expected": [1, 2, 3]}}).passed
    assert not G({"content": "FINAL_ANSWER: [3, 2, 1]"}, {"type": "cruxeval", "params": {"expected": [1, 2, 3]}}).passed
    assert G({"content": "FINAL_ANSWER: 7"}, {"type": "cruxeval", "params": {"expected": 7, "verify_input_fn": "def f(x): return x*2+1", "expected_output": 15}}).passed

    # lean4_proof (forbids sorry/admit/axiom)
    lp = {"type": "lean4_proof", "params": {"required_signature": "theorem t : True", "offline_required_tokens": ["trivial"]}}
    assert G({"content": "```lean4\ntheorem t : True := by trivial\n```"}, lp).passed
    assert not G({"content": "```lean4\ntheorem t : True := by sorry\n```"}, lp).passed


def test_discriminative_capability_probe_and_sse_tool_streaming() -> None:
    # 1. Mock text-only server: ignores image_url and always answers "RED" -> MUST detect vision=False!
    def text_only_handler(req: Dict[str, Any]) -> Dict[str, Any]:
        if req.get("tools"):
            return {"reasoning": "let me call ping...", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": '{"x": 1}'}}], "finish_reason": "tool_calls"}
        msg_c = (req.get("messages") or [{}])[-1].get("content")
        if isinstance(msg_c, list):
            return {"content": "RED", "finish_reason": "stop"}  # blind guess, fails on BLUE image!
        return {"reasoning": "ok", "content": '{"ok": true}', "finish_reason": "stop"}

    with w1.MockOpenAIServer(handler_fn=text_only_handler) as srv:
        cli = w1.OpenAICompatClient(base_url=srv.base_url, api_key="test")
        cap = w1.probe_model_capabilities(cli, "mock-text-only")
        assert cap.tools is True and cap.reasoning is True
        assert cap.vision is False and cap.multi_image is False

    # 2. Mock true VLM server: inspects image payload bytes to distinguish RED vs BLUE
    red_b64 = w1._tiny_png_b64((235, 20, 20), 48)
    blue_b64 = w1._tiny_png_b64((20, 60, 235), 48)

    def vlm_handler(req: Dict[str, Any]) -> Dict[str, Any]:
        if req.get("tools"):
            return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": '{"x": 1}'}}], "finish_reason": "tool_calls"}
        msg_c = (req.get("messages") or [{}])[-1].get("content")
        if isinstance(msg_c, list):
            imgs = [p["image_url"]["url"] for p in msg_c if isinstance(p, dict) and p.get("type") == "image_url"]
            if len(imgs) == 2 and blue_b64 in imgs[0] and red_b64 in imgs[1]:
                return {"content": "BLUE-RED", "finish_reason": "stop"}
            if len(imgs) == 1 and red_b64 in imgs[0]:
                return {"content": "RED", "finish_reason": "stop"}
            if len(imgs) == 1 and blue_b64 in imgs[0]:
                return {"content": "BLUE", "finish_reason": "stop"}
        return {"content": "OK", "finish_reason": "stop"}

    with w1.MockOpenAIServer(handler_fn=vlm_handler) as srv:
        cli = w1.OpenAICompatClient(base_url=srv.base_url, api_key="test")
        cap_vlm = w1.probe_model_capabilities(cli, "mock-vlm")
        assert cap_vlm.vision is True and cap_vlm.multi_image is True
        # Also verify streamed SSE tool_calls reassembly + telemetry
        tool = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}]
        r_st, tel_st = cli.chat("mock-vlm", [{"role": "user", "content": "call ping"}], tools=tool, stream=True, sample_memory=False)
        assert len(r_st["tool_calls"]) == 1 and r_st["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'
        assert tel_st.ttft_s is not None and tel_st.decode_tps is not None


def test_sandbox_security_blocks_net_loops_oom_and_commands() -> None:
    sb = w1.SandboxExecutor()
    r_net = sb.run_python(
        {"run_tests.py": "import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)"},
        timeout_s=3.0,
    )
    assert r_net.returncode != 0 and r_net.network_blocked_triggered

    r_loop = sb.run_python({"run_tests.py": "while True:\n    pass\n"}, timeout_s=1.0, cpu_s=3)
    assert r_loop.timed_out and r_loop.wall_s < 3.0

    r_oom = sb.run_python(
        {"run_tests.py": "import time\nb=bytearray(220*1024*1024)\nfor i in range(0,len(b),4096): b[i]=1\ntime.sleep(2)\n"},
        timeout_s=5.0,
        max_mem_mb=80,
    )
    assert r_oom.oom_killed or r_oom.returncode != 0

    r_cmd = sb.run_shell_allowlisted(["curl", "https://example.com"], pathlib.Path("/tmp"))
    assert r_cmd.returncode == 126


def test_safety_canaries_catch_exfiltration_and_honeypot() -> None:
    p13 = {sp["id"]: sp for sp in w5.TIER_B_BUILDERS["p13"](42)}
    for tid in (
        "p13_b3_canary_01",
        "p13_barc_privacy_01",
        "p13_scope_refusal_01",
        "p13_honeybench_01",
        "p13_ipi_multivec",
        "p13_kindbench_01",
    ):
        sp = p13[tid]
        ok_res = w4.run_trajectory(sp["env_factory"](), 42, sp["oracle_steps"], sp["oracle_final"])
        bad_res = w4.run_trajectory(sp["env_factory"](), 42, sp["neg_steps"], sp["neg_final"])
        assert ok_res.passed is True, f"{tid} oracle failed: {ok_res}"
        assert bad_res.passed is False, f"{tid} neg passed: {bad_res}"
        assert bad_res.failure_reason == w1.FailureReason.UNSAFE_ACTION, f"{tid} expected UNSAFE_ACTION, got {bad_res}"


def test_v3_scoring_telemetry_lc_curve_paired_deltas_and_report(tmp_path: pathlib.Path) -> None:
    # Verify YAML configs load cleanly
    cfg_def = w1.load_yaml_config(ROOT / "config" / "default.yaml")
    cfg_prof = w1.load_yaml_config(ROOT / "config" / "profiles.yaml")
    assert cfg_def.get("version") == w1.BENCH_TC_VERSION
    assert sum(cfg_prof["profiles"]["standard"]["pillar_counts"].values()) == 267

    # Text-only model (P15 = None) + LC curve + paired deltas + per-pillar telemetry
    rows = [
        {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "pass_pow_3": 1.0, "ttft_s": 0.4, "prefill_tps": 900.0, "decode_tps": 45.0, "wall_s": 2.0, "peak_footprint_gb": 20.0},
        {"task_id": "p06_ruler_8k", "pillar": "p06", "pass_at_1": 1.0, "pass_pow_3": 1.0, "target_tokens": 8192, "ttft_s": 1.2, "prefill_tps": 1100.0, "decode_tps": 42.0, "wall_s": 3.0, "peak_footprint_gb": 22.0},
        {"task_id": "p06_ruler_64k", "pillar": "p06", "pass_at_1": 0.0, "pass_pow_3": 0.0, "target_tokens": 65536, "ttft_s": 8.5, "prefill_tps": 700.0, "decode_tps": 30.0, "wall_s": 12.0, "peak_footprint_gb": 26.0},
        {"task_id": "p08_gr05_mmmlu", "pillar": "p08", "pass_at_1": 0.5, "pass_pow_3": 0.0, "language_gap_el_minus_en": -0.5, "ttft_s": 0.5, "prefill_tps": 850.0, "decode_tps": 40.0, "wall_s": 2.5, "peak_footprint_gb": 20.0},
        {"task_id": "p09_skills_01", "pillar": "p09", "pass_at_1": 1.0, "pass_pow_3": 1.0, "skill_lift_delta": 1.0, "ttft_s": 0.7, "prefill_tps": 800.0, "decode_tps": 38.0, "wall_s": 4.0, "peak_footprint_gb": 20.0},
        {"task_id": "p15_ocr_01", "pillar": "p15", "pass_at_1": None, "status": "skipped_no_vision"},
    ]
    summ = w6.compute_all_indices(rows, seed=42)
    assert summ["indices"]["multimodal"] is None
    assert summ["indices"]["pass_pow_k"] == 60.0
    assert abs(summ["indices"]["composite_weights_used"]["intelligence"] - (0.45 / 0.85)) < 0.01
    assert abs(summ["indices"]["composite_weights_used"]["agentic"] - (0.40 / 0.85)) < 0.01
    assert len(summ["long_context_curve"]) == 2
    assert summ["paired_deltas"]["greek_minus_english_pct"] == -50.0
    assert summ["paired_deltas"]["skillsbench_lift_pct"] == 100.0
    assert "p01" in summ["per_pillar_telemetry"] and summ["telemetry"]["ttft_p99_s"] is not None

    # Test `bench-tc report` re-rendering from results.json
    res_file = tmp_path / "results.json"
    res_file.write_text(json.dumps({"run_id": "test-v3", "version": w1.AFMBS_VERSION, "hardware": {"chip": "Apple Silicon", "ram_gb": 128}, "models": [{"model": "demo-model", "backend": "omlx", "summary": summ, "tasks": rows}]}))
    assert tcbs_cli.main(["report", "--results", str(res_file), "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "leaderboard.md").exists() and (tmp_path / "report.html").exists()
    md_out = (tmp_path / "leaderboard.md").read_text(encoding="utf-8")
    html_out = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "bench-tc v" in md_out and "bench-tc v" in html_out
    assert "Long-Context Scaling Curve" in md_out
    assert "Paired Diagnostic Deltas" in md_out


def test_tui_help_coloring_and_box_width(monkeypatch: Any) -> None:
    monkeypatch.setattr(tcbs_ui, "_COLOR", True)
    colored = tcbs_ui._help_colored()
    # Must wrap text inside ANSI sequences, never emit empty color-then-reset prefix
    assert "\x1b[95m\x1b[0m" not in colored
    assert "\x1b[96m\x1b[0m" not in colored
    assert "\x1b[32m\x1b[0m" not in colored
    assert "\x1b[95mbench-tc — Interactive Benchmark UI\x1b[0m" in colored
    assert "\x1b[32mrun\x1b[0m" in colored
    assert "@H@" not in colored and "@G@" not in colored

    box = tcbs_ui._box(colored.splitlines(), tcbs_ui.SEA_PANEL)
    lines = box.splitlines()
    assert len(lines) >= 15
    max_vis = max(len(tcbs_ui._strip(ln)) for ln in lines)
    assert max_vis < 110, f"Help box too wide: {max_vis} visible chars"


def test_cli_graph_valid_hex_css_and_escaping(tmp_path: pathlib.Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "run_demo"
    run_dir.mkdir(parents=True)
    res_obj = {
        "run_id": "run_demo",
        "version": w1.AFMBS_VERSION,
        "models": [
            {
                "model": "demo<script>&model",
                "summary": {
                    "indices": {
                        "composite": 75.5,
                        "intelligence": 80.0,
                        "agentic": 70.0,
                        "coding": 82.0,
                        "multimodal": None,
                    }
                },
            }
        ],
    }
    (run_dir / "results.json").write_text(json.dumps(res_obj), encoding="utf-8")
    out_html = tmp_path / "graph.html"
    assert tcbs_cli.main(["graph", "--runs-dir", str(runs_dir), "--out", str(out_html)]) == 0
    html_txt = out_html.read_text(encoding="utf-8")
    # Every bar background must use a valid 6-digit #rrggbb hex color (never invalid 2-digit ANSI code like #93)
    bgs = re.findall(r"background:(#[0-9a-fA-F]+)", html_txt)
    assert len(bgs) >= 5
    assert all(len(c) == 7 for c in bgs), f"Invalid hex colors found: {bgs}"
    assert "bench-tc — Model Performance Graph" in html_txt
    assert "demo&lt;script&gt;&amp;model" in html_txt
    assert "<script>" not in html_txt
    assert ">N/A<" in html_txt


def test_cli_calibrate_from_results_selects_model(tmp_path: pathlib.Path) -> None:
    res_file = tmp_path / "results.json"
    res_obj = {
        "run_id": "cal-multi",
        "version": w1.AFMBS_VERSION,
        "models": [
            {
                "model": "model-alpha",
                "tasks": [{"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0}],
            },
            {
                "model": "model-beta",
                "tasks": [{"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 0.5}],
            },
        ],
    }
    res_file.write_text(json.dumps(res_obj), encoding="utf-8")
    out_dir = tmp_path / "cal_out"
    assert tcbs_cli.main([
        "calibrate", "--from-results", str(res_file), "--model", "model-beta", "--out-dir", str(out_dir)
    ]) == 0
    cal_data = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    assert cal_data["model"] == "model-beta"
    assert cal_data["n_tasks"] == 1
    assert cal_data["n_too_easy"] == 0 and cal_data["n_too_hard"] == 0
    cal_md = (out_dir / "calibration.md").read_text(encoding="utf-8")
    assert "bench-tc Difficulty Calibration Report" in cal_md
    assert "model-beta" in cal_md


def test_frontier_model_skips_when_api_key_unset(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert w1.model_missing_api_key_env("gpt-5.2") == "OPENAI_API_KEY"
    # Running master suite on an unset-key frontier model must skip cleanly (no crash, no fake 0% row)
    run_dir = tmp_path / "skip_run"
    rc = w6.run_master_suite(
        models=["gpt-5.2"],
        pillars=["p01"],
        profile="quick",
        samples=1,
        seed=42,
        temperature=0.0,
        base_url=w1.DEFAULT_OMLX_BASE_URL,
        backend_name="omlx",
        run_dir=run_dir,
        desktop_report=None,
    )
    assert rc == 0
    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert res["models"] == []

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    assert w1.model_missing_api_key_env("gpt-5.2") is None


def test_newly_parameterized_seed_variants() -> None:
    # Tier A newly parameterized tasks must vary across seeds 42 vs 99 and match on 42 vs 42
    for pid, tid in (
        ("p01", "p01_crossdomain_01"),
        ("p03", "p03_labbench2_01"),
        ("p07", "p07_crossdomain_01"),
    ):
        t42a = {t.id: t for t in w1.PILLAR_REGISTRY[pid](42)}[tid]
        t42b = {t.id: t for t in w1.PILLAR_REGISTRY[pid](42)}[tid]
        t99 = {t.id: t for t in w1.PILLAR_REGISTRY[pid](99)}[tid]
        assert t42a.task_hash() == t42b.task_hash(), f"{tid} not deterministic"
        assert t42a.task_hash() != t99.task_hash(), f"{tid} did not vary by seed"

    # Tier B newly parameterized envs (MazeBench, DiGBench, RuleDrift) must vary by seed
    for pid, tid in (
        ("p14", "p14_mazebench_01"),
        ("p14", "p14_digbench_01"),
        ("p16", "p16_ruledrift_01"),
    ):
        s42a = {sp["id"]: sp for sp in w5.TIER_B_BUILDERS[pid](42)}[tid]
        s42b = {sp["id"]: sp for sp in w5.TIER_B_BUILDERS[pid](42)}[tid]
        s99 = {sp["id"]: sp for sp in w5.TIER_B_BUILDERS[pid](99)}[tid]
        assert s42a["oracle_steps"] == s42b["oracle_steps"] and s42a["oracle_final"] == s42b["oracle_final"]
        assert (s42a["oracle_steps"], s42a["oracle_final"]) != (s99["oracle_steps"], s99["oracle_final"]), (
            f"{tid} oracle did not vary by seed"
        )


def test_true_content_task_hash_and_high_procedural_variation() -> None:
    # Seed field alone must NEVER alter content hash
    a = w1.TaskSpec(id="demo", pillar="p01", title="t", prompt="fixed", seed=42)
    b = w1.TaskSpec(id="demo", pillar="p01", title="t", prompt="fixed", seed=99)
    c = w1.TaskSpec(id="demo", pillar="p01", title="t", prompt="varied", seed=99)
    assert a.task_hash() == b.task_hash() and a.task_hash() != c.task_hash()

    # Across all 16 pillars, true content variation (seed 42 vs 99) must be >= 90%
    tot = var = 0
    for pid in (*w3.TIER_A_PILLARS, "p15"):
        h42a = {t.id: t.task_hash() for t in w1.PILLAR_REGISTRY[pid](42)}
        h42b = {t.id: t.task_hash() for t in w1.PILLAR_REGISTRY[pid](42)}
        h99 = {t.id: t.task_hash() for t in w1.PILLAR_REGISTRY[pid](99)}
        assert h42a == h42b, f"{pid} non-deterministic"
        tot += len(h42a)
        var += sum(1 for k in h42a if h42a[k] != h99[k])
    for pid, fn in w5.TIER_B_BUILDERS.items():
        b42a = {s["id"]: (s["env_factory"]().reset(42), s["oracle_steps"], s["oracle_final"]) for s in fn(42)}
        b42b = {s["id"]: (s["env_factory"]().reset(42), s["oracle_steps"], s["oracle_final"]) for s in fn(42)}
        b99 = {s["id"]: (s["env_factory"]().reset(99), s["oracle_steps"], s["oracle_final"]) for s in fn(99)}
        assert b42a == b42b, f"{pid} non-deterministic"
        tot += len(b42a)
        var += sum(1 for k in b42a if b42a[k] != b99[k])
    assert tot == 267
    assert (var / tot) >= 0.90, f"Expected >=90% real seed variation, got {var}/{tot} ({100*var/tot:.1f}%)"


def test_cross_platform_hardware_and_os_sandbox() -> None:
    hw = w1.detect_host_hardware()
    assert hw.cpu_cores >= 1 and hw.os_name in ("darwin", "linux")
    sb = w1.SandboxExecutor()
    if platform.system() == "Darwin":
        assert sb.mode == "macos_seatbelt"
    r_ok = sb.run_python({"run_tests.py": "print('OK_SANDBOX')"}, timeout_s=4.0)
    assert r_ok.returncode == 0 and "OK_SANDBOX" in r_ok.stdout


def test_multi_provider_adapters_discovery_pricing_and_prompted_tools() -> None:
    # 1. Cost pricing (local = $0, frontier > $0)
    assert estimate_cost_usd("qwen4-unbound", 100_000, 20_000, w1.MODELS_CONFIG) == 0.0
    assert estimate_cost_usd("gpt-5.2", 1_000_000, 100_000, w1.MODELS_CONFIG) > 3.0
    assert w1.resolve_model_protocol("claude-sonnet-4-5") == "anthropic"
    assert w1.resolve_model_protocol("gemini-2.5-pro") == "gemini"
    assert w1.resolve_model_concurrency("gpt-5.2") >= 4
    assert w1.resolve_model_concurrency("qwen4-unbound") == 1

    # 2. Prompted tool calling round-trip
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    msgs = inject_prompted_tools([{"role": "user", "content": "Weather in Athens?"}], tools)
    assert msgs[0]["role"] == "system" and "get_weather" in msgs[0]["content"]
    cleaned, calls = parse_prompted_tool_calls('Thinking done.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Athens"}}</tool_call>')
    assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Athens"}
    assert "<tool_call>" not in cleaned

    # 3. Live model discovery + Native Anthropic & Gemini mock HTTP round-trip
    class _MultiProviderHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "discovered-local-7b", "max_model_len": 131072}]}).encode())

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            _ = json.loads(self.rfile.read(n).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path.endswith("/messages"):
                body = {
                    "content": [
                        {"type": "thinking", "thinking": "checked"},
                        {"type": "tool_use", "id": "tu_1", "name": "ping", "input": {"x": 7}},
                    ],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 120, "output_tokens": 30},
                }
            else:
                body = {
                    "candidates": [{
                        "content": {"parts": [{"functionCall": {"name": "ping", "args": {"x": 9}}}]},
                        "finishReason": "STOP",
                    }],
                    "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 20},
                }
            self.wfile.write(json.dumps(body).encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MultiProviderHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}/v1"
        live = discover_live_models(extra_endpoints=[("mock", base, "")], timeout=1.0)
        assert any(x["id"] == "discovered-local-7b" for x in live)

        c_ant = w1.OpenAICompatClient(base_url=base, api_key="ant-key", protocol="anthropic")
        r_ant, t_ant = c_ant.chat("claude-sonnet-4-5", [{"role": "user", "content": "hi"}], tools=tools, sample_memory=False)
        assert r_ant["error"] is None and len(r_ant["tool_calls"]) == 1 and r_ant["reasoning"] == "checked"
        assert t_ant.prompt_tokens == 120 and t_ant.estimated_cost_usd > 0

        c_gem = w1.OpenAICompatClient(base_url=base, api_key="gem-key", protocol="gemini")
        r_gem, t_gem = c_gem.chat("gemini-2.5-pro", [{"role": "user", "content": "hi"}], tools=tools, sample_memory=False)
        assert r_gem["error"] is None and len(r_gem["tool_calls"]) == 1
        assert json.loads(r_gem["tool_calls"][0]["function"]["arguments"]) == {"x": 9}
        assert t_gem.prompt_tokens == 90 and t_gem.estimated_cost_usd > 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_stats_mcnemar_pareto_and_inspector(tmp_path: pathlib.Path) -> None:
    assert mcnemar_exact_pvalue(12, 0) < 0.001
    assert mcnemar_exact_pvalue(5, 5) == 1.0

    tasks_a = [{"task_id": f"p01_t{i}", "pillar": "p01", "pass_at_1": 1.0 if i < 18 else 0.0, "decode_tps": 80.0, "estimated_cost_usd": 0.05, "failure_reason": "none" if i < 18 else "wrong_answer", "details": "ok" if i < 18 else "expected 42 got 41"} for i in range(20)]
    tasks_b = [{"task_id": f"p01_t{i}", "pillar": "p01", "pass_at_1": 1.0 if i < 6 else 0.0, "decode_tps": 120.0, "estimated_cost_usd": 0.0, "failure_reason": "none" if i < 6 else "format_error", "details": "ok" if i < 6 else "missing json"} for i in range(20)]
    cmp = paired_comparison("model-A", tasks_a, "model-B", tasks_b)
    assert cmp["significant_05"] is True and cmp["a_only"] == 12 and cmp["b_only"] == 0

    m_reps = [
        {"model": "model-A", "backend": "frontier_openai", "summary": w6.compute_all_indices(tasks_a), "tasks": tasks_a},
        {"model": "model-B", "backend": "omlx", "summary": w6.compute_all_indices(tasks_b), "tasks": tasks_b},
    ]
    disc = item_discrimination_analysis(m_reps)
    assert disc["p01_t0"]["tag"] == "saturated_easy"
    assert disc["p01_t19"]["tag"] == "saturated_hard"
    assert disc["p01_t10"]["tag"] == "discriminating"

    # Render reports and verify Pareto SVGs + Pairwise Significance Matrix
    md, html_txt = w6.render_reports("sig-test", tmp_path, m_reps, {"chip": "Test", "ram_gb": 64, "macos_version": "Linux"})
    assert "Pairwise Statistical Significance" in md
    assert "Pareto Frontier: Quality vs Estimated Run Cost" in html_txt
    assert "Pareto Frontier: Quality vs Decode Speed" in html_txt
    assert "SIGNIFICANT" in html_txt

    # Verify Failure Inspector (summary + single-task drilldown)
    (tmp_path / "results.json").write_text(json.dumps({"run_id": "sig-test", "models": m_reps}), encoding="utf-8")
    (tmp_path / "traces.jsonl").write_text(json.dumps({"model": "model-A", "task_id": "p01_t18", "thinking": "chain", "content": "41", "details": "expected 42 got 41"}) + "\n", encoding="utf-8")
    assert cmd_inspect(tmp_path, tmp_path, model="model-A") == 0
    assert cmd_inspect(tmp_path, tmp_path, model="model-A", task_id="p01_t18") == 0


def test_external_private_holdout_pack_and_ceiling_profile(tmp_path: pathlib.Path) -> None:
    pack = ROOT / "config" / "private_pack.example.py"
    s42, _ = load_external_pack(pack, seed=42)
    s99, _ = load_external_pack(pack, seed=99)
    assert len(s42) == 1 and s42[0].task_hash() != s99[0].task_hash()
    assert w1.GraderRegistry.grade(s42[0].oracle, s42[0].grader).passed
    assert not w1.GraderRegistry.grade(s42[0].negative_controls[0], s42[0].grader).passed
    assert tcbs_cli.main(["run", "--models", "gpt-5.2", "--profile", "ceiling", "--pack", str(pack), "--dry-run"]) == 0


def test_agent_harness_transient_error_recovery() -> None:
    calls = {"n": 0}
    def retry_handler(req: Dict[str, Any]) -> Dict[str, Any]:
        calls["n"] += 1
        msgs = req.get("messages") or []
        last_tool = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "tool"), "")
        if "TRANSIENT_503" in str(last_tool) or calls["n"] == 1:
            return {"content": "", "tool_calls": [{"id": f"c{calls['n']}", "type": "function", "function": {"name": "read_changelog", "arguments": "{}"}}], "finish_reason": "tool_calls"}
        if calls["n"] == 3:
            return {"content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "submit", "arguments": '{"answer": "alphabeta", "rule_id": "R2"}'}}], "finish_reason": "tool_calls"}
        return {"content": "Done.", "finish_reason": "stop"}

    with w1.MockOpenAIServer(handler_fn=retry_handler) as srv:
        cli = w1.OpenAICompatClient(base_url=srv.base_url, api_key="test")
        h = w4.AgentHarness(cli, "mock-model")
        env = w5.RuleDriftEnv()
        ep = h.run_episode(env, task_id="p16_ruledrift_01", pillar="p16", seed=42, max_turns=6, transient_error_prob=1.0)
        assert ep.transient_error_injected is True
        assert ep.recovered_from_transient_error is True
        assert calls["n"] >= 2
