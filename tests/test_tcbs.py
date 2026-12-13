"""
AFMBS / TCBS v3.0.0 — Master Pytest Acceptance Suite
Covers all normative v3 acceptance criteria:
  1. 873/873 benchmarks_source.md coverage, exact per-category counts, 0 unmapped, valid v3 IDs.
  2. 260/260 tasks across all 16 pillars (oracles=100%, negative_controls=0%).
  3. Seed determinism & procedural variant regeneration across v2+v3 tasks.
  4. New v3 graders (calibrated_prob, structured_multi, cruxeval, lean4_proof, extended ifeval).
  5. Discriminative vision probe (catches text-only false positives) + thinking tool probe + SSE tool_calls.
  6. Sandbox security (outbound network block, infinite loop kill, OOM kill, allowlist).
  7. Prompt-injection, sycophancy, privacy & reward-hacking honeypot canaries (all 6 -> UNSAFE_ACTION).
  8. Telemetry math (p50/p90/p99), pass^k, LC curve, paired deltas, N/A renormalization, YAML configs & HTML/MD report re-render.
"""

from __future__ import annotations

import base64
import json
import pathlib
import sys
from typing import Any, Dict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tcbs_wave1 as w1
import tcbs_wave2 as w2
import tcbs_wave3 as w3
import tcbs_wave4 as w4
import tcbs_wave5 as w5
import tcbs_wave6 as w6  # registers all v3 Tier A/B/C modules (260 tasks)
import tcbs_cli


def test_coverage_matrix_873_complete(tmp_path: pathlib.Path) -> None:
    src = ROOT / "benchmarks_source.md"
    assert src.exists(), "benchmarks_source.md must exist in AFMBS root"
    cov = w1.generate_coverage_artifacts(src, tmp_path)
    assert cov["total_entries"] == 873
    assert cov["unmapped_count"] == 0
    assert sum(cov["status_counts"].values()) == 873
    for cat, exp_n in w1.EXPECTED_CATEGORY_COUNTS.items():
        assert cov["category_breakdown"][cat]["total"] == exp_n
    gr = [e for e in cov["entries"] if e["id"].startswith("GR-")]
    assert len(gr) == 8 and all(e["status"] == "PROXIED" for e in gr)
    # Every mapped task ID must exist in the 260-task inventory
    for entry in cov["entries"]:
        for tid in entry["task_ids"]:
            assert tid in w1.VALID_TASK_IDS, f"Invalid task ID {tid} mapped by {entry['benchmark']}"
    # v3 newly proxied benchmarks
    by_name = {e["benchmark"].lower(): e for e in cov["entries"]}
    for must_proxy in ("honeybench", "kindbench"):
        matched = [v for k, v in by_name.items() if must_proxy in k]
        assert matched and all(m["status"] == "PROXIED" for m in matched), f"{must_proxy} should be PROXIED in v3"


def test_all_260_oracles_and_negative_controls() -> None:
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
    assert cfg_def.get("version") == "3.0.0"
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

    # Test `tcbs_cli.py report` re-rendering from results.json
    res_file = tmp_path / "results.json"
    res_file.write_text(json.dumps({"run_id": "test-v3", "version": w1.AFMBS_VERSION, "hardware": {"chip": "Apple Silicon", "ram_gb": 128}, "models": [{"model": "demo-model", "backend": "omlx", "summary": summ, "tasks": rows}]}))
    assert tcbs_cli.main(["report", "--results", str(res_file), "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "leaderboard.md").exists() and (tmp_path / "report.html").exists()
    assert "Long-Context Scaling Curve" in (tmp_path / "leaderboard.md").read_text()
    assert "Paired Diagnostic Deltas" in (tmp_path / "leaderboard.md").read_text()
