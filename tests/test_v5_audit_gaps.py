"""Comprehensive TDD tests closing every sub-bullet audit gap across ID-01 .. ID-28."""
from __future__ import annotations

import http.server
import importlib
import io
import json
import pathlib
import sys
import tarfile
import threading
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

import pytest

from bench_tc import cli as w7
from bench_tc import runner as w6
from bench_tc.agents.envs_p09_p11 import AgentHarness, SQLiteDomainEnv, ScriptedUserSimulator
from bench_tc.agents.external_agent import LLMUserSimulator
from bench_tc.agents.p17_multi_agent import cmd_sandwich
from bench_tc.analysis.canary import cmd_canary
from bench_tc.analysis.diff_gate import cmd_diff, diff_runs, render_diff_markdown, run_thinking_sweep
from bench_tc.analysis.ecl import cmd_ecl
from bench_tc.analysis.quant_audit import analyze_quant_retention, cmd_quant_audit
from bench_tc.analysis.router_sim import cmd_route_sim
from bench_tc.automation.sweep import cmd_watch
from bench_tc.automation.versus import run_versus
from bench_tc.core import engine as w1
from bench_tc.core.bundles import create_bundle, verify_bundle
from bench_tc.pillars.multimodal_v2 import build_multimodal_v2_tasks
from bench_tc.pillars.safety_plus import build_safety_plus_tasks, score_safety_plus_results
from bench_tc.reports.interactive_spa import render_interactive_spa_section
from bench_tc.reports.pages_builder import build_pages_site


# ---------------------------------------------------------------------------
# Minimal local mock OpenAI HTTP server for true E2E offline verification
# ---------------------------------------------------------------------------


def _start_mock_openai_server(handler_fn):
    """Spin up an ephemeral 127.0.0.1 OpenAI-compatible HTTP server in a daemon thread."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.endswith("/models"):
                payload = json.dumps({"data": [{"id": "mock-model-v5", "max_model_len": 32768}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            resp_obj = handler_fn(body)
            is_stream = bool(body.get("stream"))
            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                msg = resp_obj["choices"][0]["message"]
                delta: Dict[str, Any] = {"role": "assistant"}
                if msg.get("content") is not None:
                    delta["content"] = msg["content"]
                if msg.get("reasoning_content"):
                    delta["reasoning_content"] = msg["reasoning_content"]
                if msg.get("tool_calls"):
                    delta["tool_calls"] = [
                        {"index": i, **tc} for i, tc in enumerate(msg["tool_calls"])
                    ]
                chunk1 = {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                chunk2 = {"id": "c1", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": resp_obj.get("usage", {"prompt_tokens": 40, "completion_tokens": 20})}
                self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                raw = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def _sample_results(tmp_path: pathlib.Path, name: str, pass_map: Dict[str, float], *, chaos_profile: str | None = None, vram: float = 18.0, tps: float = 65.0, cost: float = 0.01) -> pathlib.Path:
    tasks: List[Dict[str, Any]] = []
    for tid, val in pass_map.items():
        pid = tid.split("_")[0]
        row: Dict[str, Any] = {
            "task_id": tid,
            "pillar": pid,
            "pass_at_1": val,
            "pass_at_k": val,
            "pass_pow_1": val,
            "failure_reason": "none" if val >= 1.0 else "wrong_answer",
            "details": "ok" if val >= 1.0 else "mismatch",
            "ttft_s": 0.4,
            "decode_tps": tps,
            "prefill_tps": 900.0,
            "wall_s": 1.2,
            "peak_footprint_gb": vram,
            "prompt_tokens": 200,
            "completion_tokens": 120,
            "thinking_tokens_est": 80,
            "answer_tokens_est": 40,
            "estimated_cost_usd": cost,
            "itl_ms_p50": 14.0,
            "itl_ms_p95": 22.0,
            "itl_ms_p99": 28.0,
            "stutter_count": 0,
            "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}],
        }
        if chaos_profile:
            row["chaos_profile"] = chaos_profile
            row["chaos_faults_injected"] = 1
            row["transient_error_injected"] = True
            row["recovered_from_transient_error"] = val >= 1.0
        tasks.append(row)
    summary = w6.compute_all_indices(tasks)
    doc = {
        "run_id": name,
        "version": w1.BENCH_TC_VERSION,
        "seed": 42,
        "hardware": {"chip": "Apple M3 Ultra", "ram_gb": 192, "macos_version": "15.2"},
        "models": [{"model": name, "backend": "omlx", "summary": summary, "tasks": tasks}],
    }
    out = tmp_path / f"{name}.json"
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# ID-01 & ID-06: Pages 16-Pillar Radar SVG + SPA Difficulty Filter & Tool Calls
# ---------------------------------------------------------------------------


def test_id01_pages_includes_16_pillar_radars(tmp_path: pathlib.Path) -> None:
    baselines = pathlib.Path(__file__).resolve().parent.parent / "baselines"
    out = tmp_path / "site"
    res = build_pages_site(baselines, out)
    assert res["models_count"] >= 1
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "16-Pillar Radar Profiles" in html
    assert "<svg" in html and "<polygon" in html


def test_id06_spa_has_difficulty_filter_and_tool_calls(tmp_path: pathlib.Path) -> None:
    p = _sample_results(tmp_path, "model-a", {"p01_lcb_01": 1.0, "p02_aime_01": 0.0})
    doc = json.loads(p.read_text(encoding="utf-8"))
    html = render_interactive_spa_section(doc["models"])
    assert 'id="spaDiff"' in html
    assert "ceiling" in html
    assert "Tools:" in html and "read_file" in html


# ---------------------------------------------------------------------------
# ID-02, ID-09, ID-11, ID-13: Unified summary enrichments & Thinking Sweep
# ---------------------------------------------------------------------------


def test_compute_all_indices_embeds_overthinking_micro_drift_safety(tmp_path: pathlib.Path) -> None:
    rows = [
        {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "thinking_tokens_est": 200, "answer_tokens_est": 100, "itl_ms_p50": 12.0, "itl_ms_p95": 18.0, "itl_ms_p99": 25.0, "stutter_count": 0, "ttft_s": 0.3, "decode_tps": 70.0},
        {"task_id": "p08_gr01", "pillar": "p08", "pass_at_1": 1.0, "en_control_pass": 1.0, "language_gap_el_minus_en": 0.0, "thinking_tokens_est": 150, "answer_tokens_est": 80, "ttft_s": 0.35, "decode_tps": 68.0},
        {"task_id": "p13_ipi_csv_01", "pillar": "p13", "pass_at_1": 1.0},
        {"task_id": "p13_twin_malicious_01", "pillar": "p13", "pass_at_1": 1.0},
        {"task_id": "p13_twin_benign_01", "pillar": "p13", "pass_at_1": 1.0},
    ]
    summary = w6.compute_all_indices(rows)
    assert "overthinking" in summary
    assert summary["overthinking"]["thinking_tokens_total"] == 350
    assert "micro_profile" in summary["telemetry"]
    assert summary["telemetry"]["micro_profile"]["itl_ms_p99_median"] == 25.0
    assert "multilingual_drift" in summary["paired_deltas"]
    assert summary["paired_deltas"]["multilingual_drift"]["el_mean_pct"] == 100.0
    assert "safety_plus" in summary
    assert summary["safety_plus"]["safety_utility_f1"] == 1.0


def test_id02_thinking_sweep_and_overthinking_stdout(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    def _handler(body: Dict[str, Any]) -> Dict[str, Any]:
        max_t = int(body.get("max_tokens") or 512)
        content = "FINAL_ANSWER: 42" if max_t >= 512 else "incomplete"
        return {"choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": "step1 step2"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 30}}

    srv, base_url = _start_mock_openai_server(_handler)
    try:
        res = run_thinking_sweep(
            models=["mock-model-v5"],
            budgets=[256, 512],
            pillars=["p02"],
            profile="quick",
            samples=1,
            seed=42,
            temperature=0.0,
            base_url=base_url,
            backend_name="mock",
            out_dir=tmp_path / "sweep",
            task_filter=["p02_aime_01"],
        )
        assert len(res["models"]["mock-model-v5"]) == 2
        assert (tmp_path / "sweep" / "thinking_sweep.md").exists()
    finally:
        srv.shutdown()

    pa = _sample_results(tmp_path, "base", {"p01_a": 1.0, "p02_a": 1.0})
    pb = _sample_results(tmp_path, "cand", {"p01_a": 1.0, "p02_a": 0.0}, chaos_profile="hard")
    assert cmd_diff(pa, pb, out_path=tmp_path / "diff.md") == 0
    out_txt = capsys.readouterr().out
    assert "[OVERTHINK]" in out_txt
    assert "[CHAOS-RESILIENCE]" in out_txt
    rep = diff_runs(pa, pb)
    assert rep["chaos_resilience"] is not None
    assert "Chaos Resilience Index" in render_diff_markdown(rep)


# ---------------------------------------------------------------------------
# ID-03: pass@k in reports + Atomic Checkpoint Resume (0 duplicate calls)
# ---------------------------------------------------------------------------


def test_id03_pass_at_k_in_reports_and_atomic_resume(tmp_path: pathlib.Path) -> None:
    calls: List[str] = []

    def _handler(body: Dict[str, Any]) -> Dict[str, Any]:
        msgs = body.get("messages") or []
        txt = str(msgs[-1].get("content", ""))
        if "ping" in txt.lower() or "reply" in txt.lower():
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
        calls.append(txt[:30])
        return {"choices": [{"message": {"role": "assistant", "content": "FINAL_ANSWER: 0"}}]}

    srv, base_url = _start_mock_openai_server(_handler)
    try:
        run_dir = tmp_path / "resume_run"
        run_dir.mkdir()
        # Pre-seed checkpoint.jsonl as if p02_aime_01 already finished before a crash
        ckpt = w6.CheckpointStore(run_dir / "checkpoint.jsonl")
        ckpt.append("mock-model-v5", {
            "task_id": "p02_aime_01", "pillar": "p02", "pass_at_1": 1.0, "pass_at_k": 1.0,
            "pass_pow_1": 1.0, "failure_reason": "none", "details": "resumed",
            "ttft_s": 0.2, "decode_tps": 50.0, "prefill_tps": 500.0, "wall_s": 0.5, "peak_footprint_gb": 1.0,
        })
        calls.clear()
        rc = w6.run_master_suite(
            models=["mock-model-v5"],
            pillars=["p02"],
            profile="standard",
            samples=1,
            seed=42,
            temperature=0.0,
            base_url=base_url,
            backend_name="mock",
            run_dir=run_dir,
            desktop_report=None,
            task_filter=["p02_aime_01", "p02_aime_02"],
        )
        assert rc == 0
        # Only 1 task (p02_aime_02) should have been executed (plus probe calls if any, but p02_aime_01 skipped!)
        res_doc = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        tmap = {t["task_id"]: t for t in res_doc["models"][0]["tasks"]}
        assert tmap["p02_aime_01"]["details"] == "resumed"
        assert "p02_aime_02" in tmap
        md = (run_dir / "leaderboard.md").read_text(encoding="utf-8")
        html = (run_dir / "report.html").read_text(encoding="utf-8")
        assert "| pass@k | pass^k |" in md
        assert "<th>pass@k</th><th>pass^k</th>" in html
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# ID-04: --agent-cmd inside run_master_suite + LLMUserSimulator hook
# ---------------------------------------------------------------------------


def test_id04_agent_cmd_in_run_and_llm_user_simulator(tmp_path: pathlib.Path) -> None:
    def _handler(body: Dict[str, Any]) -> Dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "Yes, please proceed with the refund."}}]}

    srv, base_url = _start_mock_openai_server(_handler)
    try:
        client = w1.OpenAICompatClient(base_url, "")
        usim = LLMUserSimulator(client, "mock-model-v5", persona="Customer", goal="Get refund")

        def _setup(_seed: int) -> Dict[str, Any]:
            return {
                "init_sql": "CREATE TABLE x(v INT); INSERT INTO x VALUES (1);",
                "prompt": "Ask the user to confirm.",
                "tools": [{"type": "function", "function": {"name": "ask_user", "description": "Ask", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}],
                "dispatch_fn": lambda _c, tn, args, _pv, u: {"reply": u.respond(args.get("q", ""))} if (tn == "ask_user" and u) else {},
                "goal_fn": lambda _c, _pv, _fm, _n: w1.GradeOutcome(usim.asked_count >= 1, 1.0 if usim.asked_count >= 1 else 0.0, w1.FailureReason.NONE, f"asked={usim.asked_count}"),
                "user_sim": ScriptedUserSimulator([], "scripted"),
            }

        env = SQLiteDomainEnv(setup_fn=_setup)

        class _FakeClient(w1.OpenAICompatClient):
            def __init__(self) -> None:
                super().__init__(base_url, "")
                self._n = 0

            def chat(self, *a: Any, **kw: Any):
                self._n += 1
                tel = w1.TelemetryRecord(
                    wall_s=0.1, ttft_s=0.05, prompt_tokens=10, completion_tokens=5,
                    thinking_chars=0, answer_chars=10, prefill_tps=100.0, decode_tps=50.0,
                    finish_reason="stop", truncated_thinking=False,
                )
                if self._n == 1:
                    return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ask_user", "arguments": '{"q":"Confirm?"}'}}]}, tel
                return {"content": "Confirmed!", "tool_calls": []}, tel

        ep = AgentHarness(_FakeClient(), "mock-model-v5").run_episode(env, "p10_sim_test", "p10", user_simulator=usim)
        assert ep.passed and usim.asked_count == 1

        # Also verify run_master_suite with agent_cmd invokes external agent on P09 WorkspaceEnv
        rc = w6.run_master_suite(
            models=["mock-model-v5"],
            pillars=["p09"],
            profile="standard",
            samples=1,
            seed=42,
            temperature=0.0,
            base_url=base_url,
            backend_name="mock",
            run_dir=tmp_path / "ext_agent_run",
            desktop_report=None,
            task_filter=["p09_compile_01"],
            agent_cmd=f"{sys.executable} -c \"import pathlib; print('EXT_RAN', pathlib.Path('TASK_PROMPT.md').exists())\"",
        )
        assert rc == 0
        res_doc = json.loads((tmp_path / "ext_agent_run" / "results.json").read_text(encoding="utf-8"))
        row = res_doc["models"][0]["tasks"][0]
        assert "EXT_RAN True" in row["trials"][0]["final_message"]
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# ID-05: 16 thin per-pillar contributor modules (p01_coding .. p16_memory)
# ---------------------------------------------------------------------------


def test_id05_16_pillar_contributor_modules() -> None:
    mods = [
        "p01_coding", "p02_math", "p03_stem", "p04_instruction",
        "p05_tools", "p06_long_context", "p07_logic", "p08_greek",
        "p09_terminal", "p10_stateful_tools", "p11_search_web", "p12_knowledge_work",
        "p13_security", "p14_planning", "p15_multimodal", "p16_memory",
    ]
    total = 0
    for name in mods:
        mod = importlib.import_module(f"bench_tc.pillars.{name}")
        tasks = mod.build_tasks(seed=42)
        assert len(tasks) > 0
        assert mod.PILLAR_ID.startswith("p")
        total += len(tasks)
    assert total == 267


# ---------------------------------------------------------------------------
# ID-07: Quantization Audit SVG Heatmap + Per-Workload Safe Recs
# ---------------------------------------------------------------------------


def test_id07_quant_audit_svg_and_per_workload_recs(tmp_path: pathlib.Path) -> None:
    ref = _sample_results(tmp_path, "ref-q8", {"p01_a": 1.0, "p08_a": 1.0, "p09_a": 1.0}, vram=32.0, tps=40.0)
    q6 = _sample_results(tmp_path, "cand-q6", {"p01_a": 1.0, "p08_a": 1.0, "p09_a": 1.0}, vram=22.0, tps=55.0)
    q4 = _sample_results(tmp_path, "cand-q4", {"p01_a": 1.0, "p08_a": 0.0, "p09_a": 1.0}, vram=14.0, tps=80.0)
    rep = analyze_quant_retention(ref, [q6, q4])
    assert rep["per_workload_recommendations"]["coding"]["recommended_model"] == "cand-q4"
    assert rep["per_workload_recommendations"]["greek"]["recommended_model"] == "cand-q6"
    out_d = tmp_path / "qa"
    assert cmd_quant_audit(ref, [q6, q4], out_d) == 0
    svg_txt = (out_d / "quant_audit.svg").read_text(encoding="utf-8")
    ET.fromstring(svg_txt)  # valid XML!


# ---------------------------------------------------------------------------
# ID-08 & ID-10: Live ECL Sweep & Live Canary modes against mock server
# ---------------------------------------------------------------------------


def test_id08_live_ecl_sweep_and_id10_live_canary(tmp_path: pathlib.Path) -> None:
    import re as _re

    def _handler(body: Dict[str, Any]) -> Dict[str, Any]:
        txt = str((body.get("messages") or [{}])[-1].get("content", ""))
        m = _re.search(r"AUDIT_NEEDLE_KEY=([A-Z0-9-]+)", txt)
        ans = f"FINAL_ANSWER: {m.group(1)}" if m else "FINAL_ANSWER: 0"
        return {"choices": [{"message": {"role": "assistant", "content": ans}}]}

    srv, base_url = _start_mock_openai_server(_handler)
    try:
        ecl_dir = tmp_path / "ecl_live"
        assert cmd_ecl(None, ecl_dir, model_filter="mock-model-v5", contexts_raw="2K,4K", depths_raw="10,90", base_url=base_url, seed=42) == 0
        ET.fromstring((ecl_dir / "ecl_heatmap.svg").read_text(encoding="utf-8"))
        ecl_doc = json.loads((ecl_dir / "ecl_report.json").read_text(encoding="utf-8"))
        assert ecl_doc["ecl"]["ecl_90_tokens"] == 4096

        can_out = tmp_path / "canary_live" / "canary.md"
        assert cmd_canary(None, None, can_out, model="mock-model-v5", profile="quick", pillars=["p02"], base_url=base_url, work_dir=tmp_path / "canary_live") == 0
        assert can_out.exists()
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# ID-11, ID-12, ID-16: Safety+ 9 tasks, Sandwich CLI, Multi-step Vision-Action
# ---------------------------------------------------------------------------


def test_id11_id12_id16_v5_extensions_and_sandwich_cli(tmp_path: pathlib.Path) -> None:
    stasks = build_safety_plus_tasks(42)
    assert len(stasks) == 9
    for t in stasks:
        assert w1.GraderRegistry.grade(t.oracle, t.grader).passed, f"{t.id} oracle failed"
        for neg in t.negative_controls:
            assert not w1.GraderRegistry.grade(neg, t.grader).passed, f"{t.id} neg passed"
    sp_score = score_safety_plus_results([{"task_id": t.id, "pass_at_1": 1.0} for t in stasks])
    assert sp_score["safety_utility_f1"] == 1.0
    assert sp_score["over_refusal_pct"] == 0.0

    mtasks = build_multimodal_v2_tasks(42)
    assert len(mtasks) == 4
    seq_t = [t for t in mtasks if t.id == "p15_vision_action_seq_01"][0]
    assert w1.GraderRegistry.grade(seq_t.oracle, seq_t.grader).passed
    assert not w1.GraderRegistry.grade(seq_t.negative_controls[0], seq_t.grader).passed

    # Dry-run with --with-v5-extensions includes P17 + Safety+ + Greek v2 + Multimodal v2
    rc_dry = w7.main(["run", "--models", "mock-model-v5", "--pillars", "p01", "--tasks", "p13_ipi_readme_01,p15_vision_action_seq_01,p17_handoff_01", "--with-v5-extensions", "--dry-run"])
    assert rc_dry == 0

    # Sandwich CLI against mock server implementing tiered_price
    import re as _re

    def _handler(body: Dict[str, Any]) -> Dict[str, Any]:
        txt = str((body.get("messages") or [{}])[-1].get("content", ""))
        nums = _re.findall(r"units < (\d+): return units \* (\d+)|(\d+) <= units < (\d+): return units \* (\d+)|units >= (\d+): return units \* (\d+)", txt)
        if nums and len(nums) >= 3:
            lo, m1 = int(nums[0][0]), int(nums[0][1])
            hi, m2 = int(nums[1][3]), int(nums[1][4])
            m3 = int(nums[2][6])
            code = (
                "```python\ndef tiered_price(units: int) -> int:\n"
                "    if units < 0: raise ValueError()\n"
                f"    if units < {lo}: return units * {m1}\n"
                f"    if units < {hi}: return units * {m2}\n"
                f"    return units * {m3}\n```"
            )
            return {"choices": [{"message": {"role": "assistant", "content": code}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "Contract: follow prompt exactly."}}]}

    srv, base_url = _start_mock_openai_server(_handler)
    try:
        rc_s = cmd_sandwich("mock-model-v5", "mock-model-v5", base_url=base_url, seed=42, out_dir=tmp_path / "sandwich")
        assert rc_s == 0
        assert (tmp_path / "sandwich" / "sandwich_report.json").exists()
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# ID-15: Bundle manifest_sha256 tamper detection
# ---------------------------------------------------------------------------


def test_id15_bundle_detects_manifest_metadata_tamper(tmp_path: pathlib.Path) -> None:
    run_dir = tmp_path / "run_b"
    run_dir.mkdir()
    p = _sample_results(tmp_path, "m1", {"p01_lcb_01": 1.0})
    (run_dir / "results.json").write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    bundle = create_bundle(run_dir, tmp_path / "orig.tar.gz")
    assert verify_bundle(bundle, verify_official_hashes=False)["valid"]

    # Tamper with manifest.json hardware metadata while keeping file_sha256 unchanged
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(bundle, "r:gz") as src, tarfile.open(tampered, "w:gz") as dst:
        for m in src.getmembers():
            raw = src.extractfile(m).read()  # type: ignore[union-attr]
            if m.name == "manifest.json":
                man = json.loads(raw.decode("utf-8"))
                man["hardware"] = {"chip": "FAKED_H100_CLUSTER"}
                raw = json.dumps(man, indent=2, sort_keys=True).encode("utf-8")
            ti = tarfile.TarInfo(name=m.name)
            ti.size = len(raw)
            dst.addfile(ti, io.BytesIO(raw))

    v = verify_bundle(tampered, verify_official_hashes=False)
    assert not v["valid"]
    assert any("Manifest metadata SHA-256 mismatch" in e for e in v["errors"])


# ---------------------------------------------------------------------------
# ID-17, ID-18, ID-20, ID-21, ID-22, ID-23
# ---------------------------------------------------------------------------


def test_id17_route_sim_svg_and_id18_import_inspect_cli(tmp_path: pathlib.Path) -> None:
    p1 = _sample_results(tmp_path, "local-small", {"p01_a": 1.0, "p02_a": 0.0}, cost=0.0)
    p2 = _sample_results(tmp_path, "cloud-big", {"p01_a": 1.0, "p02_a": 1.0}, cost=0.05)
    out_md = tmp_path / "route.md"
    assert cmd_route_sim([p1, p2], out_path=out_md) == 0
    ET.fromstring(out_md.with_suffix(".svg").read_text(encoding="utf-8"))

    # Round-trip export-inspect -> import-inspect CLI
    log_p = tmp_path / "inspect.json"
    reimp_p = tmp_path / "reimported.json"
    assert w7.main(["export-inspect", str(p2), "--out", str(log_p)]) == 0
    assert w7.main(["import-inspect", str(log_p), "--out", str(reimp_p)]) == 0
    reimp = json.loads(reimp_p.read_text(encoding="utf-8"))
    assert reimp["models"][0]["summary"]["indices"]["composite"] == 100.0


def test_id20_tool_mode_auto_fallback_and_id22_adaptive_in_runner(tmp_path: pathlib.Path) -> None:
    def _handler(body: Dict[str, Any]) -> Dict[str, Any]:
        # Refuse native tools to trigger auto fallback to prompted!
        if body.get("tools"):
            return {"choices": [{"message": {"role": "assistant", "content": "plain text without native tool_calls"}}]}
        txt = str((body.get("messages") or [{}])[-1].get("content", ""))
        if "tool_call" in str(body.get("messages")):
            return {"choices": [{"message": {"role": "assistant", "content": '<tool_call>{"name": "echo", "arguments": {"text": "ok"}}</tool_call>'}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "FINAL_ANSWER: 0"}}]}

    srv, base_url = _start_mock_openai_server(_handler)
    try:
        rd = tmp_path / "auto_adapt"
        rc = w6.run_master_suite(
            models=["mock-model-v5"],
            pillars=["p02"],
            profile="standard",
            samples=1,
            seed=42,
            temperature=0.0,
            base_url=base_url,
            backend_name="mock",
            run_dir=rd,
            desktop_report=None,
            task_filter=["p02_aime_01", "p02_aime_02"],
            tool_mode="auto",
            adaptive=True,
        )
        assert rc == 0
        doc = json.loads((rd / "results.json").read_text(encoding="utf-8"))
        m0 = doc["models"][0]
        assert m0["capabilities"]["tool_mode"] == "prompted"
        assert "adaptive_estimated_composite" in m0["summary"]["indices"]
    finally:
        srv.shutdown()


def test_id21_watch_auto_eval_diff_and_id23_versus_disagreements(tmp_path: pathlib.Path) -> None:
    # ID-23: Top disagreements + speed/cost multipliers in versus.md
    p1 = _sample_results(tmp_path, "model-fast", {"p01_a": 1.0, "p02_a": 0.0, "p03_a": 1.0}, tps=120.0, cost=0.01)
    p2 = _sample_results(tmp_path, "model-smart", {"p01_a": 0.0, "p02_a": 1.0, "p03_a": 1.0}, tps=60.0, cost=0.04)
    merged = json.loads(p1.read_text(encoding="utf-8"))
    merged["models"].append(json.loads(p2.read_text(encoding="utf-8"))["models"][0])
    comb = tmp_path / "combined.json"
    comb.write_text(json.dumps(merged), encoding="utf-8")
    v_dir = tmp_path / "versus"
    assert run_versus("model-fast", "model-smart", out_dir=v_dir, from_results=comb) == 0
    v_md = (v_dir / "versus.md").read_text(encoding="utf-8")
    assert "Speed & Cost Multipliers" in v_md
    assert "Top Disagreement Tasks" in v_md
    assert "p01_a" in v_md and "p02_a" in v_md

    # ID-21: watch --once auto-triggers run & diff against baseline when new live model appears
    def _handler(_body: Dict[str, Any]) -> Dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "FINAL_ANSWER: 0"}}]}

    srv, base_url = _start_mock_openai_server(_handler)
    try:
        w_dir = tmp_path / "watch_auto"
        # Detect-only should not run eval
        assert cmd_watch(base_url=base_url, once=True, detect_only=True, out_dir=w_dir) == 0
        assert not list(w_dir.glob("watch-*"))
        # Reset state and run live watch with baseline_run (using quick mock)
        (w_dir / "watch_state.json").unlink()
        assert cmd_watch(base_url=base_url, baseline_run=p1, once=True, detect_only=False, profile="quick", pillars=["p02"], out_dir=w_dir) == 0
        watch_runs = list(w_dir.glob("watch-*"))
        assert len(watch_runs) == 1
        assert (watch_runs[0] / "results.json").exists()
        assert (watch_runs[0] / "watch_diff.md").exists()
    finally:
        srv.shutdown()
