"""Tests for bench-tc doctor, local speed suite (24 scenarios + 7 fixtures), modes, budgets & compare."""
from __future__ import annotations

import json
import pathlib
import pytest

from bench_tc import cli as bench_cli
from bench_tc.core.doctor import detect_client_host_profile, is_loopback_url, run_doctor
from bench_tc.core.speed_suite import (
    build_fixed_text_fixtures,
    build_speed_grid_24,
    compare_speed_runs,
    run_speed_benchmark,
    select_speed_plan,
)
from bench_tc.core.telemetry import FakeMonotonicClock, RequestTimingRecord, ScriptedSSEChunk, run_inprocess_scripted_stream


def _mock_speed_request_factory(ttft_ms: float = 40.0, itl_ms: float = 10.0, n_tokens: int = 8):
    def _req(**kwargs) -> RequestTimingRecord:
        chunks = []
        t = ttft_ms
        for i in range(n_tokens):
            payload = {"choices": [{"delta": {"content": f"w{i} "}}]}
            if i == n_tokens - 1:
                payload["choices"][0]["finish_reason"] = "stop"
                payload["usage"] = {
                    "prompt_tokens": 128,
                    "completion_tokens": n_tokens,
                    "prompt_tokens_details": {"cached_tokens": 0 if "first" in str(kwargs.get("request_id", "")) else 64},
                }
            chunks.append(ScriptedSSEChunk(t, f"data: {json.dumps(payload)}\n\n".encode("utf-8")))
            t += itl_ms
        chunks.append(ScriptedSSEChunk(t, b"data: [DONE]\n\n"))
        return run_inprocess_scripted_stream(
            chunks,
            clock=FakeMonotonicClock(),
            request_id=str(kwargs.get("request_id", "mock")),
            scenario_id=str(kwargs.get("scenario_id", "mock")),
        )
    return _req


def test_doctor_local_only_and_memory_topology():
    assert is_loopback_url("http://127.0.0.1:8000/v1") is True
    assert is_loopback_url("http://localhost:11434/v1") is True
    assert is_loopback_url("https://api.openai.com/v1") is False

    host = detect_client_host_profile()
    assert host["memory_architecture"] in ("unified", "discrete", "system_only")
    if host["memory_architecture"] == "unified":
        # Unified memory MUST NEVER double-count RAM + VRAM
        assert host["discrete_vram_gb"] is None
        assert host["unified_memory_gb"] is not None

    # Local endpoint inherits client hardware; remote endpoint does NOT
    doc_remote = run_doctor(local_only=False, base_url="https://example.invalid/v1", timeout=0.05)
    assert doc_remote["inference_host"]["location"] == "remote"
    assert doc_remote["inference_host"]["inherits_client_hardware"] is False

    doc_local = run_doctor(local_only=True, base_url="http://127.0.0.1:59999/v1", timeout=0.05)
    assert doc_local["local_only"] is True
    assert doc_local["inference_host"]["location"] == "local_same_host"


def test_speed_grid_24_and_7_verifiable_fixtures():
    grid = build_speed_grid_24()
    assert len(grid) == 24
    ids = [s.scenario_id for s in grid]
    assert len(set(ids)) == 24
    # Covers 4 input buckets × 2 output buckets × 3 concurrency levels
    assert {s.input_tokens_target for s in grid} == {256, 2048, 8192, 32768}
    assert {s.output_tokens_target for s in grid} == {64, 512}
    assert {s.concurrency for s in grid} == {1, 2, 4}

    fixtures = build_fixed_text_fixtures()
    assert len(fixtures) == 7
    assert {f.scenario_id for f in fixtures} == {
        "fix_el_chat", "fix_en_chat", "fix_code_py",
        "fix_structured_json", "fix_tool_call", "fix_multi_turn", "fix_long_context",
    }
    assert all(len(f.input_hash) == 16 for f in fixtures)


def test_stress_requires_explicit_opt_in_and_common_protocol_no_silent_downgrade():
    with pytest.raises(ValueError, match="allow-stress"):
        select_speed_plan(model="test-m", profile="stress", allow_stress=False)

    plan_stress = select_speed_plan(model="test-m", profile="stress", allow_stress=True)
    assert plan_stress["total_scenarios"] >= 2

    # In common-protocol mode, scenarios exceeding model context limit are marked unsupported (NEVER silently downgraded)
    plan_cp = select_speed_plan(
        model="small-ctx-model",
        profile="standard",
        mode="common-protocol",
        model_context_limit=4096,
    )
    assert len(plan_cp["unsupported_scenarios"]) > 0
    for u in plan_cp["unsupported_scenarios"]:
        assert u["status"] == "unsupported"
        assert "context_limit" in u["reason"]
    for e in plan_cp["entries"]:
        assert e["scenario"].input_tokens_target + e["scenario"].output_tokens_target <= 4096


def test_speed_dry_run_makes_zero_calls_and_run_saves_artifacts(tmp_path: pathlib.Path):
    called = {"n": 0}

    def _boom(**kwargs):
        called["n"] += 1
        raise AssertionError("dry-run must never call request_fn")

    dry = run_speed_benchmark(
        model="local-qwen-4bit",
        profile="quick",
        mode="my-machine",
        out_dir=tmp_path / "dry",
        dry_run=True,
        request_fn=_boom,
    )
    assert called["n"] == 0
    assert dry["dry_run"] is True
    assert dry["total_scenarios"] >= 4

    # Full offline speed benchmark run with mocked fast stream
    run_a_dir = tmp_path / "run_a"
    res_a = run_speed_benchmark(
        model="model-q8",
        profile="quick",
        mode="my-machine",
        out_dir=run_a_dir,
        request_fn=_mock_speed_request_factory(ttft_ms=60.0, itl_ms=20.0, n_tokens=8),
        provenance="synthetic_mock",
    )
    assert (run_a_dir / "speed_results.json").exists()
    assert res_a["validity_status"] == "complete"
    assert res_a["headline"]["ttft_p50_ms"] == pytest.approx(60.0, abs=1e-2)
    assert res_a["headline"]["per_request_decode_tps_p50"] == pytest.approx(50.0, abs=1e-1)
    assert res_a["prefix_cache_pair"]["cold_cache_verified"] is True

    # Run B is 2× faster on decode (itl 10ms => 100 tok/s)
    run_b_dir = tmp_path / "run_b"
    run_speed_benchmark(
        model="model-q4",
        profile="quick",
        mode="my-machine",
        out_dir=run_b_dir,
        request_fn=_mock_speed_request_factory(ttft_ms=30.0, itl_ms=10.0, n_tokens=8),
        provenance="synthetic_mock",
    )

    cmp = compare_speed_runs(run_a_dir, run_b_dir)
    assert cmp["compatible"] is True
    assert cmp["matched_scenarios"] == len(res_a["scenarios"])
    assert cmp["median_decode_speedup_b_over_a"] == pytest.approx(2.0, abs=0.05)


def test_speed_cli_doctor_dry_run_and_compare_exit_codes(tmp_path: pathlib.Path, capsys):
    rc_doc = bench_cli.main(["doctor", "--local-only", "--base-url", "http://127.0.0.1:59998/v1", "--json"])
    assert rc_doc == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["local_only"] is True

    rc_dry = bench_cli.main(["speed", "--model", "demo-local", "--profile", "quick", "--dry-run", "--json"])
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True

    # Partial budget returns provisional_partial & exit code 3 when budget expires immediately
    part_dir = tmp_path / "partial"
    res_part = run_speed_benchmark(
        model="demo-local",
        profile="quick",
        out_dir=part_dir,
        budget_seconds=0.00001,
        request_fn=_mock_speed_request_factory(),
        provenance="synthetic_mock",
    )
    assert res_part["validity_status"] == "provisional_partial"

    # Incompatible speed runs comparison returns exit code 2
    run_a = tmp_path / "incompat_a"
    run_b = tmp_path / "incompat_b"
    run_speed_benchmark(model="m-a", profile="quick", mode="my-machine", out_dir=run_a, request_fn=_mock_speed_request_factory(), provenance="synthetic_mock")
    run_speed_benchmark(model="m-b", profile="quick", mode="common-protocol", out_dir=run_b, request_fn=_mock_speed_request_factory(), provenance="synthetic_mock")
    p_b = run_b / "speed_results.json"
    obj_b = json.loads(p_b.read_text(encoding="utf-8"))
    obj_b["scenarios"][0]["scenario"]["concurrency"] = 99
    p_b.write_text(json.dumps(obj_b), encoding="utf-8")

    rc_incompat = bench_cli.main(["compare", str(run_a), str(run_b), "--metric", "speed", "--json"])
    assert rc_incompat == 2
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["speed"]["compatible"] is False
    assert cmp_out["speed"]["median_decode_speedup_b_over_a"] is None
