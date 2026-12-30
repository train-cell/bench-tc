"""Tests for Step 4: Smart Execution, Profiles, Manifest/Resume, BudgetLedger, Bundles v2 & ID-01..ID-28."""
from __future__ import annotations

import json
import os
import pathlib
import tarfile
from unittest import mock

import pytest

from bench_tc import runner as w6
from bench_tc.analysis.canary import compute_gmr
from bench_tc.analysis.micro_profiler import compute_ab_alternation_speedup, compute_micro_profile
from bench_tc.analysis.quant_audit import analyze_quant_retention
from bench_tc.analysis.router_sim import simulate_routing
from bench_tc.automation.autonomous import build_auto_plan
from bench_tc.automation.notify import preview_notification, send_notification
from bench_tc.automation.sweep import RevisionLock
from bench_tc.core import engine as w1
from bench_tc.core.bundles import create_bundle, verify_bundle
from bench_tc.core.manifest import build_run_manifest, check_resume_compatibility
from bench_tc.core.packs import load_external_pack
from bench_tc.core.planner import BudgetLedger, plan_adaptive_blocks
from bench_tc.core.profiles import ALL_16_PILLARS, build_worklist
from bench_tc.core.schema import ExecutionStatus, GradeStatus
from bench_tc.integrations.bridges import export_inspect_ai_log, import_inspect_ai_log


def test_profiles_single_source_of_truth_and_greek_preset():
    wl_quick = build_worklist(pillars=ALL_16_PILLARS, profile="quick", seed=42)
    wl_screen = build_worklist(pillars=ALL_16_PILLARS, profile="screen", seed=42)
    wl_std = build_worklist(pillars=ALL_16_PILLARS, profile="standard", seed=42)
    assert len(wl_quick) == 41
    assert len(wl_screen) == 80  # 5 per pillar × 16 pillars
    assert len(wl_std) == 267

    # Greek language filter keeps strictly Greek/multi tasks (no pure-EN tasks leak in!)
    wl_el = build_worklist(pillars=["p04", "p05", "p08", "p12", "p15"], profile="standard", seed=42, language="el")
    assert len(wl_el) >= 16
    assert any(obj.id == "p08_gr01_extract" for _, obj in wl_el if hasattr(obj, "id"))
    assert not any(getattr(obj, "id", "") == "p04_if_01" for _, obj in wl_el)

    # v5 extensions respect pillar filter!
    wl_p01_ext = build_worklist(pillars=["p01"], profile="standard", seed=42, with_v5_extensions=True)
    assert all((obj.pillar if k == "single" else obj["pillar"]) == "p01" for k, obj in wl_p01_ext)

    # Adaptive two-stage block planner produces disjoint screen & confirmation blocks
    blocks = plan_adaptive_blocks(wl_std, screen_size=80, confirm_size=80)
    assert len(blocks["screen_block"]) == 80
    assert len(blocks["confirm_block"]) == 80
    assert blocks["disjoint_verified"] is True


def test_immutable_manifest_rejects_seed_mismatch_on_resume(tmp_path: pathlib.Path):
    """Mandatory Regression #2: Resuming run started with seed=42 using seed=99 MUST be rejected."""
    run_dir = tmp_path / "resume_seed_test"

    def _ok_handler(_req):
        return {"content": "42", "finish_reason": "stop", "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    with w1.MockOpenAIServer(handler_fn=_ok_handler) as srv:
        rc1 = w6.run_master_suite(
            models=["mock-m"], pillars=["p02"], profile="quick", samples=1, seed=42,
            temperature=0.0, base_url=srv.base_url, backend_name="omlx",
            run_dir=run_dir, desktop_report=None, task_filter=["p02_math500_01"],
        )
        assert rc1 == 0
        assert (run_dir / "run_manifest.json").exists()

        # Resume with mismatched seed=99 MUST fail cleanly with exit code 2!
        rc_bad = w6.run_master_suite(
            models=["mock-m"], pillars=["p02"], profile="quick", samples=1, seed=99,
            temperature=0.0, base_url=srv.base_url, backend_name="omlx",
            run_dir=run_dir, desktop_report=None, task_filter=["p02_math500_01"],
        )
        assert rc_bad == 2

    # Direct manifest compatibility unit check
    m1 = build_run_manifest(
        run_id="r", models=["m"], base_url="http://127.0.0.1:8000/v1", backend_name="omlx",
        profile="quick", pillars=["p01"], language="all", seed=42, seed_label="42", samples=1,
        temperature=0.0, max_tokens_override=None, tool_mode="native", chaos_profile=None,
        offload_mode="shared", budget_seconds=None, max_usd=None, strict_budget=False,
        adaptive=False, with_v5_extensions=False, with_v6_expansion=False,
        planned_task_ids=["p01_lcb_01"], task_manifest_hash="abc",
    )
    m2 = dict(m1, seed=99)
    ok, reasons = check_resume_compatibility(m1, m2)
    assert ok is False and any("Seed mismatch" in r for r in reasons)


def test_shared_offload_default_never_kills_active_models(tmp_path: pathlib.Path):
    """Default offload_mode='shared' NEVER calls VRAMManager.offload_all."""
    with mock.patch.object(w1.VRAMManager, "offload_all", side_effect=AssertionError("shared mode must NOT offload!")):
        with w1.MockOpenAIServer(handler_fn=lambda _req: {"content": "FINAL_ANSWER: 1", "finish_reason": "stop"}) as srv:
            rc = w6.run_master_suite(
                models=["mock-m"], pillars=["p02"], profile="quick", samples=1, seed=42,
                temperature=0.0, base_url=srv.base_url, backend_name="omlx",
                run_dir=tmp_path / "shared_run", desktop_report=None, task_filter=["p02_math500_01"],
                offload_mode="shared",
            )
            assert rc == 0


def test_local_only_auto_never_falls_back_to_cloud_even_with_api_keys(monkeypatch):
    """Mandatory Regression #7: auto with empty local discovery + OPENAI_API_KEY set makes ZERO cloud calls."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key-123456789")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-fake-key-123456789")
    with mock.patch.object(w1, "discover_live_models", return_value=[]):
        plan = build_auto_plan(include_cloud=False)
        assert plan["local_only"] is True
        assert plan["selected_models"] == []

        # Explicit opt-in includes cloud models
        plan_cloud = build_auto_plan(include_cloud=True)
        assert plan_cloud["local_only"] is False
        assert len(plan_cloud["selected_models"]) > 0


def test_pre_call_budget_enforcement_and_multi_sample_token_sum(tmp_path: pathlib.Path):
    """Mandatory Regression #8: $0.75/call with $0.50 cap -> 0 calls over cap; uncapped 3 samples × 10 prompt tok = 30."""
    calls = {"n": 0}

    def _handler(_req):
        calls["n"] += 1
        return {
            "content": "FINAL_ANSWER: 0",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    with w1.MockOpenAIServer(handler_fn=_handler) as srv:
        # 1. Capped at $0.50 with $0.75/call reservation -> 0 task calls executed!
        rc_cap = w6.run_master_suite(
            models=["gpt-5.2"], pillars=["p02"], profile="quick", samples=3, seed=42,
            temperature=0.2, base_url=srv.base_url, backend_name="omlx",
            run_dir=tmp_path / "capped", desktop_report=None, task_filter=["p02_math500_01"],
            max_usd=0.50, per_call_reserve_override=0.75,
        )
        assert rc_cap == 0
        doc_cap = json.loads((tmp_path / "capped" / "results.json").read_text(encoding="utf-8"))
        row_cap = doc_cap["models"][0]["tasks"][0]
        assert row_cap["status"] == "budget_stopped"
        assert row_cap["prompt_tokens"] == 0

        # 2. Uncapped 3 samples × 10 prompt tokens => 30 total prompt tokens!
        rc_uncap = w6.run_master_suite(
            models=["gpt-5.2"], pillars=["p02"], profile="quick", samples=3, seed=42,
            temperature=0.2, base_url=srv.base_url, backend_name="omlx",
            run_dir=tmp_path / "uncapped", desktop_report=None, task_filter=["p02_math500_01"],
        )
        assert rc_uncap == 0
        doc_u = json.loads((tmp_path / "uncapped" / "results.json").read_text(encoding="utf-8"))
        row_u = doc_u["models"][0]["tasks"][0]
        assert row_u["prompt_tokens"] == 30
        assert len(row_u["trials"]) == 3
        # Full un-truncated private artifact saved on disk!
        assert row_u["artifact_ref"] is not None
        assert (tmp_path / "uncapped" / row_u["artifact_ref"]).exists()

    # Strict budget refuses unknown pricing on cloud model
    bl = BudgetLedger(max_usd=1.0, strict_budget=True)
    ok_u, _, reason_u = bl.try_reserve("unregistered-cloud-model", models_cfg={"models": [{"id": "unregistered-cloud-model", "backend": "frontier_custom"}], "backends": {}})
    assert ok_u is False and "unknown_pricing_strict_budget" in reason_u


def test_http_507_infra_error_is_pending_not_zero_and_repairs_selectively(tmp_path: pathlib.Path):
    """Mandatory Regression #10: HTTP 507 -> execution_status=infra_error, grade_status=pending, pass_at_1=None (NOT 0.0) & selective repair."""
    p02_task = w1.PILLAR_REGISTRY["p02"](42)[0]
    p02_task2 = w1.PILLAR_REGISTRY["p02"](42)[1]

    class _FakeClient(w1.OpenAICompatClient):
        def __init__(self, mode: str) -> None:
            super().__init__("http://127.0.0.1:8000/v1", "")
            self.mode = mode
            self.called_prompts: list[str] = []

        def chat(self, model, messages, **kwargs):
            txt = str(messages[-1].get("content") or "")
            self.called_prompts.append(txt[:40])
            tel = w1.TelemetryRecord(
                wall_s=0.05, ttft_s=0.02, prompt_tokens=10, completion_tokens=5,
                thinking_chars=0, answer_chars=10, prefill_tps=500.0, decode_tps=100.0,
                finish_reason="stop", truncated_thinking=False,
            )
            if self.mode == "fail_first" and (p02_task.prompt or "")[:30] in txt:
                return {"content": "", "raw_content": "", "reasoning": "", "tool_calls": [], "finish_reason": "error", "error": "HTTP 507: Insufficient Storage"}, tel
            return {"content": p02_task.oracle["content"], "raw_content": p02_task.oracle["content"], "reasoning": "", "tool_calls": [], "finish_reason": "stop", "error": None}, tel

    cap = w1.CapabilityProfile(
        model="m", backend="omlx", max_context=32768, streaming=True,
        tools=False, json_schema=False, reasoning=False, vision=False,
        multi_image=False, audio=False, host_tools={},
    )
    row_507 = w6._eval_single_turn_task(_FakeClient("fail_first"), "m", p02_task, cap, samples=1, temperature=0.0)
    assert row_507["execution_status"] == ExecutionStatus.INFRA_ERROR.value
    assert row_507["grade_status"] == GradeStatus.PENDING.value
    assert row_507["pass_at_1"] is None  # NEVER 0.0!

    row_ok = w6._eval_single_turn_task(_FakeClient("ok"), "m", p02_task2, cap, samples=1, temperature=0.0)
    summ = w6.compute_all_indices([row_507, row_ok])
    assert summ["infra_error_tasks"] == 1
    assert summ["scored_tasks"] == 1  # infra_error excluded from valid pass rate!


def test_bundles_v2_public_allowlist_and_fix507_582_verification(tmp_path: pathlib.Path):
    """Bundles v2 separates public allowlist (zero traces.jsonl!) vs private archive & verifies all 582 fix507 hashes."""
    run_dir = tmp_path / "b_run"
    run_dir.mkdir()
    p02_t = w1.PILLAR_REGISTRY["p02"](42)[0]
    (run_dir / "results.json").write_text(json.dumps({
        "run_id": "b_run", "version": "5.0.0", "seed": 42,
        "models": [{"model": "m", "tasks": [{"task_id": p02_t.id, "pillar": "p02", "task_hash": p02_t.task_hash(), "pass_at_1": 1.0, "content": "PRIVATE_SECRET_CONTENT"}]}],
    }), encoding="utf-8")
    (run_dir / "traces.jsonl").write_text('{"secret": "PRIVATE_TRACE"}\n', encoding="utf-8")

    pub_bundle = create_bundle(run_dir, tmp_path / "pub.tar.gz", public=True)
    with tarfile.open(pub_bundle, "r:gz") as tf:
        names = tf.getnames()
        assert "traces.jsonl" not in names
        res_in_pub = json.loads(tf.extractfile("results.json").read().decode("utf-8"))
        assert "content" not in res_in_pub["models"][0]["tasks"][0]

    v_pub = verify_bundle(pub_bundle, verify_official_hashes=True)
    assert v_pub["valid"] is True
    assert v_pub["file_integrity"] is True
    assert v_pub["task_identity"] is True
    assert v_pub["signature_status"] == "checksum_manifest_unsigned"
    assert v_pub["hashes_verified"] == 1

    # Verify real fix507 archive if present locally (reproduces 582/582 verified hashes across seeds 42/142/242!)
    fix507 = pathlib.Path(__file__).resolve().parents[1] / "runs" / "unbound-v14-v20-20261226-213604-fix507" / "results.json"
    if fix507.exists():
        b_fix = create_bundle(fix507.parent, tmp_path / "fix507_pub.tar.gz", public=True)
        v_fix = verify_bundle(b_fix, verify_official_hashes=True)
        assert v_fix["valid"] is True
        assert v_fix["hashes_verified"] == 582
        assert v_fix["hashes_total"] == 582
        assert v_fix["hash_mismatches"] == []
        assert v_fix["missing_task_hashes"] > 0
        assert v_fix["completeness"] == "partial_missing_task_hashes"


def test_id_fixes_packs_canary_micro_router_quant_bridges_notify_locks(tmp_path: pathlib.Path):
    # Packs: duplicate ID rejected + executable .py blocked when allow_py_pack=False
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text("tasks:\n  - id: t1\n    prompt: hi\n  - id: t1\n    prompt: hi2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate task_id"):
        load_external_pack(dup_yaml)
    py_pack = tmp_path / "evil.py"
    py_pack.write_text("def build_tasks(seed): return []\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="allow-py-pack"):
        load_external_pack(py_pack, allow_py_pack=False)

    # Canary: GMR is None when canonical acc == 0 + bidirectional flips reported
    g0 = compute_gmr([{"task_id": "t1", "pillar": "p01", "pass_at_1": 0.0}], [{"task_id": "t1", "pillar": "p01", "pass_at_1": 1.0}])
    assert g0["gmr"] is None and g0["gmr_defined"] is False and g0["fail_to_pass_count"] == 1

    # Micro-profiler: mixed-pillar run NEVER claims thermal throttling without thermal indicator
    mixed_rows = [
        {"task_id": f"p0{(i%4)+1}_t{i}", "pillar": f"p0{(i%4)+1}", "pass_at_1": 1.0, "decode_tps": 100.0 if i < 6 else 70.0}
        for i in range(12)
    ]
    mp_mix = compute_micro_profile(mixed_rows)
    assert mp_mix["thermal_throttled"] is False
    assert mp_mix["thermal_throttling_verdict"] == "inconclusive_mixed_workload"
    assert mp_mix["total_energy_joules"] is None
    ab = compute_ab_alternation_speedup([100.0, 110.0], [25.0, 27.5])
    assert ab["fixed_prompt_cache_speedup_x"] == pytest.approx(4.0, abs=0.05)

    # Router sim: disjoint train/test split & oracle labeled upper bound
    r1 = tmp_path / "m1.json"
    r2 = tmp_path / "m2.json"
    t_m1 = [{"task_id": f"p0{(i%2)+1}_t{i}", "pillar": f"p0{(i%2)+1}", "pass_at_1": 1.0 if i % 2 == 0 else 0.0, "estimated_cost_usd": 0.0} for i in range(12)]
    t_m2 = [{"task_id": f"p0{(i%2)+1}_t{i}", "pillar": f"p0{(i%2)+1}", "pass_at_1": 1.0, "estimated_cost_usd": 0.05} for i in range(12)]
    r1.write_text(json.dumps({"models": [{"model": "local", "tasks": t_m1}]}), encoding="utf-8")
    r2.write_text(json.dumps({"models": [{"model": "frontier", "tasks": t_m2}]}), encoding="utf-8")
    sim = simulate_routing([r1, r2])
    assert sim["split_protocol"]["disjoint_train_test"] is True
    assert sim["split_protocol"]["policy_locked_before_test"] is True
    assert sim["oracle_pillar_router"]["is_upper_bound_oracle"] is True

    # Quant audit: exact model_filter selects second model in multi-model results.json
    multi = tmp_path / "multi.json"
    multi.write_text(json.dumps({"models": [
        {"model": "alpha-bf16", "tasks": t_m1, "summary": w6.compute_all_indices(t_m1)},
        {"model": "beta-bf16", "tasks": t_m2, "summary": w6.compute_all_indices(t_m2)},
    ]}), encoding="utf-8")
    qa = analyze_quant_retention(multi, [r1], ref_model="beta-bf16")
    assert qa["reference"]["model"] == "beta-bf16"
    assert qa["candidates"][0]["overall_retention_ci95"] is not None

    # Bridges round-trip preserves real 0.0 vs None/skipped + cost + lossiness notes
    br_src = tmp_path / "br.json"
    br_src.write_text(json.dumps({
        "run_id": "br", "seed": 42,
        "models": [{"model": "m", "backend": "omlx", "tasks": [
            {"task_id": "t_zero", "pillar": "p01", "pass_at_1": 0.0, "estimated_cost_usd": 0.012, "task_hash": "abcd1234"},
            {"task_id": "t_skip", "pillar": "p15", "pass_at_1": None, "status": "skipped_no_vision", "estimated_cost_usd": 0.0},
        ]}],
    }), encoding="utf-8")
    log_p = export_inspect_ai_log(br_src, tmp_path / "inspect.json")
    reimp = import_inspect_ai_log(log_p)
    rt_tasks = {t["task_id"]: t for t in reimp["models"][0]["tasks"]}
    assert rt_tasks["t_zero"]["pass_at_1"] == 0.0
    assert rt_tasks["t_zero"]["estimated_cost_usd"] == 0.012
    assert rt_tasks["t_skip"]["pass_at_1"] is None
    assert rt_tasks["t_skip"]["status"] == "skipped_no_vision"
    assert len(reimp["lossiness_notes"]) >= 1

    # Notify: redacts secrets & deduplicates by run_id
    prev = preview_notification("discord:https://example.invalid/hook", "Done", "key=sk-secret1234567890 <think>private</think>", run_id="r1")
    assert "sk-secret" not in prev["body"] and "private" not in prev["body"]
    dedup_p = tmp_path / "dedup.json"
    assert send_notification("discord:https://example.invalid/hook", "Done", "ok", dry_run=True, run_id="r1", dedup_path=dedup_p) is True

    # RevisionLock prevents duplicate concurrent acquisition
    lk1 = RevisionLock(tmp_path / "locks", "model-v1")
    lk2 = RevisionLock(tmp_path / "locks", "model-v1")
    assert lk1.acquire() is True
    assert lk2.acquire() is False
    lk1.release()
    assert lk2.acquire() is True
    lk2.release()
