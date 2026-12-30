"""Tests for the 24-task Frontier Ceiling Pack (12 real stateful envs + 12 hard single-turn tasks)."""
from __future__ import annotations

import json

from bench_tc import cli as bench_cli
from bench_tc.agents.expansion_v6_envs import (
    build_frontier_agentic_specs,
    build_frontier_ceiling_worklist,
    build_frontier_single_tasks,
    verify_frontier_ceiling,
)
from bench_tc.agents.envs_p09_p11 import AgentHarness
from bench_tc.core.engine import TelemetryRecord
from bench_tc.core.profiles import ALL_16_PILLARS, build_worklist


def test_frontier_ceiling_24_tasks_opt_in_and_seed_variation():
    ag_42 = build_frontier_agentic_specs(seed=42)
    sg_42 = build_frontier_single_tasks(seed=42)
    wl_42 = build_frontier_ceiling_worklist(seed=42)

    assert len(ag_42) == 12
    assert len(sg_42) == 12
    assert len(wl_42) == 24
    assert len({obj.id if k == "single" else obj["id"] for k, obj in wl_42}) == 24

    # Strictly opt-in: standard 267 untouched without flag
    base = build_worklist(pillars=ALL_16_PILLARS, profile="standard", seed=42)
    assert len(base) == 267
    with_fc = build_worklist(pillars=ALL_16_PILLARS, profile="standard", seed=42, with_frontier_ceiling=True)
    assert len(with_fc) == 267 + 24

    # Respects --pillars and --language filters
    p12_el = build_worklist(pillars=["p12"], profile="standard", seed=42, language="el", with_frontier_ceiling=True)
    p12_el_ids = {obj.id if k == "single" else obj["id"] for k, obj in p12_el}
    assert "fc_p12_greek_mydata_vat_reconciliation_env" in p12_el_ids
    assert "fc_p09_git_bisect_regression_fix" not in p12_el_ids

    # Seed divergence between 42 and 99 on single-turn and stateful envs
    sg_99 = build_frontier_single_tasks(seed=99)
    h42 = {t.id: t.task_hash() for t in sg_42}
    h99 = {t.id: t.task_hash() for t in sg_99}
    assert sum(1 for k in h42 if h42[k] != h99[k]) >= 10

    # Stateful env parametric divergence across seeds 42 & 99 (prompt, workspace files, or oracle final/actions)
    ag_99 = build_frontier_agentic_specs(seed=99)
    changed_envs = 0
    for s42, s99 in zip(ag_42, ag_99):
        e42 = s42["env_factory"]()
        e99 = s99["env_factory"]()
        try:
            r42 = e42.reset(42)
            r99 = e99.reset(99)
            assert isinstance(r42, dict) and "prompt" in r42
            act42 = e42.get_oracle_actions() if s42.get("oracle_actions_dynamic") else s42.get("oracle_actions")
            act99 = e99.get_oracle_actions() if s99.get("oracle_actions_dynamic") else s99.get("oracle_actions")
            ws42 = sorted((p.name, p.read_bytes()) for p in e42.root.iterdir() if p.is_file()) if hasattr(e42, "root") and e42.root else []
            ws99 = sorted((p.name, p.read_bytes()) for p in e99.root.iterdir() if p.is_file()) if hasattr(e99, "root") and e99.root else []
            sig42 = (r42["prompt"], s42["oracle_final"], str(act42), ws42)
            sig99 = (r99["prompt"], s99["oracle_final"], str(act99), ws99)
            if sig42 != sig99:
                changed_envs += 1
        finally:
            e42.cleanup()
            e99.cleanup()
    assert changed_envs >= 10, f"Expected real parametric seed variation across stateful envs, got {changed_envs}/12"


def test_frontier_ceiling_verify_seeds_42_and_99_and_cli():
    assert verify_frontier_ceiling(seed=42) == 0
    assert bench_cli.main(["verify-frontier", "--seed", "99"]) == 0
    assert bench_cli.main(["run", "--models", "local-test", "--with-frontier-ceiling", "--dry-run"]) == 0


def test_frontier_ceiling_callback_env_compatible_with_agent_harness():
    """Verify _CallbackStatefulEnv runs cleanly inside the real AgentHarness multi-turn loop."""
    specs = build_frontier_agentic_specs(seed=42)
    ledger_spec = next(s for s in specs if s["id"] == "fc_p10_acid_ledger_rollback")
    oracle_steps = list(ledger_spec["oracle_actions"])
    oracle_final = str(ledger_spec["oracle_final"])

    class _ReplayClient:
        def __init__(self) -> None:
            self.idx = 0

        def chat(self, **kwargs):
            tel = TelemetryRecord(
                prompt_tokens=64,
                completion_tokens=32,
                thinking_chars=0,
                answer_chars=32,
                wall_s=0.02,
                ttft_s=0.01,
                prefill_tps=120.0,
                decode_tps=50.0,
                finish_reason="tool_calls" if self.idx < len(oracle_steps) else "stop",
                truncated_thinking=False,
            )
            if self.idx < len(oracle_steps):
                tname, targs = oracle_steps[self.idx]
                self.idx += 1
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": f"call_{self.idx}",
                        "type": "function",
                        "function": {"name": tname, "arguments": json.dumps(targs)},
                    }],
                    "finish_reason": "tool_calls",
                }, tel
            return {"content": oracle_final, "tool_calls": [], "finish_reason": "stop"}, tel

    env = ledger_spec["env_factory"]()
    try:
        harness = AgentHarness(_ReplayClient(), "oracle-replay")  # type: ignore[arg-type]
        ep = harness.run_episode(env, task_id=ledger_spec["id"], pillar=ledger_spec["pillar"], seed=42, max_turns=12)
        assert ep.passed is True, ep.details
        assert ep.score == 1.0
        assert ep.turns == len(oracle_steps) + 1
    finally:
        env.cleanup()


def test_frontier_ceiling_long_context_32k_and_real_asan_c_task():
    sg_42 = {t.id: t for t in build_frontier_single_tasks(seed=42)}
    lc = sg_42["fc_p06_long_context_32k_three_hop_revisions"]
    # Real long-context prompt (~30K-32K tokens ≈ >= 80,000 chars of structured logs, NOT a toy 500-char prompt!)
    assert len(lc.prompt) >= 80_000, f"Expected real ~32K-token prompt, got {len(lc.prompt)} chars"

    # Real C ASan task compiles actual C code with AddressSanitizer in a real tmpdir
    from bench_tc.core.engine import probe_host_tools
    if not probe_host_tools().get("clang_asan"):
        return
    specs = {s["id"]: s for s in build_frontier_agentic_specs(seed=42)}
    asan_spec = specs["fc_p13_real_c_asan_heap_uaf_patch"]
    env = asan_spec["env_factory"]()
    try:
        info = env.reset(42)
        assert "orig.c" in info["prompt"]
        for tname, targs in asan_spec["oracle_actions"]:
            out = env.step(tname, targs)
            assert isinstance(out, dict)
        res = env.grade(asan_spec["oracle_final"])
        assert res.passed is True, res.details
    finally:
        env.cleanup()
