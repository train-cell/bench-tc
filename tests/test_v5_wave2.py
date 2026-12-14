"""TDD acceptance tests for Wave 2 (ID-02, ID-14, ID-17, ID-22)."""
from __future__ import annotations

import json
import pathlib
from typing import Any, Dict

from bench_tc import cli as bench_cli
from bench_tc import runner as w6
from bench_tc.agents import envs_p09_p11 as w4
from bench_tc.agents import envs_p12_p16 as w5
from bench_tc.core import engine as w1


def _make_run_file(path: pathlib.Path, run_id: str, model: str, pass_mask: list[bool], cost: float, tps: float, think_tok: int = 400) -> pathlib.Path:
    tasks = []
    pillars = list(w6.ALL_16_PILLARS)
    for i, ok in enumerate(pass_mask):
        pid = pillars[i % len(pillars)]
        tasks.append({
            "task_id": f"{pid}_t{i:02d}",
            "pillar": pid,
            "pass_at_1": 1.0 if ok else 0.0,
            "partial_score": 1.0 if ok else 0.0,
            "decode_tps": tps,
            "ttft_s": 0.4,
            "peak_footprint_gb": 12.0,
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "thinking_tokens_est": think_tok if ok else think_tok * 3,
            "answer_tokens_est": 100,
            "estimated_cost_usd": cost,
            "failure_reason": "none" if ok else "wrong_answer",
            "details": "ok" if ok else "mismatch",
        })
    mr = {"model": model, "backend": "omlx" if cost == 0 else "frontier_openai", "summary": w6.compute_all_indices(tasks), "tasks": tasks}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_id": run_id, "models": [mr]}), encoding="utf-8")
    return path


def test_id02_diff_regression_gate_and_overthinking_analytics(tmp_path: pathlib.Path) -> None:
    """ID-02: bench-tc diff detects regressions, fixes, McNemar p-val, exit gate & overthinking metrics."""
    from bench_tc.analysis.diff_gate import analyze_overthinking, diff_runs

    run_a = _make_run_file(tmp_path / "run_a" / "results.json", "run_a", "qwen-q8", [True] * 18 + [False] * 2, cost=0.0, tps=70.0)
    run_b = _make_run_file(tmp_path / "run_b" / "results.json", "run_b", "qwen-q4", [True] * 8 + [False] * 12, cost=0.0, tps=120.0)

    report = diff_runs(run_a, run_b)
    assert len(report["regressions"]) == 10
    assert len(report["improvements"]) == 0
    assert report["mcnemar_p"] < 0.01
    assert report["delta_composite"] < -20.0

    # CLI gate returns non-zero when drop exceeds --fail-on-drop
    rc_fail = bench_cli.main(["diff", str(run_a), str(run_b), "--fail-on-drop", "5.0", "--out", str(tmp_path / "diff.md")])
    assert rc_fail == 1
    assert (tmp_path / "diff.md").exists()

    # No regression when comparing identical runs
    rc_ok = bench_cli.main(["diff", str(run_a), str(run_a), "--fail-on-drop", "5.0"])
    assert rc_ok == 0

    # Overthinking analytics
    tasks_b = json.loads(run_b.read_text())["models"][0]["tasks"]
    ot = analyze_overthinking(tasks_b)
    assert ot["wasted_thinking_tokens"] == 12 * 1200
    assert ot["thinking_to_answer_ratio"] > 5.0
    assert ot["accuracy_per_1k_thinking_tokens"] >= 0.0
    assert len(ot["thinking_buckets"]) >= 2


def test_id17_offline_model_router_and_cascade_simulator(tmp_path: pathlib.Path) -> None:
    """ID-17: Offline route-sim simulates Oracle Pillar & Cascade routing with zero API calls."""
    from bench_tc.analysis.router_sim import simulate_routing

    # Local nails first 8 pillars (free), Frontier nails last 8 pillars (paid)
    mask_local = [i % 16 < 8 for i in range(32)]
    mask_front = [True] * 32
    f_loc = _make_run_file(tmp_path / "loc" / "results.json", "loc", "local-mlx", mask_local, cost=0.0, tps=110.0)
    f_fr = _make_run_file(tmp_path / "fr" / "results.json", "fr", "frontier-api", mask_front, cost=0.05, tps=60.0)

    sim = simulate_routing([f_loc, f_fr])
    assert sim["best_frontier"]["cost_usd"] > 1.0
    assert sim["oracle_pillar_router"]["composite"] >= 99.0
    assert sim["oracle_pillar_router"]["cost_savings_pct"] >= 40.0
    assert sim["cascade_router"]["cost_usd"] < sim["best_frontier"]["cost_usd"]

    out_md = tmp_path / "route_sim.md"
    assert bench_cli.main(["route-sim", str(f_loc), str(f_fr), "--out", str(out_md)]) == 0
    assert "Oracle Pillar Router" in out_md.read_text(encoding="utf-8")


def test_id14_deterministic_chaos_fault_injection() -> None:
    """ID-14: ChaosInjector injects deterministic faults & computes Chaos Resilience Index."""
    from bench_tc.agents.chaos import ChaosInjector, compute_chaos_resilience_index

    c1 = ChaosInjector(profile="hard", seed=42)
    c2 = ChaosInjector(profile="hard", seed=42)
    seq1 = [c1.maybe_inject("read_file", turn=t) for t in range(1, 10)]
    seq2 = [c2.maybe_inject("read_file", turn=t) for t in range(1, 10)]
    assert seq1 == seq2  # deterministic
    assert any(x is not None for x in seq1)
    assert compute_chaos_resilience_index(80.0, 64.0) == 0.8

    # End-to-end inside AgentHarness
    calls = {"n": 0}
    def _handler(req: Dict[str, Any]) -> Dict[str, Any]:
        calls["n"] += 1
        if calls["n"] <= 2:
            return {"content": "", "tool_calls": [{"id": f"c{calls['n']}", "type": "function", "function": {"name": "read_changelog", "arguments": "{}"}}], "finish_reason": "tool_calls"}
        return {"content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "submit", "arguments": '{"answer": "ok", "rule_id": "R1"}'}}], "finish_reason": "tool_calls"}

    with w1.MockOpenAIServer(handler_fn=_handler) as srv:
        cli = w1.OpenAICompatClient(base_url=srv.base_url, api_key="test")
        h = w4.AgentHarness(cli, "mock-model")
        ep = h.run_episode(w5.RuleDriftEnv(), task_id="p16_ruledrift_01", pillar="p16", seed=42, max_turns=6, chaos_profile="hard")
        assert ep.transient_error_injected is True


def test_id22_budget_planner_and_adaptive_evaluator() -> None:
    """ID-22: Duration parser, budget estimator, stratified selector & IRT-lite AdaptiveEvaluator."""
    from bench_tc.core.planner import AdaptiveEvaluator, estimate_run_budget, parse_duration_seconds, select_budgeted_worklist

    assert parse_duration_seconds("5m") == 300.0
    assert parse_duration_seconds("1h30m") == 5400.0
    assert parse_duration_seconds("90s") == 90.0

    # Build small synthetic worklist across 4 pillars
    wl = [("single", t) for pid in ("p01", "p02", "p03", "p04") for t in w1.PILLAR_REGISTRY[pid](42)[:6]]
    est = estimate_run_budget(wl, "gpt-5.2", decode_tps=60.0, ttft_s=0.5)
    assert est["estimated_seconds"] > 0 and est["estimated_cost_usd"] > 0

    # Stratified selection preserves all 4 pillars when capped to 8 tasks
    sub = select_budgeted_worklist(wl, max_tasks=8, calibration_map={wl[0][1].id: {"upper_minus_lower": 0.9}})
    assert len(sub) == 8
    assert len({obj.pillar for _, obj in sub}) == 4
    assert sub[0][1].id == wl[0][1].id  # highest discrimination prioritized

    # AdaptiveEvaluator converges upward on strong model & downward on weak model
    ae_hi = AdaptiveEvaluator()
    for _ in range(5):
        ae_hi.observe("hard", True)
    assert ae_hi.recommended_difficulty() == "ceiling"
    assert ae_hi.estimated_score() >= 70.0

    ae_lo = AdaptiveEvaluator()
    for _ in range(5):
        ae_lo.observe("hard", False)
    assert ae_lo.recommended_difficulty() in ("sanity", "frontier")

    # CLI flags accepted cleanly in dry-run
    assert bench_cli.main(["run", "--models", "gpt-5.2", "--budget", "5m", "--max-usd", "1.50", "--adaptive", "--dry-run"]) == 0
