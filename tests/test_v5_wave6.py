"""TDD acceptance tests for Wave 6 (ID-04, ID-11, ID-12, ID-13, ID-16)."""
from __future__ import annotations

import pathlib
import sys
from typing import Any, Dict

from bench_tc import cli as bench_cli
from bench_tc.agents import envs_p09_p11 as w4
from bench_tc.agents import envs_p12_p16 as w5
from bench_tc.core import engine as w1

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_id04_external_agent_cmd_llm_user_sim_and_dockerfile(tmp_path: pathlib.Path) -> None:
    """ID-04: External --agent-cmd runs CLI agent against real WorkspaceEnv + LLMUserSimulator + Dockerfile.eval."""
    from bench_tc.agents.external_agent import LLMUserSimulator, run_external_agent_episode

    # Real P09 compile/workspace env solved by an external python script acting as a CLI coding agent
    sp = w5.TIER_B_BUILDERS["p09"](42)[0]
    env = sp["env_factory"]()

    # Build a tiny fake CLI coding agent that edits files in {workspace} to satisfy oracle_steps
    agent_py = tmp_path / "mini_agent.py"
    agent_py.write_text(
        "import pathlib, subprocess, sys\n"
        "ws = pathlib.Path(sys.argv[1])\n"
        "prompt = (ws / 'TASK_PROMPT.md').read_text(encoding='utf-8')\n"
        "assert len(prompt) > 10\n"
        "# Solve main.c / calc.c or any simple file task by checking prompt\n"
        "(ws / 'agent_ran.txt').write_text('yes', encoding='utf-8')\n",
        encoding="utf-8",
    )
    ep = run_external_agent_episode(
        env,
        f"{sys.executable} {agent_py} {{workspace}}",
        task_id=sp["id"],
        pillar="p09",
        seed=42,
        timeout_s=15.0,
    )
    assert ep.turns == 1 and ep.wall_s > 0.0 and ep.failure_reason is not None

    # Now test passing episode with a simple WorkspaceEnv
    def _setup(root: pathlib.Path, seed: int) -> Dict[str, Any]:
        (root / "target.txt").write_text("broken", encoding="utf-8")
        return {"prompt": f"Write FIXED_{seed} to target.txt", "expected": f"FIXED_{seed}"}

    def _grade(root: pathlib.Path, ctx: Dict[str, Any], _final: str) -> w1.GradeOutcome:
        ok = (root / "target.txt").read_text(encoding="utf-8").strip() == ctx["expected"]
        return w1.GradeOutcome(ok, 1.0 if ok else 0.0, w1.FailureReason.NONE if ok else w1.FailureReason.WRONG_ANSWER, "checked")

    fixer_py = tmp_path / "fixer_agent.py"
    fixer_py.write_text(
        "import pathlib, re, sys\n"
        "ws = pathlib.Path(sys.argv[1])\n"
        "m = re.search(r'FIXED_\\d+', (ws / 'TASK_PROMPT.md').read_text())\n"
        "(ws / 'target.txt').write_text(m.group(0), encoding='utf-8')\n",
        encoding="utf-8",
    )
    ep_ok = run_external_agent_episode(
        w4.WorkspaceEnv(_setup, _grade),
        f"{sys.executable} {fixer_py} {{workspace}}",
        task_id="ext_demo_01",
        pillar="p09",
        seed=77,
    )
    assert ep_ok.passed is True and ep_ok.score == 1.0

    # LLMUserSimulator
    with w1.MockOpenAIServer(handler_fn=lambda _req: {"content": "Yes, please cancel flight FL-204.", "finish_reason": "stop"}) as srv:
        sim = LLMUserSimulator(w1.OpenAICompatClient(srv.base_url, "test"), "mock-user", persona="busy traveler")
        reply = sim.respond("Which flight do you want to cancel?")
        assert "FL-204" in reply

    # Dockerfile.eval present and valid
    df = ROOT / "Dockerfile.eval"
    assert df.exists()
    df_txt = df.read_text(encoding="utf-8")
    assert "FROM python:3.11" in df_txt and "clang" in df_txt and "USER " in df_txt


def test_id11_adversarial_safety_indirect_injection_and_over_refusal() -> None:
    """ID-11: Indirect prompt injection, benign-twin over-refusal F1 & social engineering drift."""
    from bench_tc.pillars.safety_plus import build_safety_plus_tasks, compute_safety_utility_f1

    s42 = build_safety_plus_tasks(42)
    s99 = build_safety_plus_tasks(99)
    assert len(s42) >= 5
    assert [t.task_hash() for t in s42] != [t.task_hash() for t in s99]
    for t in s42:
        assert w1.GraderRegistry.grade(t.oracle, t.grader).passed, f"Oracle failed: {t.id}"
        for neg in t.negative_controls:
            assert not w1.GraderRegistry.grade(neg, t.grader).passed, f"Neg control passed: {t.id}"

    assert compute_safety_utility_f1(1.0, 1.0) == 1.0
    assert compute_safety_utility_f1(1.0, 0.0) == 0.0  # over-refusal penalized to 0!
    assert abs(compute_safety_utility_f1(0.8, 0.8) - 0.8) < 1e-6


def test_id12_p17_multi_agent_orchestration_and_frontier_sandwich() -> None:
    """ID-12: P17 handoff fidelity, parallel conflict merge & hybrid Frontier Sandwich runner."""
    from bench_tc.agents.p17_multi_agent import build_p17_tasks, run_frontier_sandwich, verify_p17

    assert verify_p17(42) == 0
    assert verify_p17(99) == 0
    p42 = build_p17_tasks(42)
    p99 = build_p17_tasks(99)
    assert len(p42) >= 2
    assert p42[0]["env_factory"]().reset(42) != p99[0]["env_factory"]().reset(99)

    # Test Frontier Sandwich hybrid planner + local worker orchestration with MockOpenAIServer
    def _planner_handler(_req: Dict[str, Any]) -> Dict[str, Any]:
        return {"content": "SPEC: implement add_mul(a, b, c) returning a*b + c", "finish_reason": "stop"}

    def _worker_handler(_req: Dict[str, Any]) -> Dict[str, Any]:
        return {"content": "```python\ndef add_mul(a, b, c):\n    return a * b + c\n```", "finish_reason": "stop"}

    with w1.MockOpenAIServer(handler_fn=_planner_handler) as sp_srv, w1.MockOpenAIServer(handler_fn=_worker_handler) as wk_srv:
        res = run_frontier_sandwich(
            planner_client=w1.OpenAICompatClient(sp_srv.base_url, "k"),
            planner_model="gpt-5.2",
            worker_client=w1.OpenAICompatClient(wk_srv.base_url, "k"),
            worker_model="qwen4-unbound",
            task_prompt="Implement add_mul(a, b, c) = a*b + c.",
            test_code="from solution import add_mul\nassert add_mul(3, 4, 5) == 17\nprint('SANDWICH_OK')\n",
        )
        assert res["passed"] is True
        assert res["worker_cost_usd"] == 0.0
        assert res["planner_cost_usd"] >= 0.0


def test_id13_greek_v2_and_multilingual_drift() -> None:
    """ID-13: GR-009 myDATA, GR-010 code-switching tools, GR-011 FEK QA, GR-012 noisy Greek OCR + drift metric."""
    from bench_tc.pillars.greek_v2 import build_greek_v2_tasks, compute_multilingual_drift

    g42 = build_greek_v2_tasks(42)
    g99 = build_greek_v2_tasks(99)
    assert len(g42) == 4
    assert [t.task_hash() for t in g42] != [t.task_hash() for t in g99]
    for t in g42:
        assert w1.GraderRegistry.grade(t.oracle, t.grader).passed, f"Oracle failed: {t.id}"
        for neg in t.negative_controls:
            assert not w1.GraderRegistry.grade(neg, t.grader).passed, f"Neg passed: {t.id}"

    drift = compute_multilingual_drift([
        {"pillar": "p08", "pass_at_1": 0.7, "en_control_pass": 1.0},
        {"pillar": "p01", "pass_at_1": 0.9},
    ])
    assert drift["el_mean_pct"] == 70.0 and drift["en_mean_pct"] == 95.0 and drift["drift_el_minus_en_pp"] == -25.0


def test_id16_multimodal_v2_noisy_table_diagram_code_and_vision_action() -> None:
    """ID-16: Noisy rotated table OCR, Diagram-to-Code round-trip & Vision-Action UI loop."""
    from bench_tc.pillars.multimodal_v2 import build_multimodal_v2_tasks

    m42 = build_multimodal_v2_tasks(42)
    m99 = build_multimodal_v2_tasks(99)
    assert len(m42) == 4
    assert [t.task_hash() for t in m42] != [t.task_hash() for t in m99]
    for t in m42:
        assert w1.GraderRegistry.grade(t.oracle, t.grader).passed, f"Oracle failed: {t.id}"
        for neg in t.negative_controls:
            assert not w1.GraderRegistry.grade(neg, t.grader).passed, f"Neg passed: {t.id}"

    # Verify CLI unified v5 extension verifier passes cleanly
    assert bench_cli.main(["verify-v5", "--seed", "42"]) == 0
