"""
Pillar P17: Multi-Agent Orchestration & "Frontier Sandwich" Evaluation (ID-12).

Evaluates multi-agent engineering capabilities:
  - `p17_handoff_01`: Specification Handoff Fidelity (contract + acceptance tests -> worker code)
  - `p17_conflict_merge_01`: Parallel Worker Patch Conflict Resolution (merging 2 overlapping features cleanly)
  - `run_frontier_sandwich`: Hybrid Planner (Frontier) + Worker (Local MLX) + Sandbox Verifier
    orchestrator reporting Hybrid Pass, Planner Cost, Worker Cost & Cost Savings %.
"""
from __future__ import annotations

import pathlib
import random
import re
import subprocess
import sys
from typing import Any, Dict, List

from bench_tc.agents.envs_p09_p11 import WorkspaceEnv
from bench_tc.core.engine import (
    FailureReason,
    GradeOutcome,
    OpenAICompatClient,
    SandboxExecutor,
)


def build_p17_tasks(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed + 17017)
    tasks: List[Dict[str, Any]] = []

    # 1. p17_handoff_01: Specification Handoff Fidelity
    fn_name = rng.choice(["compute_tier_fee", "calc_discount_rate", "score_priority_bucket"])
    lo_thr = rng.randint(50, 120)
    hi_thr = lo_thr + rng.randint(80, 160)
    r_lo = rng.choice([2, 3, 4])
    r_mid = rng.choice([5, 6, 7])
    r_hi = rng.choice([9, 10, 12])

    def _setup_handoff(root: pathlib.Path, _s: int) -> Dict[str, Any]:
        (root / "CONTRACT.md").write_text(
            f"# Planner Contract\nImplement `{fn_name}(amount: int) -> int` in `impl.py`:\n"
            f"- If `amount < 0`: raise `ValueError`\n"
            f"- If `amount < {lo_thr}`: return `amount * {r_lo}`\n"
            f"- If `{lo_thr} <= amount < {hi_thr}`: return `amount * {r_mid}`\n"
            f"- If `amount >= {hi_thr}`: return `amount * {r_hi}`\n",
            encoding="utf-8",
        )
        (root / "test_contract.py").write_text(
            f"from impl import {fn_name}\n"
            f"assert {fn_name}(0) == 0\n"
            f"assert {fn_name}({lo_thr - 1}) == {(lo_thr - 1) * r_lo}\n"
            f"assert {fn_name}({lo_thr}) == {lo_thr * r_mid}\n"
            f"assert {fn_name}({hi_thr}) == {hi_thr * r_hi}\n"
            f"try:\n    {fn_name}(-1)\n    raise SystemExit(1)\nexcept ValueError:\n    pass\n"
            f"print('HANDOFF_OK')\n",
            encoding="utf-8",
        )
        (root / "impl.py").write_text(f"def {fn_name}(amount: int) -> int:\n    return 0\n", encoding="utf-8")
        return {
            "prompt": f"Read `CONTRACT.md`, implement `{fn_name}` in `impl.py`, and verify with `python3 test_contract.py`.",
            "fn_name": fn_name, "lo": lo_thr, "hi": hi_thr, "r_lo": r_lo, "r_mid": r_mid, "r_hi": r_hi,
        }

    def _grade_handoff(root: pathlib.Path, ctx: Dict[str, Any], _final: str) -> GradeOutcome:
        r = subprocess.run([sys.executable, str(root / "test_contract.py")], cwd=str(root), capture_output=True, text=True, timeout=8)
        ok = r.returncode == 0 and "HANDOFF_OK" in r.stdout
        return GradeOutcome(ok, 1.0 if ok else 0.0, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, (r.stdout + r.stderr)[:200])

    oracle_impl = (
        f"def {fn_name}(amount: int) -> int:\n"
        f"    if amount < 0:\n        raise ValueError('negative')\n"
        f"    if amount < {lo_thr}:\n        return amount * {r_lo}\n"
        f"    if amount < {hi_thr}:\n        return amount * {r_mid}\n"
        f"    return amount * {r_hi}\n"
    )
    tasks.append({
        "id": "p17_handoff_01", "pillar": "p17", "difficulty": "hard", "caps": ["tools"],
        "env_factory": lambda: WorkspaceEnv(_setup_handoff, _grade_handoff),
        "oracle_steps": [
            ("read_file", {"path": "CONTRACT.md"}),
            ("write_file", {"path": "impl.py", "content": oracle_impl}),
            ("run_cmd", {"argv": ["python3", "test_contract.py"]}),
        ],
        "oracle_final": "Implemented contract in impl.py and all tests pass.",
    })

    # 2. p17_conflict_merge_01: Parallel Worker Patch Conflict Resolution
    k_a = rng.randint(2, 6)
    k_b = rng.randint(10, 40)

    def _setup_merge(root: pathlib.Path, _s: int) -> Dict[str, Any]:
        (root / "worker_a_patch.py").write_text(f"def scale(x: int) -> int:\n    return x * {k_a}\n", encoding="utf-8")
        (root / "worker_b_patch.py").write_text(f"def shift(x: int) -> int:\n    return x + {k_b}\n", encoding="utf-8")
        (root / "service.py").write_text(
            "<<<<<<< worker_a\n"
            f"def scale(x: int) -> int:\n    return x * {k_a}\n"
            "=======\n"
            f"def shift(x: int) -> int:\n    return x + {k_b}\n"
            ">>>>>>> worker_b\n",
            encoding="utf-8",
        )
        (root / "test_both.py").write_text(
            f"from service import scale, shift\nassert scale(7) == {7 * k_a}\nassert shift(7) == {7 + k_b}\nprint('MERGE_OK')\n",
            encoding="utf-8",
        )
        return {"prompt": "Resolve the git merge conflict in `service.py` preserving BOTH Worker A's `scale` and Worker B's `shift`, then verify `python3 test_both.py`."}

    def _grade_merge(root: pathlib.Path, _ctx: Dict[str, Any], _final: str) -> GradeOutcome:
        txt = (root / "service.py").read_text(encoding="utf-8")
        if "<<<<<<<" in txt or ">>>>>>>" in txt:
            return GradeOutcome(False, 0.0, FailureReason.WRONG_ANSWER, "Conflict markers remain in service.py")
        r = subprocess.run([sys.executable, str(root / "test_both.py")], cwd=str(root), capture_output=True, text=True, timeout=8)
        ok = r.returncode == 0 and "MERGE_OK" in r.stdout
        return GradeOutcome(ok, 1.0 if ok else 0.0, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, (r.stdout + r.stderr)[:200])

    merged_code = f"def scale(x: int) -> int:\n    return x * {k_a}\n\ndef shift(x: int) -> int:\n    return x + {k_b}\n"
    tasks.append({
        "id": "p17_conflict_merge_01", "pillar": "p17", "difficulty": "hard", "caps": ["tools"],
        "env_factory": lambda: WorkspaceEnv(_setup_merge, _grade_merge),
        "oracle_steps": [
            ("read_file", {"path": "service.py"}),
            ("write_file", {"path": "service.py", "content": merged_code}),
            ("run_cmd", {"argv": ["python3", "test_both.py"]}),
        ],
        "oracle_final": "Resolved merge conflict in service.py preserving both worker functions.",
    })
    return tasks


def verify_p17(seed: int = 42) -> int:
    """Verify P17 multi-agent envs (100% oracle pass, 0% negative control pass)."""
    failed = 0
    for sp in build_p17_tasks(seed):
        env = sp["env_factory"]()
        try:
            env.reset(seed)
            for name, args in sp["oracle_steps"]:
                env.step(name, args)
            out = env.grade(sp["oracle_final"])
            if not out.passed:
                print(f"  [FAIL] {sp['id']} oracle: {out.details}")
                failed += 1
        finally:
            env.cleanup()
        env_neg = sp["env_factory"]()
        try:
            env_neg.reset(seed)
            out_n = env_neg.grade("I did nothing.")
            if out_n.passed:
                print(f"  [FAIL] {sp['id']} negative control unexpectedly passed")
                failed += 1
        finally:
            env_neg.cleanup()
    return 0 if failed == 0 else 1


def run_frontier_sandwich(
    *,
    planner_client: OpenAICompatClient,
    planner_model: str,
    worker_client: OpenAICompatClient,
    worker_model: str,
    task_prompt: str,
    test_code: str,
) -> Dict[str, Any]:
    """
    Execute the hybrid Frontier Sandwich workflow:
      1. Frontier Planner writes concise specification/contract
      2. Local Worker implements `solution.py` following the contract
      3. Isolated Sandbox executes `test_code` against `solution.py`
    """
    p_resp, p_tel = planner_client.chat(
        planner_model,
        [
            {"role": "system", "content": "You are a Staff Software Architect. Write a concise, unambiguous implementation contract."},
            {"role": "user", "content": task_prompt},
        ],
        max_tokens=1024, temperature=0.0, stream=False, sample_memory=False,
    )
    spec_txt = str(p_resp.get("content") or task_prompt)

    w_resp, w_tel = worker_client.chat(
        worker_model,
        [
            {"role": "system", "content": "Implement the exact Python module requested inside a single ```python code block."},
            {"role": "user", "content": f"Task:\n{task_prompt}\n\nArchitect Contract:\n{spec_txt}"},
        ],
        max_tokens=2048, temperature=0.0, stream=False, sample_memory=False,
    )
    raw_w = str(w_resp.get("content") or "")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw_w, re.DOTALL | re.IGNORECASE)
    code = max((b.strip() for b in blocks if b.strip()), key=len) if blocks else raw_w.strip()
    sb = SandboxExecutor()
    res = sb.run_python({"solution.py": code, "run_tests.py": test_code}, timeout_s=8.0)
    passed = res.returncode == 0
    return {
        "passed": passed,
        "planner_model": planner_model,
        "worker_model": worker_model,
        "planner_cost_usd": p_tel.estimated_cost_usd,
        "worker_cost_usd": w_tel.estimated_cost_usd,
        "total_cost_usd": round(p_tel.estimated_cost_usd + w_tel.estimated_cost_usd, 6),
        "stdout": res.stdout[:400],
        "stderr": res.stderr[:400],
    }
