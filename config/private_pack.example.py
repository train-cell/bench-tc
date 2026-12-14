"""
Example Private Holdout Pack for `bench-tc --pack`.

Keep your real holdout pack OUTSIDE git (e.g., ~/private_evals/holdout.py) to
guarantee zero training-data contamination on public leaderboards.

Usage:
  bench-tc run --models my-model --pack ~/private_evals/holdout.py
  bench-tc run --models my-model --pack ~/private_evals/holdout.py --pack-only
"""
from __future__ import annotations

import random
from typing import List
from bench_tc.core.engine import TaskSpec


def build_tasks(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 7777)
    a, b = rng.randint(17, 93), rng.randint(19, 89)
    ans = a * b + (a ^ b)
    return [
        TaskSpec(
            id="priv_math_01",
            pillar="p02",
            title="Private Holdout: Seeded Arithmetic + Bitwise XOR",
            difficulty="hard",
            seed=seed,
            prompt=f"Compute ({a} * {b}) + ({a} XOR {b}). Reply with FINAL_ANSWER: <integer>.",
            grader={"type": "math_sympy", "params": {"expected": str(ans)}},
            oracle={"content": f"FINAL_ANSWER: {ans}"},
            negative_controls=[{"content": f"FINAL_ANSWER: {ans + 1}"}],
        )
    ]
