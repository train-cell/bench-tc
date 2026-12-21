"""Contributor facade for Pillar P10: Stateful Tool-Agent-User & MCP (Tier B, ID-05b)."""
from __future__ import annotations

from typing import Any, List

from bench_tc.pillars.by_pillar import load_pillar_tasks

PILLAR_ID: str = "p10"
PILLAR_NAME: str = "Stateful Tool-Agent-User & MCP"
PILLAR_TIER: str = "B"


def build_tasks(seed: int = 42) -> List[Any]:
    """Return all deterministic tasks/environments for P10 at `seed`."""
    return load_pillar_tasks(PILLAR_ID, seed=seed)


def verify(seed: int = 42) -> int:
    """Verify all P10 oracles pass (100%) and negative controls fail (0%)."""
    if PILLAR_TIER == "B":
        from bench_tc.agents import envs_p12_p16 as w5
        return w5.verify_agentic_builders({PILLAR_ID: w5.TIER_B_BUILDERS[PILLAR_ID]}, seed=seed, label=f"{PILLAR_ID.upper()} {PILLAR_NAME}")
    from bench_tc.pillars import tier_a_coding as w3
    return w3.verify_pillars([PILLAR_ID], seed=seed, label=f"{PILLAR_ID.upper()} {PILLAR_NAME}")
