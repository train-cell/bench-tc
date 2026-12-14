"""
Clean Per-Pillar Contributor Registry & Loader Facade (`P01` .. `P16`, ID-05b).

Gives contributors a clean 1-to-1 lookup map across all 16 pillars (Tier A, Tier B, Tier C)
without needing to navigate historical wave filenames.
"""
from __future__ import annotations

from typing import Any, Dict, List

from bench_tc import runner as _w6  # noqa: F401  (registers P01..P16)
from bench_tc.agents import envs_p12_p16 as _w5
from bench_tc.core import engine as _w1

PILLAR_CATALOG: Dict[str, Dict[str, str]] = {
    "p01": {"name": "Hard Coding & SWE", "tier": "A", "source": "bench_tc.pillars.tier_a_coding"},
    "p02": {"name": "Competition & Formal Math", "tier": "A", "source": "bench_tc.pillars.tier_a_reasoning"},
    "p03": {"name": "Graduate STEM & Knowledge", "tier": "A", "source": "bench_tc.pillars.tier_a_reasoning"},
    "p04": {"name": "Strict Instruction Following", "tier": "A", "source": "bench_tc.pillars.tier_a_coding"},
    "p05": {"name": "Tool Calling & JSON Schema", "tier": "A", "source": "bench_tc.pillars.tier_a_coding"},
    "p06": {"name": "Long-Context 8K-256K", "tier": "A", "source": "bench_tc.pillars.tier_a_reasoning"},
    "p07": {"name": "Logic, Reasoning & Calibration", "tier": "A", "source": "bench_tc.pillars.tier_a_reasoning"},
    "p08": {"name": "Greek Technical & Bilingual", "tier": "A", "source": "bench_tc.pillars.tier_a_reasoning"},
    "p09": {"name": "Agentic Terminal & Workspace", "tier": "B", "source": "bench_tc.agents.envs_p09_p11"},
    "p10": {"name": "Stateful Tool-Agent-User & MCP", "tier": "B", "source": "bench_tc.agents.envs_p09_p11"},
    "p11": {"name": "Offline Search & Web Agents", "tier": "B", "source": "bench_tc.agents.envs_p09_p11"},
    "p12": {"name": "Professional Knowledge Work", "tier": "B", "source": "bench_tc.agents.envs_p12_p16"},
    "p13": {"name": "Defensive Security & Safety", "tier": "B", "source": "bench_tc.agents.envs_p12_p16"},
    "p14": {"name": "Long-Horizon Planning & Games", "tier": "B", "source": "bench_tc.agents.envs_p12_p16"},
    "p15": {"name": "Multimodal Vision, Docs & Audio", "tier": "C", "source": "bench_tc.runner"},
    "p16": {"name": "Memory & Continual Adaptation", "tier": "B", "source": "bench_tc.agents.envs_p12_p16"},
}


def list_pillar_modules() -> Dict[str, Dict[str, str]]:
    return {k: dict(v) for k, v in PILLAR_CATALOG.items()}


def load_pillar_tasks(pillar_id: str, seed: int = 42) -> List[Any]:
    pid = pillar_id.strip().lower()
    if pid in _w5.TIER_B_BUILDERS:
        return list(_w5.TIER_B_BUILDERS[pid](seed))
    if pid in _w1.PILLAR_REGISTRY:
        return list(_w1.PILLAR_REGISTRY[pid](seed))
    raise ValueError(f"Unknown pillar '{pillar_id}'. Expected p01..p16.")
