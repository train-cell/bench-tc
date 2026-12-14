"""Clean modular facade for the 16-pillar 267-task standard inventory & index weights (ID-05b)."""
from __future__ import annotations

from bench_tc.core.engine import (
    BENCH_TC_VERSION,
    COMPOSITE_WEIGHTS,
    INTELLIGENCE_WEIGHTS,
    PILLAR_REGISTRY,
    STANDARD_TASK_INVENTORY,
    TaskSpec,
    list_presets,
    resolve_preset,
    resolve_seed,
)

__all__ = [
    "BENCH_TC_VERSION",
    "COMPOSITE_WEIGHTS",
    "INTELLIGENCE_WEIGHTS",
    "PILLAR_REGISTRY",
    "STANDARD_TASK_INVENTORY",
    "TaskSpec",
    "list_presets",
    "resolve_preset",
    "resolve_seed",
]
