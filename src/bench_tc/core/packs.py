"""
External Private Holdout Pack Loader (`--pack /path/to/private_eval.py`).
Allows users to keep sealed, uncontaminated evaluation tasks outside public git
and run them with the full bench-tc telemetry, grader, and reporting pipeline.
"""
from __future__ import annotations

import importlib.util
import pathlib
from typing import Any, Dict, List, Tuple


def load_external_pack(pack_path: pathlib.Path, seed: int = 42) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """
    Load an external Python pack module defining either:
      - `build_tasks(seed: int) -> List[TaskSpec]` (single-turn Tier A/C tasks)
      - `build_agent_envs(seed: int) -> List[Dict[str, Any]]` (Tier B agentic specs)
    Returns (single_tasks, agentic_specs).
    """
    p = pathlib.Path(pack_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Holdout pack not found: {p}")
    spec = importlib.util.spec_from_file_location(f"bench_tc_pack_{p.stem}", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Python module from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]

    single_tasks: List[Any] = []
    agentic_specs: List[Dict[str, Any]] = []
    if hasattr(mod, "build_tasks") and callable(mod.build_tasks):
        single_tasks.extend(mod.build_tasks(seed))
    if hasattr(mod, "build_agent_envs") and callable(mod.build_agent_envs):
        agentic_specs.extend(mod.build_agent_envs(seed))
    return single_tasks, agentic_specs
