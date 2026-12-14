"""
External Private Holdout & Declarative Custom Pack Loader (`--pack`, ID-05b).

Supports:
  1. Python packs (`.py`) defining `build_tasks(seed)` and/or `build_agent_envs(seed)`
  2. Declarative YAML/JSON packs (`.yaml` / `.yml` / `.json`) with optional
     seed-indexed `variants:` so users can write custom domain evals with zero Python!
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
from typing import Any, Dict, List, Tuple

import yaml


def _load_declarative_pack(p: pathlib.Path, seed: int) -> Tuple[List[Any], List[Dict[str, Any]]]:
    from bench_tc.core.engine import TaskSpec

    raw_txt = p.read_text(encoding="utf-8")
    doc = json.loads(raw_txt) if p.suffix.lower() == ".json" else yaml.safe_load(raw_txt)
    if not isinstance(doc, dict):
        raise ValueError(f"Declarative pack {p} must be a mapping with a 'tasks' list.")

    single_tasks: List[Any] = []
    for item in doc.get("tasks") or []:
        if not isinstance(item, dict):
            continue
        chosen = dict(item)
        variants = item.get("variants")
        if isinstance(variants, list) and variants:
            h_idx = int(hashlib.sha256(f"{item.get('id', '')}:{seed}".encode("utf-8")).hexdigest()[:8], 16) % len(variants)
            v = variants[h_idx]
            if isinstance(v, dict):
                chosen.update(v)
        single_tasks.append(TaskSpec(
            id=str(chosen["id"]),
            pillar=str(chosen.get("pillar", "p01")),
            title=str(chosen.get("title", chosen["id"])),
            difficulty=str(chosen.get("difficulty", "hard")),
            seed=seed,
            system=chosen.get("system"),
            prompt=str(chosen["prompt"]),
            grader=dict(chosen.get("grader") or {"type": "exact", "params": {"expected": ""}}),
            oracle=dict(chosen.get("oracle") or {"content": ""}),
            negative_controls=list(chosen.get("negative_controls") or []),
            tags=list(chosen.get("tags") or ["custom_yaml"]),
        ))
    return single_tasks, []


def load_external_pack(pack_path: pathlib.Path, seed: int = 42) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """
    Load an external Python (`.py`) or declarative YAML/JSON (`.yaml`/`.yml`/`.json`) pack.
    Returns (single_tasks, agentic_specs).
    """
    p = pathlib.Path(pack_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Holdout pack not found: {p}")

    if p.suffix.lower() in (".yaml", ".yml", ".json"):
        return _load_declarative_pack(p, seed)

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
