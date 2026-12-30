"""
External Private Holdout & Declarative Custom Pack Loader (`--pack`, ID-05b).

Hardened v2 contract:
  1. Validates declarative YAML/JSON schema strictly (required `id`, `prompt`, valid
     `grader` dict with `type`, rejects malformed entries & duplicate task IDs before
     any inference call!).
  2. Executable Python packs (`.py`) emit an explicit security warning and can be
     strictly blocked via `allow_py_pack=False` (opt-in required when hardened).
  3. Rejects duplicate task IDs within a pack immediately.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys
from typing import Any, Dict, List, Set, Tuple

import yaml


def _validate_declarative_item(item: Any, idx: int, pack_path: pathlib.Path) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"Pack {pack_path}: tasks[{idx}] must be a mapping, got {type(item).__name__}")
    tid = str(item.get("id") or "").strip()
    if not tid:
        raise ValueError(f"Pack {pack_path}: tasks[{idx}] missing non-empty 'id'")
    if not item.get("prompt") and not item.get("variants"):
        raise ValueError(f"Pack {pack_path}: task '{tid}' missing 'prompt' (or 'variants')")
    grader = item.get("grader")
    if grader is not None and (not isinstance(grader, dict) or not grader.get("type")):
        raise ValueError(f"Pack {pack_path}: task '{tid}' has invalid 'grader' (expected dict with 'type')")
    return item


def _load_declarative_pack(p: pathlib.Path, seed: int) -> Tuple[List[Any], List[Dict[str, Any]]]:
    from bench_tc.core.engine import TaskSpec

    raw_txt = p.read_text(encoding="utf-8")
    doc = json.loads(raw_txt) if p.suffix.lower() == ".json" else yaml.safe_load(raw_txt)
    if not isinstance(doc, dict) or not isinstance(doc.get("tasks"), list):
        raise ValueError(f"Declarative pack {p} must be a mapping with a 'tasks' list.")

    single_tasks: List[Any] = []
    seen_ids: Set[str] = set()
    for idx, raw_item in enumerate(doc.get("tasks") or []):
        item = _validate_declarative_item(raw_item, idx, p)
        chosen = dict(item)
        variants = item.get("variants")
        if isinstance(variants, list) and variants:
            h_idx = int(hashlib.sha256(f"{item.get('id', '')}:{seed}".encode("utf-8")).hexdigest()[:8], 16) % len(variants)
            v = variants[h_idx]
            if isinstance(v, dict):
                chosen.update(v)
        tid = str(chosen["id"]).strip()
        if tid in seen_ids:
            raise ValueError(f"Pack {p}: duplicate task_id '{tid}' rejected before inference.")
        seen_ids.add(tid)
        if not chosen.get("prompt"):
            raise ValueError(f"Pack {p}: task '{tid}' resolved variant missing 'prompt'.")
        single_tasks.append(TaskSpec(
            id=tid,
            pillar=str(chosen.get("pillar", "p01")),
            title=str(chosen.get("title", tid)),
            difficulty=str(chosen.get("difficulty", "hard")),
            seed=seed,
            system=chosen.get("system"),
            prompt=str(chosen["prompt"]),
            grader=dict(chosen.get("grader") or {"type": "exact", "params": {"expected": ""}}),
            oracle=dict(chosen.get("oracle") or {"content": ""}),
            negative_controls=list(chosen.get("negative_controls") or []),
            tags=list(chosen.get("tags") or ["custom_yaml"]),
            language=str(chosen.get("language") or ""),
            provenance=f"external_pack:{p.name}",
            certified_ranking_eligible=False,
        ))
    return single_tasks, []


def load_external_pack(
    pack_path: pathlib.Path,
    seed: int = 42,
    *,
    allow_py_pack: bool = True,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """
    Load an external Python (`.py`) or declarative YAML/JSON (`.yaml`/`.yml`/`.json`) pack.
    Validates schema & duplicate task IDs before returning `(single_tasks, agentic_specs)`.
    """
    p = pathlib.Path(pack_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Holdout pack not found: {p}")

    if p.suffix.lower() in (".yaml", ".yml", ".json"):
        return _load_declarative_pack(p, seed)

    if p.suffix.lower() != ".py":
        raise ValueError(f"Unsupported pack extension '{p.suffix}' for {p}. Use .yaml, .yml, .json, or .py.")

    if not allow_py_pack:
        raise PermissionError(
            f"Refusing to execute Python holdout pack '{p.name}' without explicit opt-in (`--allow-py-pack`). "
            "Prefer declarative .yaml/.json packs for untrusted tasks."
        )
    print(f"[SECURITY WARNING] Executing arbitrary Python holdout pack: {p.name}", file=sys.stderr)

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

    seen: Set[str] = set()
    for t in single_tasks:
        tid = str(getattr(t, "id", "")).strip()
        if not tid:
            raise ValueError(f"Python pack {p.name} returned a TaskSpec without 'id'.")
        if tid in seen:
            raise ValueError(f"Python pack {p.name} contains duplicate task_id '{tid}'.")
        seen.add(tid)
    for sp in agentic_specs:
        tid = str(sp.get("id") or "").strip()
        if not tid:
            raise ValueError(f"Python pack {p.name} returned an agentic spec without 'id'.")
        if tid in seen:
            raise ValueError(f"Python pack {p.name} contains duplicate task_id '{tid}'.")
        seen.add(tid)
    return single_tasks, agentic_specs
