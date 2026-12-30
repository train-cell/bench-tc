"""
Single Source of Truth for bench-tc Run Profiles, Presets & Filtering (ID-22 / ID-25).

Eliminates drift between `config/profiles.yaml`, `runner.py`, and `--dry-run`:
  - `quick`    : Fast 16-pillar smoke run (3/pillar Tier A, 2/pillar Tier B, 3 Tier C = 41 tasks)
  - `screen`   : Balanced 16-pillar screening slice (5/pillar × 16 = 80 tasks shared across models)
  - `ceiling`  : Hard & ceiling difficulty subset across all 16 pillars
  - `standard` : Full canonical 16-pillar evaluation (267 tasks)
  - `full`     : 3-seed procedural expansion (267 × 3 = 801 tasks)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALL_16_PILLARS: Tuple[str, ...] = tuple(f"p{i:02d}" for i in range(1, 17))

PROFILE_SPECS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "description": "Fast 16-pillar smoke & regression slice (3/pillar Tier A, 2/pillar Tier B, 3 Tier C = 41 tasks)",
        "seeds_offsets": [0],
        "tier_a_per_pillar": 3,
        "tier_b_per_pillar": 2,
        "tier_c_per_pillar": 3,
        "difficulty_filter": None,
        "expected_standard_tasks": 41,
    },
    "screen": {
        "description": "Balanced 16-pillar screening slice (5/pillar × 16 pillars = 80 tasks shared across models)",
        "seeds_offsets": [0],
        "tier_a_per_pillar": 5,
        "tier_b_per_pillar": 5,
        "tier_c_per_pillar": 5,
        "difficulty_filter": None,
        "expected_standard_tasks": 80,
    },
    "ceiling": {
        "description": "Non-saturated frontier differentiation slice (hard + ceiling difficulty tasks)",
        "seeds_offsets": [0],
        "tier_a_per_pillar": None,
        "tier_b_per_pillar": None,
        "tier_c_per_pillar": None,
        "difficulty_filter": ("hard", "ceiling"),
        "expected_standard_tasks": None,
    },
    "standard": {
        "description": "Default canonical 16-pillar frontier evaluation (267 tasks: 162 Tier A, 87 Tier B, 18 Tier C)",
        "seeds_offsets": [0],
        "tier_a_per_pillar": None,
        "tier_b_per_pillar": None,
        "tier_c_per_pillar": None,
        "difficulty_filter": None,
        "expected_standard_tasks": 267,
    },
    "full": {
        "description": "Tight-CI 3-seed procedural expansion (standard × 3 seeds = 801 tasks)",
        "seeds_offsets": [0, 100, 200],
        "tier_a_per_pillar": None,
        "tier_b_per_pillar": None,
        "tier_c_per_pillar": None,
        "difficulty_filter": None,
        "expected_standard_tasks": 801,
    },
}

PRESET_SPECS: Dict[str, Dict[str, Any]] = {
    "coding": {
        "description": "Software engineering, algorithms, autonomous terminal & code security",
        "pillars": ["p01", "p09", "p13"],
        "profile": "standard",
        "language": "all",
    },
    "agentic": {
        "description": "Multi-turn tool calling, MCP, offline browsing, planning & memory",
        "pillars": ["p05", "p09", "p10", "p11", "p14", "p16"],
        "profile": "standard",
        "language": "all",
    },
    "reasoning": {
        "description": "Competition math, graduate STEM, logic puzzles & calibration",
        "pillars": ["p02", "p03", "p07"],
        "profile": "standard",
        "language": "all",
    },
    "long-context": {
        "description": "Long-context 8K–256K needles, offline corpus search & continual memory",
        "pillars": ["p06", "p11", "p16"],
        "profile": "standard",
        "language": "all",
    },
    "greek": {
        "description": "Native Greek & bilingual Greek/English technical evaluation across P04, P05, P08, P12, P15",
        "pillars": ["p04", "p05", "p08", "p12", "p15"],
        "profile": "standard",
        "language": "el",
    },
    "local-assistant": {
        "description": "Balanced daily-driver slice for local Apple Silicon / CUDA assistants",
        "pillars": ["p01", "p04", "p05", "p07", "p08", "p09", "p10", "p13"],
        "profile": "screen",
        "language": "all",
    },
}

# Explicit language tags for Tier B agentic specs that do not instantiate TaskSpec
AGENTIC_LANGUAGE_MAP: Dict[str, str] = {
    "p12_tax_el_eu": "el",
    "fc_p12_greek_mydata_vat_reconciliation_env": "el",
}


def get_profile_spec(profile: str) -> Dict[str, Any]:
    key = (profile or "standard").strip().lower()
    if key not in PROFILE_SPECS:
        raise ValueError(f"Unknown profile '{profile}'. Valid profiles: {', '.join(PROFILE_SPECS)}")
    return dict(PROFILE_SPECS[key])


def item_language(kind: str, obj: Any) -> str:
    """Resolve canonical language tag ('el' | 'en' | 'multi') for any single or agentic worklist item."""
    if kind == "single":
        if hasattr(obj, "effective_language"):
            return str(obj.effective_language())
        return str(getattr(obj, "language", "") or "en")
    tid = str(obj.get("id") or "")
    base_tid = tid.split("_s")[0] if "_s" in tid else tid
    if obj.get("language"):
        return str(obj["language"])
    if base_tid in AGENTIC_LANGUAGE_MAP:
        return AGENTIC_LANGUAGE_MAP[base_tid]
    if str(obj.get("pillar", "")).lower() == "p08":
        return "el"
    return "en"


def matches_language_filter(lang: str, language_filter: str) -> bool:
    lf = (language_filter or "all").strip().lower()
    if lf in ("", "all"):
        return True
    if lf == "el":
        return lang in ("el", "multi")
    if lf == "en":
        return lang in ("en", "multi")
    return lang == lf


def build_worklist(
    *,
    pillars: Sequence[str],
    profile: str = "standard",
    seed: int = 42,
    task_filter: Optional[Sequence[str]] = None,
    language: str = "all",
    pack_path: Optional[Any] = None,
    pack_only: bool = False,
    allow_py_pack: bool = True,
    with_v5_extensions: bool = False,
    with_v6_expansion: bool = False,
    with_frontier_ceiling: bool = False,
) -> List[Tuple[str, Any]]:
    """
    Build the exact deterministic worklist shared by `runner.py`, `--dry-run`, and `manifest.py`.
    Guarantees:
      - Exact profile counts from `PROFILE_SPECS` (quick=41, screen=80, standard=267, full=801).
      - Extensions (`--with-v5-extensions`, `--with-v6-expansion`) STRICTLY respect `--pillars` & `--language`!
      - Rejects duplicate task IDs before execution starts.
    """
    from bench_tc.agents import envs_p12_p16 as w5
    from bench_tc.core import engine as w1
    from bench_tc.core.packs import load_external_pack
    # Ensure v3 registrations are loaded
    from bench_tc import runner as _runner_init  # noqa: F401

    pspec = get_profile_spec(profile)
    seeds_to_run = [int(seed) + int(off) for off in pspec["seeds_offsets"]]
    filter_set = set(task_filter) if task_filter else None
    pillar_set = {p.strip().lower() for p in pillars if p.strip()}
    diff_by_id = {t["id"]: t.get("difficulty", "frontier") for t in w1.STANDARD_TASK_INVENTORY}
    diff_filter = set(pspec["difficulty_filter"]) if pspec.get("difficulty_filter") else None

    def _cap_for_pillar(pid: str, is_agentic: bool) -> Optional[int]:
        if filter_set is not None:
            return None
        if pid == "p15":
            return pspec["tier_c_per_pillar"]
        return pspec["tier_b_per_pillar"] if is_agentic else pspec["tier_a_per_pillar"]

    worklist: List[Tuple[str, Any]] = []
    seen_ids: set[str] = set()

    def _push(kind: str, obj: Any) -> None:
        tid = obj.id if kind == "single" else str(obj["id"])
        if tid in seen_ids:
            raise ValueError(f"Duplicate task_id '{tid}' in worklist (check external packs or task filters).")
        seen_ids.add(tid)
        worklist.append((kind, obj))

    for s_cur in seeds_to_run:
        if not pack_only:
            for pid in pillars:
                pid_l = pid.strip().lower()
                if pid_l in w5.TIER_B_BUILDERS:
                    raw_items = w5.TIER_B_BUILDERS[pid_l](s_cur)
                    filtered_b: List[Dict[str, Any]] = []
                    for sp in raw_items:
                        if filter_set and sp["id"] not in filter_set:
                            continue
                        if diff_filter and diff_by_id.get(sp["id"], "frontier") not in diff_filter:
                            continue
                        if not matches_language_filter(item_language("agentic", sp), language):
                            continue
                        filtered_b.append(sp)
                    cap = _cap_for_pillar(pid_l, is_agentic=True)
                    if cap is not None:
                        filtered_b = filtered_b[:cap]
                    for sp in filtered_b:
                        sp_copy = dict(sp)
                        sp_copy["seed"] = s_cur
                        if len(seeds_to_run) > 1:
                            sp_copy["id"] = f"{sp['id']}_s{s_cur}"
                        _push("agentic", sp_copy)
                elif pid_l in w1.PILLAR_REGISTRY:
                    raw_t = w1.PILLAR_REGISTRY[pid_l](s_cur)
                    filtered_a: List[Any] = []
                    for t in raw_t:
                        if filter_set and t.id not in filter_set:
                            continue
                        if diff_filter and t.difficulty not in diff_filter and diff_by_id.get(t.id, "frontier") not in diff_filter:
                            continue
                        if not matches_language_filter(item_language("single", t), language):
                            continue
                        filtered_a.append(t)
                    cap = _cap_for_pillar(pid_l, is_agentic=False)
                    if cap is not None:
                        filtered_a = filtered_a[:cap]
                    for t in filtered_a:
                        if len(seeds_to_run) > 1:
                            t = dataclasses.replace(t, id=f"{t.id}_s{s_cur}")
                        _push("single", t)

        if pack_path:
            p_single, p_agent = load_external_pack(pack_path, seed=s_cur, allow_py_pack=allow_py_pack)
            for t in p_single:
                if filter_set and t.id not in filter_set:
                    continue
                if not matches_language_filter(item_language("single", t), language):
                    continue
                if len(seeds_to_run) > 1:
                    t = dataclasses.replace(t, id=f"{t.id}_s{s_cur}")
                _push("single", t)
            for sp in p_agent:
                if filter_set and sp["id"] not in filter_set:
                    continue
                if not matches_language_filter(item_language("agentic", sp), language):
                    continue
                sp_copy = dict(sp)
                sp_copy["seed"] = s_cur
                if len(seeds_to_run) > 1:
                    sp_copy["id"] = f"{sp['id']}_s{s_cur}"
                _push("agentic", sp_copy)

        if with_v5_extensions and not pack_only:
            from bench_tc.agents.p17_multi_agent import build_p17_tasks
            from bench_tc.pillars.greek_v2 import build_greek_v2_tasks
            from bench_tc.pillars.multimodal_v2 import build_multimodal_v2_tasks
            from bench_tc.pillars.safety_plus import build_safety_plus_tasks

            ext_single = build_safety_plus_tasks(s_cur) + build_greek_v2_tasks(s_cur) + build_multimodal_v2_tasks(s_cur)
            for t in ext_single:
                # Respect pillar filter unless task was explicitly requested in --tasks!
                if filter_set is not None:
                    if t.id not in filter_set:
                        continue
                elif t.pillar.lower() not in pillar_set:
                    continue
                if not matches_language_filter(item_language("single", t), language):
                    continue
                if len(seeds_to_run) > 1:
                    t = dataclasses.replace(t, id=f"{t.id}_s{s_cur}")
                _push("single", t)
            for sp in build_p17_tasks(s_cur):
                if filter_set is not None:
                    if sp["id"] not in filter_set:
                        continue
                elif "p17" not in pillar_set and set(ALL_16_PILLARS) != pillar_set:
                    # Include P17 automatically when running all 16 pillars or p17 explicitly
                    continue
                if not matches_language_filter(item_language("agentic", sp), language):
                    continue
                sp_copy = dict(sp)
                sp_copy["seed"] = s_cur
                if len(seeds_to_run) > 1:
                    sp_copy["id"] = f"{sp['id']}_s{s_cur}"
                _push("agentic", sp_copy)

        if with_v6_expansion and not pack_only:
            from bench_tc.pillars.expansion_v6 import build_expansion_v6_worklist

            exp_items = build_expansion_v6_worklist(seed=s_cur)
            for kind, obj in exp_items:
                tid = obj.id if kind == "single" else str(obj["id"])
                pid_l = (obj.pillar if kind == "single" else str(obj["pillar"])).lower()
                if filter_set is not None:
                    if tid not in filter_set:
                        continue
                elif pid_l not in pillar_set and not (pid_l == "p17" and set(ALL_16_PILLARS) == pillar_set):
                    continue
                if not matches_language_filter(item_language(kind, obj), language):
                    continue
                if len(seeds_to_run) > 1:
                    if kind == "single":
                        obj = dataclasses.replace(obj, id=f"{tid}_s{s_cur}")
                    else:
                        obj = {**obj, "id": f"{tid}_s{s_cur}", "seed": s_cur}
                _push(kind, obj)

        if with_frontier_ceiling and not pack_only:
            from bench_tc.agents.expansion_v6_envs import build_frontier_ceiling_worklist

            fc_items = build_frontier_ceiling_worklist(seed=s_cur)
            for kind, obj in fc_items:
                tid = obj.id if kind == "single" else str(obj["id"])
                pid_l = (obj.pillar if kind == "single" else str(obj["pillar"])).lower()
                if filter_set is not None:
                    if tid not in filter_set:
                        continue
                elif pid_l not in pillar_set and not (pid_l == "p17" and set(ALL_16_PILLARS) == pillar_set):
                    continue
                if not matches_language_filter(item_language(kind, obj), language):
                    continue
                if len(seeds_to_run) > 1:
                    if kind == "single":
                        obj = dataclasses.replace(obj, id=f"{tid}_s{s_cur}")
                    else:
                        obj = {**obj, "id": f"{tid}_s{s_cur}", "seed": s_cur}
                _push(kind, obj)

    return worklist


def compute_worklist_manifest_hash(worklist: Sequence[Tuple[str, Any]]) -> str:
    """Stable SHA-256 fingerprint of the exact planned task IDs and hashes."""
    items = []
    for kind, obj in worklist:
        if kind == "single":
            items.append({"id": obj.id, "pillar": obj.pillar, "hash": obj.task_hash()})
        else:
            items.append({"id": str(obj["id"]), "pillar": str(obj["pillar"]), "seed": int(obj.get("seed", 42))})
    raw = json.dumps(items, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
