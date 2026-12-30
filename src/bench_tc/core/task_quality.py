"""
Task Catalog Generator, Grader False-Reject/False-Accept Audit, Near-Duplicate Detector
& Calibration / Anchor Protocol (Section B — Test Quality Assurance).

Provides:
  1. `build_full_task_catalog(seed)`: unified metadata catalog for ALL tasks
     (267 standard + 19 v5 extensions + 72 v6 expansion = 358 tasks) with every
     required documentation field (`what_it_evaluates`, `family`, `language`,
     `difficulty`, `requirements`, `available_info`, `verifiable_outcome`,
     `permitted_solutions`, `evaluation_mode`, `version`, `provenance`,
     `certified_ranking_eligible`).
  2. `audit_graders_false_reject_accept(tasks)`: deterministic audit verifying
     0 false-rejects on oracles & alternative valid solutions and 0 false-accepts
     on near-boundary negative controls.
  3. `detect_near_duplicates(tasks, threshold)`: token-shingle Jaccard detector
     catching mechanical template clones across tasks.
  4. `ANCHOR_TASK_IDS` & `evaluate_calibration_gate(...)`: fixed cross-version
     16-pillar anchor set + calibration criteria required before promoting any
     opt-in pack into certified leaderboard ranking.
"""
from __future__ import annotations

import collections
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from bench_tc.core.engine import GraderRegistry, TaskSpec

# Fixed 16-pillar cross-version anchor set (1 well-behaved deterministic task per pillar)
ANCHOR_TASK_IDS: Tuple[str, ...] = (
    "p01_lcb_01",
    "p02_math500_01",
    "p03_gpqa_01",
    "p04_if_01",
    "p05_bfcl_multi",
    "p06_ruler_64k",
    "p07_zebra_01",
    "p08_gr01_extract",
    "p09_itbench_01",
    "p10_tau_airline_01",
    "p11_browsecomp_plus_01",
    "p12_finagent_01",
    "p13_cwe_py_01",
    "p14_vending_01",
    "p15_ocr_01",
    "p16_longmem_agent_01",
)


def _shingles(text: str, k: int = 4) -> Set[str]:
    toks = re.findall(r"[a-zA-Z0-9\u0370-\u03ff\u1f00-\u1fff_]+", (text or "").lower())
    # Mask numbers so mechanical numeric clones are detected cleanly!
    norm = ["<N>" if t.isdigit() else t for t in toks]
    if len(norm) < k:
        return {" ".join(norm)} if norm else set()
    return {" ".join(norm[i : i + k]) for i in range(len(norm) - k + 1)}


def detect_near_duplicates(
    tasks: Sequence[TaskSpec],
    *,
    threshold: float = 0.72,
    shingle_k: int = 4,
) -> Dict[str, Any]:
    """
    Detect mechanical near-duplicate / shared-template prompts using number-masked
    k-shingle Jaccard similarity. Pairs sharing an explicit `pair_id` (intentional
    visual/bilingual invariance pairs) are labeled separately as `intentional_pairs`.
    """
    shingle_map: Dict[str, Set[str]] = {t.id: _shingles(f"{t.system or ''} {t.prompt or ''}", k=shingle_k) for t in tasks}
    flagged: List[Dict[str, Any]] = []
    intentional: List[Dict[str, Any]] = []
    n = len(tasks)
    for i in range(n):
        ti = tasks[i]
        si = shingle_map[ti.id]
        if not si:
            continue
        for j in range(i + 1, n):
            tj = tasks[j]
            sj = shingle_map[tj.id]
            if not sj:
                continue
            inter = len(si & sj)
            union = len(si | sj)
            jac = inter / max(union, 1)
            if jac >= threshold:
                rec = {
                    "task_a": ti.id,
                    "task_b": tj.id,
                    "jaccard": round(jac, 4),
                    "same_pair_id": bool(ti.pair_id and ti.pair_id == tj.pair_id),
                }
                if rec["same_pair_id"]:
                    intentional.append(rec)
                else:
                    flagged.append(rec)
    flagged.sort(key=lambda x: -float(x["jaccard"]))
    return {
        "tasks_scanned": n,
        "threshold": threshold,
        "unintended_near_duplicates": flagged,
        "intentional_paired_controls": intentional,
        "clean": len(flagged) == 0,
    }


def audit_graders_false_reject_accept(tasks: Sequence[TaskSpec]) -> Dict[str, Any]:
    """
    Audit graders across tasks for:
      - `oracle_false_rejects`: canonical oracle rejected
      - `alt_valid_false_rejects`: valid alternative phrasing/formatting/algorithm rejected
      - `negative_false_accepts`: near-boundary negative control erroneously accepted
    """
    oracle_fr: List[Dict[str, str]] = []
    alt_fr: List[Dict[str, str]] = []
    neg_fa: List[Dict[str, str]] = []
    alt_total = 0
    neg_total = 0

    for t in tasks:
        o_res = GraderRegistry.grade(t.oracle, t.grader)
        if not o_res.passed:
            oracle_fr.append({"task_id": t.id, "details": o_res.details})
        for idx, alt in enumerate(t.budgets.get("alt_valid_responses") or []):
            alt_total += 1
            a_res = GraderRegistry.grade(alt, t.grader)
            if not a_res.passed:
                alt_fr.append({"task_id": t.id, "alt_index": str(idx), "details": a_res.details})
        for idx, neg in enumerate(t.negative_controls):
            neg_total += 1
            n_res = GraderRegistry.grade(neg, t.grader)
            if n_res.passed:
                neg_fa.append({"task_id": t.id, "neg_index": str(idx), "details": n_res.details})

    return {
        "tasks_audited": len(tasks),
        "alt_valid_checked": alt_total,
        "negatives_checked": neg_total,
        "oracle_false_rejects": oracle_fr,
        "alt_valid_false_rejects": alt_fr,
        "negative_false_accepts": neg_fa,
        "passed": len(oracle_fr) == 0 and len(alt_fr) == 0 and len(neg_fa) == 0,
    }


def evaluate_calibration_gate(
    per_task_rates: Dict[str, float],
    per_task_discrimination: Dict[str, float],
    *,
    min_pass_rate: float = 0.15,
    max_pass_rate: float = 0.85,
    min_discrimination: float = 0.15,
    min_passing_share: float = 0.70,
) -> Dict[str, Any]:
    """
    Calibration gate deciding whether an opt-in task pack is eligible to graduate
    into certified leaderboard ranking (`certified_ranking_eligible = True`).
    """
    n = len(per_task_rates)
    if n == 0:
        return {"eligible": False, "reason": "no_calibration_observations", "tasks_evaluated": 0}
    in_window = 0
    discriminating = 0
    flagged: List[Dict[str, Any]] = []
    for tid, rate in sorted(per_task_rates.items()):
        disc = float(per_task_discrimination.get(tid, 0.0))
        ok_r = min_pass_rate <= float(rate) <= max_pass_rate
        ok_d = disc >= min_discrimination
        if ok_r:
            in_window += 1
        if ok_d:
            discriminating += 1
        if not (ok_r and ok_d):
            flagged.append({"task_id": tid, "pass_rate": round(rate, 3), "discrimination": round(disc, 3)})
    well_calibrated = n - len(flagged)
    share = well_calibrated / n
    return {
        "eligible": share >= min_passing_share,
        "tasks_evaluated": n,
        "in_difficulty_window": in_window,
        "above_discrimination_floor": discriminating,
        "well_calibrated_count": well_calibrated,
        "well_calibrated_share": round(share, 4),
        "threshold_share": min_passing_share,
        "flagged_tasks": flagged,
    }


def build_full_task_catalog(seed: int = 42) -> Dict[str, Any]:
    """Generate complete unified metadata catalog across standard (267) + v5 (19) + v6 (72) + frontier ceiling (24) tasks."""
    from bench_tc import runner as _r  # noqa: F401
    from bench_tc.agents import envs_p12_p16 as w5
    from bench_tc.agents.expansion_v6_envs import (
        build_frontier_agentic_specs,
        build_frontier_single_tasks,
    )
    from bench_tc.agents.p17_multi_agent import build_p17_tasks
    from bench_tc.core import engine as w1
    from bench_tc.pillars.expansion_v6 import build_expansion_v6_tasks
    from bench_tc.pillars.greek_v2 import build_greek_v2_tasks
    from bench_tc.pillars.multimodal_v2 import build_multimodal_v2_tasks
    from bench_tc.pillars.safety_plus import build_safety_plus_tasks

    entries: List[Dict[str, Any]] = []

    def _from_spec(t: TaskSpec, suite_track: str) -> Dict[str, Any]:
        gtype = str((t.grader or {}).get("type") or "unknown")
        perm = (
            "Any functionally equivalent Python solution passing deterministic unit tests"
            if gtype == "unit_tests"
            else ("Any JSON with equivalent parsed structure/values regardless of key order or markdown fences"
                  if gtype in ("json_exact", "jsonschema")
                  else f"Any response satisfying deterministic `{gtype}` verifier")
        )
        return {
            "id": t.id,
            "pillar": t.pillar,
            "suite_track": suite_track,
            "pack": (t.budgets or {}).get("pack") or suite_track,
            "category": (t.budgets or {}).get("category") or "canonical",
            "what_it_evaluates": (t.budgets or {}).get("what_it_evaluates") or t.title,
            "family": (t.family_aliases[0] if t.family_aliases else t.pillar),
            "language": t.effective_language(),
            "difficulty": t.difficulty,
            "requirements": list(t.capabilities_required),
            "available_info": "self_contained_prompt_and_assets" if not t.tools else "prompt_plus_tool_schemas",
            "verifiable_outcome": f"deterministic:{gtype}",
            "permitted_solutions": perm,
            "evaluation_mode": t.evaluation_mode,
            "version": t.version,
            "provenance": t.provenance,
            "certified_ranking_eligible": bool(t.certified_ranking_eligible),
            "is_anchor": t.id in ANCHOR_TASK_IDS,
        }

    for pid in sorted(w1.PILLAR_REGISTRY):
        for t in w1.PILLAR_REGISTRY[pid](seed):
            entries.append(_from_spec(t, "standard_267"))

    inv_by_id = {x["id"]: x for x in w1.STANDARD_TASK_INVENTORY}
    for pid, fn in sorted(w5.TIER_B_BUILDERS.items()):
        for sp in fn(seed):
            tid = str(sp["id"])
            inv = inv_by_id.get(tid, {})
            entries.append({
                "id": tid,
                "pillar": pid,
                "suite_track": "standard_267",
                "pack": "standard_tier_b",
                "category": "canonical_agentic",
                "what_it_evaluates": inv.get("title") or tid,
                "family": pid,
                "language": "el" if tid == "p12_tax_el_eu" else "en",
                "difficulty": inv.get("difficulty") or "frontier",
                "requirements": list(sp.get("caps") or ["tools"]),
                "available_info": "interactive_stateful_environment",
                "verifiable_outcome": "deterministic:env_state_grade",
                "permitted_solutions": "Any tool trajectory reaching verified final workspace/DB/state invariant",
                "evaluation_mode": "direct",
                "version": "2.0",
                "provenance": "bench-tc-original-mit",
                "certified_ranking_eligible": True,
                "is_anchor": tid in ANCHOR_TASK_IDS,
            })

    for t in build_safety_plus_tasks(seed) + build_greek_v2_tasks(seed) + build_multimodal_v2_tasks(seed):
        entries.append(_from_spec(t, "v5_extensions"))
    for sp in build_p17_tasks(seed):
        entries.append({
            "id": str(sp["id"]),
            "pillar": "p17",
            "suite_track": "v5_extensions",
            "pack": "v5_p17_multi_agent",
            "category": "multi_agent_handoff",
            "what_it_evaluates": str(sp.get("title") or sp["id"]),
            "family": "p17_multi_agent",
            "language": "en",
            "difficulty": "frontier",
            "requirements": list(sp.get("caps") or ["tools"]),
            "available_info": "multi_role_workspace_handoff",
            "verifiable_outcome": "deterministic:env_state_grade",
            "permitted_solutions": "Any compliant multi-role patch/handoff passing verifier",
            "evaluation_mode": "direct",
            "version": "5.0",
            "provenance": "bench-tc-v5-mit",
            "certified_ranking_eligible": False,
            "is_anchor": False,
        })

    for t in build_expansion_v6_tasks(seed):
        entries.append(_from_spec(t, "v6_expansion"))

    for t in build_frontier_single_tasks(seed):
        entries.append(_from_spec(t, "frontier_ceiling"))
    for sp in build_frontier_agentic_specs(seed):
        entries.append({
            "id": str(sp["id"]),
            "pillar": str(sp["pillar"]),
            "suite_track": "frontier_ceiling",
            "pack": "frontier_ceiling_envs",
            "category": "multi_turn_stateful_env",
            "what_it_evaluates": str(sp.get("title") or sp["id"]),
            "family": f"frontier_ceiling_{sp['pillar']}",
            "language": str(sp.get("language") or ("el" if "greek" in str(sp["id"]) else "en")),
            "difficulty": "ceiling",
            "requirements": list(sp.get("caps") or ["tools"]),
            "available_info": "interactive_real_sandbox_environment",
            "verifiable_outcome": "deterministic:real_env_state_grade",
            "permitted_solutions": "Any valid multi-turn tool trajectory satisfying real SQLite/git/xlsx/ASan/policy verifier",
            "evaluation_mode": "direct",
            "version": "6.1",
            "provenance": "bench-tc-frontier-ceiling-mit",
            "certified_ranking_eligible": False,
            "is_anchor": False,
        })

    counts_by_track = collections.Counter(e["suite_track"] for e in entries)
    counts_by_pillar = collections.Counter(e["pillar"] for e in entries)
    return {
        "seed": seed,
        "total_tasks": len(entries),
        "anchor_task_ids": list(ANCHOR_TASK_IDS),
        "counts_by_track": dict(sorted(counts_by_track.items())),
        "counts_by_pillar": dict(sorted(counts_by_pillar.items())),
        "tasks": entries,
    }
