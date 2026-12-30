"""Tests for Section B: 72-task opt-in v6 expansion, catalog, false-reject/accept audit & duplicate detector."""
from __future__ import annotations

import collections

from bench_tc import cli as bench_cli
from bench_tc.core.profiles import ALL_16_PILLARS, build_worklist
from bench_tc.core.task_quality import (
    ANCHOR_TASK_IDS,
    audit_graders_false_reject_accept,
    build_full_task_catalog,
    detect_near_duplicates,
    evaluate_calibration_gate,
)
from bench_tc.pillars.expansion_v6 import (
    EXPANSION_V6_PACKS,
    build_expansion_v6_tasks,
    verify_expansion_v6,
)


def test_expansion_v6_structure_72_tasks_6_packs_and_opt_in_only():
    tasks_42 = build_expansion_v6_tasks(seed=42)
    tasks_99 = build_expansion_v6_tasks(seed=99)
    assert len(tasks_42) == 72
    assert len(tasks_99) == 72
    assert len({t.id for t in tasks_42}) == 72

    # Exactly 6 packs × 12 tasks = 72; each pack has 4 everyday + 4 edge + 4 state_change_incomplete
    by_pack = collections.defaultdict(list)
    for t in tasks_42:
        assert t.certified_ranking_eligible is False
        by_pack[t.budgets["pack"]].append(t)
    assert tuple(by_pack.keys()) == EXPANSION_V6_PACKS or set(by_pack.keys()) == set(EXPANSION_V6_PACKS)
    for pname, items in by_pack.items():
        assert len(items) == 12, f"{pname} has {len(items)} tasks"
        cats = collections.Counter(t.budgets["category"] for t in items)
        assert cats == {"everyday": 4, "edge": 4, "state_change_incomplete": 4}, f"{pname} cats={cats}"

    # Existing standard 267 untouched unless opt-in flag passed
    wl_std = build_worklist(pillars=ALL_16_PILLARS, profile="standard", seed=42)
    assert len(wl_std) == 267
    wl_v6 = build_worklist(pillars=ALL_16_PILLARS, profile="standard", seed=42, with_v6_expansion=True)
    assert len(wl_v6) == 267 + 72

    # Substantive parametric seed variation across seeds 42 and 99
    h42 = {t.id: t.task_hash() for t in tasks_42}
    h99 = {t.id: t.task_hash() for t in tasks_99}
    changed = sum(1 for tid in h42 if h42[tid] != h99[tid])
    assert changed >= 40, f"Expected broad parametric seed variation, got {changed}/72"


def test_expansion_v6_zero_false_reject_zero_false_accept_and_zero_clones():
    tasks_42 = build_expansion_v6_tasks(seed=42)
    tasks_99 = build_expansion_v6_tasks(seed=99)

    # Grader false-reject / false-accept audit across BOTH seeds 42 & 99
    aud_42 = audit_graders_false_reject_accept(tasks_42)
    assert aud_42["passed"] is True, aud_42
    assert aud_42["alt_valid_checked"] >= 72
    assert aud_42["negatives_checked"] >= 72

    aud_99 = audit_graders_false_reject_accept(tasks_99)
    assert aud_99["passed"] is True, aud_99

    # Near-duplicate detector: 0 unintended clones (intentional visual invariance pairs allowed via pair_id!)
    dup = detect_near_duplicates(tasks_42, threshold=0.72)
    assert dup["clean"] is True, f"Unintended near-duplicates: {dup['unintended_near_duplicates']}"

    # CLI verify-v6 returns 0
    assert verify_expansion_v6(seed=42) == 0
    assert bench_cli.main(["verify-v6", "--seed", "99"]) == 0


def test_full_task_catalog_anchors_and_calibration_gate():
    cat = build_full_task_catalog(seed=42)
    # 267 standard + 19 v5 + 72 v6 + 24 frontier ceiling = 382 tasks
    assert cat["counts_by_track"]["standard_267"] == 267
    assert cat["counts_by_track"]["v5_extensions"] == 19
    assert cat["counts_by_track"]["v6_expansion"] == 72
    assert cat["counts_by_track"]["frontier_ceiling"] == 24
    assert cat["total_tasks"] == 382
    assert len(ANCHOR_TASK_IDS) == 16

    required_keys = {
        "id", "pillar", "what_it_evaluates", "family", "language", "difficulty",
        "requirements", "available_info", "verifiable_outcome", "permitted_solutions",
        "evaluation_mode", "version", "provenance", "certified_ranking_eligible",
    }
    for row in cat["tasks"]:
        assert required_keys.issubset(row.keys())

    # Calibration gate rejects saturated or low-discrimination packs and approves well-calibrated packs
    gate_bad = evaluate_calibration_gate({"t1": 1.0, "t2": 0.95}, {"t1": 0.0, "t2": 0.05})
    assert gate_bad["eligible"] is False
    gate_ok = evaluate_calibration_gate({"t1": 0.45, "t2": 0.60, "t3": 0.35}, {"t1": 0.30, "t2": 0.25, "t3": 0.40})
    assert gate_ok["eligible"] is True
