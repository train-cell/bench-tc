"""Scoring Engine v2 & Unified Schema Verification Tests (Workstream 1)."""
from __future__ import annotations

import dataclasses
import json
import pathlib

from bench_tc import runner as w6
from bench_tc.analysis.diff_gate import diff_runs
from bench_tc.analysis.ecl import build_ecl_analysis, render_ecl_svg_heatmap
from bench_tc.core import engine as w1
from bench_tc.core.comparison import (
    clear_comparison_cache,
    compare_model_family,
    compare_models,
    holm_bonferroni_adjust,
    mcnemar_test,
)
from bench_tc.core.regrade import regrade_run_private
from bench_tc.core.schema import (
    ExecutionStatus,
    GradeStatus,
    VerdictCode,
    normalize_legacy_run,
)
from bench_tc.pillars.greek_v2 import compute_multilingual_drift


def test_json_exact_strict_positive_and_adversarial_cases() -> None:
    G = w1.GraderRegistry.grade
    gold = {"q1_choice": "B", "q2_choice": "D", "invariant_entity": "SHA-256", "nums": [1, 2], "ok": True, "price": 12.5}
    spec = {"type": "json_exact", "params": {"expected": gold}}

    # Positive equivalent serializations: reordered keys, pretty whitespace, Unicode escape
    reordered = json.dumps({"invariant_entity": "SHA-256", "nums": [1, 2], "ok": True, "price": 12.5, "q2_choice": "D", "q1_choice": "B"}, indent=2)
    out_ok = G({"content": reordered}, spec)
    assert out_ok.passed and out_ok.submetrics["content_correct"] is True

    # Unicode escape equivalence for Greek JSON
    gr_spec = {"type": "json_exact", "params": {"expected": {"article": "ΑΡΘΡΟ-2"}}}
    assert G({"content": '{"article": "\\u0391\\u03a1\\u0398\\u03a1\\u039f-2"}'}, gr_spec).passed
    assert G({"content": '{"article": "ΑΡΘΡΟ-2"}'}, gr_spec).passed

    # Adversarial rejections
    # 1. Duplicate keys
    assert not G({"content": '{"a": 1, "a": 2}'}, {"type": "json_exact", "params": {"expected": {"a": 2}}}).passed
    # 2. NaN / Infinity
    assert not G({"content": '{"x": NaN}'}, {"type": "json_exact", "params": {"expected": {"x": 1.0}}}).passed
    assert not G({"content": '{"x": Infinity}'}, {"type": "json_exact", "params": {"expected": {"x": 1.0}}}).passed
    # 3. Wrong type: bool vs int, int vs float, str vs int
    assert not G({"content": '{"ok": 1}'}, {"type": "json_exact", "params": {"expected": {"ok": True}}}).passed
    assert not G({"content": '{"n": true}'}, {"type": "json_exact", "params": {"expected": {"n": 1}}}).passed
    assert not G({"content": '{"n": 1.0}'}, {"type": "json_exact", "params": {"expected": {"n": 1}}}).passed
    assert not G({"content": '{"n": "1"}'}, {"type": "json_exact", "params": {"expected": {"n": 1}}}).passed
    # 4. Wrong case
    assert not G({"content": '{"a": "sha-256"}'}, {"type": "json_exact", "params": {"expected": {"a": "SHA-256"}}}).passed
    # 5. Wrong array order
    assert not G({"content": '{"nums": [2, 1]}'}, {"type": "json_exact", "params": {"expected": {"nums": [1, 2]}}}).passed
    # 6. Extra field / missing field
    assert not G({"content": '{"a": 1, "extra": 2}'}, {"type": "json_exact", "params": {"expected": {"a": 1}}}).passed
    assert not G({"content": '{}'}, {"type": "json_exact", "params": {"expected": {"a": 1}}}).passed
    # 7. Markdown fences & trailing prose
    assert not G({"content": '```json\n{"a": 1}\n```'}, {"type": "json_exact", "params": {"expected": {"a": 1}}}).passed
    assert not G({"content": '{"a": 1}\nHope this helps!'}, {"type": "json_exact", "params": {"expected": {"a": 1}}}).passed

    # Separate format compliance vs content correctness
    arc_spec = {"type": "json_exact", "params": {"expected": [[1, 0], [0, 1]], "compact_preferred": True}}
    spaced = G({"content": "[[1, 0], [0, 1]]"}, arc_spec)
    compact = G({"content": "[[1,0],[0,1]]"}, arc_spec)
    assert spaced.passed and spaced.submetrics["content_correct"] is True and spaced.submetrics["format_compliant"] is False
    assert compact.passed and compact.submetrics["content_correct"] is True and compact.submetrics["format_compliant"] is True

    # Strict format enforcement when explicitly demanded (p04_mc_02 exact key order)
    ord_spec = {"type": "json_exact", "params": {"expected": {"port": 9000, "mode": "audit"}, "require_key_order": True, "expected_key_order": ["port", "mode"], "strict_format": True}}
    assert G({"content": '{"port": 9000, "mode": "audit"}'}, ord_spec).passed
    wrong_ord = G({"content": '{"mode": "audit", "port": 9000}'}, ord_spec)
    assert not wrong_ord.passed and wrong_ord.submetrics["content_correct"] is True and wrong_ord.submetrics["format_compliant"] is False


def test_comparison_antisymmetry_multisample_p17_and_decision_rule(tmp_path: pathlib.Path) -> None:
    clear_comparison_cache()
    # 1. Ten tasks transitioning 0/10 -> 10/10: delta = B - A = +100, CI = [+100, +100]
    ta = [{"task_id": f"t{i}", "pillar": "p01", "pass_at_1": 0.0, "task_hash": f"h{i}"} for i in range(10)]
    tb = [{"task_id": f"t{i}", "pillar": "p01", "pass_at_1": 1.0, "task_hash": f"h{i}"} for i in range(10)]
    ma = {"model": "A", "tasks": ta, "summary": w6.compute_all_indices(ta)}
    mb = {"model": "B", "tasks": tb, "summary": w6.compute_all_indices(tb)}

    cab = compare_models(ma, mb, resamples=2000, seed=42)
    cba = compare_models(mb, ma, resamples=2000, seed=42)
    assert cab.direction == "B - A"
    assert cab.delta == 100.0 and cab.ci_95 == [100.0, 100.0]
    assert cab.verdict_code == VerdictCode.B_SUPERIOR and cab.winner == "B"
    assert cba.delta == -100.0 and cba.ci_95 == [-100.0, -100.0]
    assert cba.verdict_code == VerdictCode.A_SUPERIOR and cba.winner == "B"

    # Also verify via diff_runs
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps({"run_id": "ra", "models": [ma]}))
    pb.write_text(json.dumps({"run_id": "rb", "models": [mb]}))
    dr = diff_runs(pa, pb)
    assert dr["delta_composite"] == 100.0 and dr["ci_95_diff"] == [100.0, 100.0]
    dr_rev = diff_runs(pb, pa)
    assert dr_rev["delta_composite"] == -100.0 and dr_rev["ci_95_diff"] == [-100.0, -100.0]

    # 2. Multi-sample 0 -> 2/3 preserves continuous proportion and disables binary McNemar
    ms_a = {"model": "A", "tasks": [{"task_id": "t0", "pillar": "p01", "pass_at_1": 0.0}]}
    ms_b = {"model": "B", "tasks": [{"task_id": "t0", "pillar": "p01", "pass_at_1": round(2 / 3, 4)}]}
    cms = compare_models(ms_a, ms_b, resamples=500, seed=42)
    assert cms.mcnemar["applicable"] is False
    assert len(cms.disagreements["b_wins"]) == 1
    assert abs(cms.disagreements["b_wins"][0]["pass_b"] - round(2 / 3, 4)) < 1e-4
    assert abs((cms.delta or 0.0) - 66.67) < 0.05

    # 3. P17-only run: Composite MUST be None (null), NEVER 0.0!
    p17_rows = [{"task_id": "p17_handoff_01", "pillar": "p17", "pass_at_1": 1.0}]
    s_p17 = w6.compute_all_indices(p17_rows)
    assert s_p17["indices"]["composite"] is None
    assert s_p17["indices"]["p17_multi_agent"] == 100.0

    # 4. Exact McNemar method tagging (>400 discordant uses chi2 approx)
    assert mcnemar_test(10, 0)["method"] == "exact_binomial"
    assert mcnemar_test(250, 200)["method"] == "chi2_continuity_approx"

    # 5. Holm-Bonferroni adjustment
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, None])
    assert adj[0] == 0.03 and adj[2] == 0.06 and adj[1] == 0.06 and adj[3] is None

    # 6. Exact tie -> practical equivalence (no false winner!)
    tie_a = {"model": "T1", "tasks": [{"task_id": f"t{i}", "pillar": "p01", "pass_at_1": 1.0 if i < 5 else 0.0} for i in range(10)]}
    tie_b = {"model": "T2", "tasks": [{"task_id": f"t{i}", "pillar": "p01", "pass_at_1": 1.0 if i < 5 else 0.0} for i in range(10)]}
    ctie = compare_models(tie_a, tie_b, resamples=500, seed=42)
    assert ctie.verdict_code == VerdictCode.PRACTICAL_EQUIVALENCE and ctie.winner is None

    # 7. Family comparison applies Holm correction
    fam = compare_model_family([ma, mb, tie_a], resamples=500, seed=42)
    assert len(fam) == 3 and all(c.family_size == 3 for c in fam)


def test_ecl_order_invariant_and_missing_depth_and_real_language_tags() -> None:
    # Shuffling P06 rows without depth must produce identical output & no invented depths
    rr = [{"task_id": f"t{i}", "pillar": "p06", "target_tokens": 8192, "pass_at_1": v} for i, v in enumerate([1.0, 0.0, 0.0, 0.0, 1.0])]
    e1 = build_ecl_analysis(rr)
    e2 = build_ecl_analysis(rr[1:] + rr[:1])
    assert e1 == e2
    assert e1["has_depth_data"] is False
    assert e1["lost_in_the_middle_dip_pp"] is None
    assert e1["depths"] == [] and e1["matrix"] == {}
    svg = render_ecl_svg_heatmap(e1)
    assert "hidden" in svg.lower()

    # Language tagging must NEVER match 'gr' inside English IDs
    rows = [
        {"task_id": "p01_migrate_01", "pillar": "p01", "pass_at_1": 0.0},
        {"task_id": "p06_graphwalks_01", "pillar": "p06", "pass_at_1": 0.0},
        {"task_id": "p07_nonogram_01", "pillar": "p07", "pass_at_1": 0.0},
        {"task_id": "p15_diagram_to_code_01", "pillar": "p15", "pass_at_1": 0.0},
        {"task_id": "p08_gr01_extract", "pillar": "p08", "pass_at_1": 1.0, "language": "el", "pair_id": "pair1"},
        {"task_id": "p08_en01_extract", "pillar": "p08", "pass_at_1": 1.0, "language": "en", "pair_id": "pair1"},
    ]
    drift = compute_multilingual_drift(rows)
    assert drift["el_n"] == 1
    assert drift["en_n"] == 5
    assert drift["paired_n"] == 1
    assert drift["paired_gap_el_minus_en_pp"] == 0.0


def test_audit_fix507_reproduction_and_private_derivative_regrade(tmp_path: pathlib.Path) -> None:
    """
    Offline reproduction against local audit runs (if present on owner's machine):
      - fix507 paired stratified bootstrap: 281 base tasks x 3 seeds = 843 weighted rows,
        delta ~ +0.48, 95% CI ~ [-1.95, +2.81], verdict = uncertain (no clear winner).
      - Private derivative regrade into tmp_path recovers 40/41 (7-model) and 31/33 (fix507)
        without modifying original files!
    """
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    fix_p = repo_root / "runs/unbound-v14-v20-20261226-213604-fix507/results.json"
    fleet_p = repo_root / "runs/auto-20261215-022353/results.json"
    if not (fix_p.exists() and fleet_p.exists()):
        return  # gracefully skip on clean CI clones without private owner runs

    fix_doc = json.loads(fix_p.read_text(encoding="utf-8"))
    norm_doc, warns = normalize_legacy_run(fix_doc)
    assert norm_doc["legacy_compat"] is True and len(warns) >= 1

    ma, mb = fix_doc["models"][0], fix_doc["models"][1]
    cmp = compare_models(ma, mb, delta_threshold=1.0, resamples=20000, seed=42, use_cache=False)
    assert cmp.coverage["base_tasks"] == 281
    assert cmp.coverage["weighted_rows"] == 843
    assert cmp.coverage["common_tasks"] == 849
    assert cmp.coverage["p17_excluded_rows"] == 6
    assert abs((cmp.unrounded_delta or 0.0) - 0.483) < 0.02
    assert cmp.ci_95 is not None and abs(cmp.ci_95[0] - (-1.95)) < 0.12 and abs(cmp.ci_95[1] - 2.81) < 0.12
    assert cmp.verdict_code == VerdictCode.UNCERTAIN and cmp.winner is None

    # Private derivative regrade (strictly in tmp_path — original untouched!)
    before_sha_fleet = fleet_p.read_bytes()
    out_fleet = regrade_run_private(fleet_p, tmp_path / "regraded_fleet")
    assert fleet_p.read_bytes() == before_sha_fleet
    total_rescued_7 = sum(len(m["changed_to_pass"]) for m in out_fleet["models"])
    assert total_rescued_7 == 40, f"Expected 40/41 audit recoveries on 7-model run, got {total_rescued_7}"

    out_fix = regrade_run_private(fix_p, tmp_path / "regraded_fix507")
    total_rescued_2 = sum(len(m["changed_to_pass"]) for m in out_fix["models"])
    assert total_rescued_2 == 31, f"Expected 31/33 audit recoveries on fix507 run, got {total_rescued_2}"
    assert (tmp_path / "regraded_fix507" / "regrade_provenance.json").exists()


def test_infra_error_rows_excluded_from_model_pass_rate() -> None:
    rows = [
        {"task_id": "p01_a", "pillar": "p01", "pass_at_1": 1.0, "execution_status": ExecutionStatus.OK.value, "grade_status": GradeStatus.VALID.value},
        {"task_id": "p01_b", "pillar": "p01", "pass_at_1": None, "execution_status": ExecutionStatus.INFRA_ERROR.value, "grade_status": GradeStatus.PENDING.value},
    ]
    summ = w6.compute_all_indices(rows)
    assert summ["scored_tasks"] == 1
    assert summ["infra_error_tasks"] == 1
    assert summ["pillar_scores"]["p01"] == 100.0
    assert summ["coverage"]["complete_for_composite"] is False
