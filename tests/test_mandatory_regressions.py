"""
All 12 Mandatory Regression Tests from AGENT-PROMPT.md Section E.

Verifies every required reliability, statistical, execution, UI, security, and
packaging invariant without relying on hardcoded owner names, hashes, or models.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import pytest

from bench_tc import runner as w6
from bench_tc.analysis.diff_gate import diff_runs
from bench_tc.analysis.ecl import build_ecl_analysis
from bench_tc.automation.autonomous import build_auto_plan
from bench_tc.automation.notify import preview_notification, send_notification
from bench_tc.core import engine as w1
from bench_tc.core.bundles import create_bundle, verify_bundle
from bench_tc.core.comparison import compare_models
from bench_tc.core.manifest import build_run_manifest, check_resume_compatibility
from bench_tc.core.planner import BudgetLedger
from bench_tc.core.schema import ExecutionStatus, GradeStatus, VerdictCode, normalize_legacy_run
from bench_tc.integrations.bridges import export_obsidian_vault_note
from bench_tc.reports.editorial_report import render_editorial_report_html
from bench_tc.reports.pages_builder import build_pages_site
from bench_tc.reports.share_pack import build_share_pack


# ---------------------------------------------------------------------------
# Case 1: Single P04 passes -> show 1 task result, forbid full-suite claim
# ---------------------------------------------------------------------------
def test_reg01_single_p04_no_full_suite_claim(tmp_path: pathlib.Path) -> None:
    rows = [{
        "task_id": "p04_json_01",
        "pillar": "p04",
        "pass_at_1": 1.0,
        "execution_status": ExecutionStatus.OK.value,
        "grade_status": GradeStatus.VALID.value,
        "ttft_s": 0.25,
        "decode_tps": 80.0,
        "peak_footprint_gb": 16.0,
        "estimated_cost_usd": 0.0,
    }]
    summ = w6.compute_all_indices(rows)
    assert summ["scored_tasks"] == 1
    assert summ["coverage"]["pillars_scored_16"] == 1
    assert summ["coverage"]["complete_for_composite"] is False

    run_dir = tmp_path / "single_p04"
    run_dir.mkdir()
    doc = {"run_id": "single_p04", "version": w1.BENCH_TC_VERSION, "seed": 42, "models": [{"model": "demo-local", "backend": "omlx", "summary": summ, "tasks": rows}]}
    res_p = run_dir / "results.json"
    res_p.write_text(json.dumps(doc), encoding="utf-8")

    build_share_pack(res_p, out_dir=run_dir / "share")
    tweet = (run_dir / "share" / "x_post.txt").read_text(encoding="utf-8")
    thread = (run_dir / "share" / "x_thread.txt").read_text(encoding="utf-8")
    assert "16 pillars" not in tweet and "16 pillars" not in thread
    assert "267" not in tweet
    assert "1/16" in tweet or "1 pillar" in tweet

    html = render_editorial_report_html("single_p04", doc["models"], {"chip": "Local", "ram_gb": 64})
    assert "1/16 pillars" in html


# ---------------------------------------------------------------------------
# Case 2: Resume with seed 42 -> 99 OR different model revision rejected
# ---------------------------------------------------------------------------
def test_reg02_resume_seed_or_model_revision_rejected() -> None:
    base_kw: Dict[str, Any] = dict(
        run_id="r1",
        models=["model-x"],
        base_url="http://127.0.0.1:8000/v1",
        backend_name="omlx",
        profile="standard",
        pillars=["p01", "p02"],
        language="all",
        seed=42,
        seed_label="42",
        samples=1,
        temperature=0.0,
        max_tokens_override=None,
        tool_mode="native",
        chaos_profile=None,
        offload_mode="shared",
        budget_seconds=None,
        max_usd=None,
        strict_budget=False,
        adaptive=False,
        with_v5_extensions=False,
        with_v6_expansion=False,
        planned_task_ids=["p01_lcb_01", "p02_aime_01"],
        task_manifest_hash="abc123",
        model_revisions={"model-x": "rev-abc123"},
    )
    m42 = build_run_manifest(**base_kw)
    m99 = build_run_manifest(**{**base_kw, "seed": 99, "seed_label": "99"})
    ok_seed, reasons_seed = check_resume_compatibility(m42, m99)
    assert ok_seed is False
    assert any("seed" in r.lower() for r in reasons_seed)

    m_rev2 = build_run_manifest(**{**base_kw, "model_revisions": {"model-x": "rev-def999"}})
    ok_rev, reasons_rev = check_resume_compatibility(m42, m_rev2)
    assert ok_rev is False
    assert any("revision" in r.lower() for r in reasons_rev)


# ---------------------------------------------------------------------------
# Case 3: 14 HTTP 507 infra errors -> never 0.0, selective repair preserves valid
# ---------------------------------------------------------------------------
def test_reg03_14_http_507_infra_errors_and_selective_repair() -> None:
    rows: List[Dict[str, Any]] = []
    # 10 valid passing tasks
    for i in range(10):
        rows.append({
            "task_id": f"p01_ok_{i:02d}",
            "pillar": "p01",
            "pass_at_1": 1.0,
            "execution_status": ExecutionStatus.OK.value,
            "grade_status": GradeStatus.VALID.value,
            "failure_reason": "none",
            "attempts": [{"attempt": 1, "status": "ok"}],
        })
    # 14 HTTP 507 infra errors (NEVER scored as 0.0!)
    for i in range(14):
        rows.append({
            "task_id": f"p01_err507_{i:02d}",
            "pillar": "p01",
            "pass_at_1": None,
            "execution_status": ExecutionStatus.INFRA_ERROR.value,
            "grade_status": GradeStatus.PENDING.value,
            "failure_reason": "server_error",
            "details": "HTTP 507 Insufficient Storage",
            "attempts": [{"attempt": 1, "status": "infra_error", "error": "HTTP 507"}],
        })

    summ_before = w6.compute_all_indices(rows)
    assert summ_before["scored_tasks"] == 10
    assert summ_before["infra_error_tasks"] == 14
    assert summ_before["pillar_scores"]["p01"] == 100.0  # 14 infra errors NOT counted as 0!

    # Selective repair: retry ONLY infra_error/pending rows, preserve all 10 valid rows untouched & append attempt history
    repaired_rows = []
    for r in rows:
        if r["execution_status"] == ExecutionStatus.INFRA_ERROR.value:
            nr = dict(r)
            nr["attempts"] = list(r["attempts"]) + [{"attempt": 2, "status": "ok"}]
            nr["execution_status"] = ExecutionStatus.OK.value
            nr["grade_status"] = GradeStatus.VALID.value
            nr["pass_at_1"] = 1.0
            nr["failure_reason"] = "none"
            repaired_rows.append(nr)
        else:
            repaired_rows.append(r)

    summ_after = w6.compute_all_indices(repaired_rows)
    assert summ_after["scored_tasks"] == 24
    assert summ_after["infra_error_tasks"] == 0
    assert all(len(r["attempts"]) == 1 for r in repaired_rows if r["task_id"].startswith("p01_ok_"))
    assert all(len(r["attempts"]) == 2 for r in repaired_rows if r["task_id"].startswith("p01_err507_"))


# ---------------------------------------------------------------------------
# Case 4: 10 pairs 0/10 -> 10/10 positive delta + exact antisymmetry on A<->B
# ---------------------------------------------------------------------------
def test_reg04_ten_pairs_0_to_10_positive_delta_and_antisymmetry() -> None:
    tasks_a = [{"task_id": f"p01_t{i:02d}", "pillar": "p01", "pass_at_1": 0.0, "execution_status": "ok", "grade_status": "valid"} for i in range(10)]
    tasks_b = [{"task_id": f"p01_t{i:02d}", "pillar": "p01", "pass_at_1": 1.0, "execution_status": "ok", "grade_status": "valid"} for i in range(10)]
    ma = {"model": "baseline-A", "tasks": tasks_a, "summary": w6.compute_all_indices(tasks_a)}
    mb = {"model": "candidate-B", "tasks": tasks_b, "summary": w6.compute_all_indices(tasks_b)}

    c_ab = compare_models(ma, mb, resamples=4000, seed=42, use_cache=False)
    c_ba = compare_models(mb, ma, resamples=4000, seed=42, use_cache=False)

    assert c_ab.delta == 100.0
    assert c_ab.ci_95 is not None and c_ab.ci_95[0] > 0 and c_ab.ci_95[1] > 0
    assert c_ab.verdict_code == VerdictCode.B_SUPERIOR and c_ab.winner == "candidate-B"

    assert c_ba.delta == -100.0
    assert c_ba.ci_95 is not None and c_ba.ci_95 == [-c_ab.ci_95[1], -c_ab.ci_95[0]]
    assert c_ba.verdict_code == VerdictCode.A_SUPERIOR and c_ba.winner == "candidate-B"


# ---------------------------------------------------------------------------
# Case 5: Multi-sample 0 -> 2/3 preserves exact proportion across exports
# ---------------------------------------------------------------------------
def test_reg05_multisample_0_to_2_of_3_preserves_proportions(tmp_path: pathlib.Path) -> None:
    ta = [{"task_id": "p01_ms_01", "pillar": "p01", "pass_at_1": 0.0, "execution_status": "ok", "grade_status": "valid"}]
    tb = [{"task_id": "p01_ms_01", "pillar": "p01", "pass_at_1": round(2.0 / 3.0, 4), "execution_status": "ok", "grade_status": "valid"}]
    ma = {"model": "mA", "tasks": ta, "summary": w6.compute_all_indices(ta)}
    mb = {"model": "mB", "tasks": tb, "summary": w6.compute_all_indices(tb)}

    cmp = compare_models(ma, mb, resamples=2000, seed=42, use_cache=False)
    assert abs((cmp.delta or 0.0) - 66.67) < 0.05
    assert cmp.mcnemar["applicable"] is False
    assert cmp.mcnemar["method"] == "multi_sample_proportion_only"
    assert abs(cmp.disagreements["b_wins"][0]["pass_b"] - 0.6667) < 1e-4

    pa = tmp_path / "a.json"
    pb = tmp_path / "b.json"
    pa.write_text(json.dumps({"run_id": "a", "models": [ma]}), encoding="utf-8")
    pb.write_text(json.dumps({"run_id": "b", "models": [mb]}), encoding="utf-8")
    dr = diff_runs(pa, pb)
    assert abs(float(dr["comparison"]["delta"]) - 66.67) < 0.05


# ---------------------------------------------------------------------------
# Case 6: Missing P06 depth & shuffled rows -> no invented depths, order-invariant
# ---------------------------------------------------------------------------
def test_reg06_p06_missing_depth_and_shuffled_rows_order_invariant() -> None:
    rows = [
        {"task_id": "p06_a", "pillar": "p06", "pass_at_1": 1.0, "target_tokens": 4096, "needle_depth_pct": 25.0},
        {"task_id": "p06_b", "pillar": "p06", "pass_at_1": 0.0, "target_tokens": 16384, "needle_depth_pct": 75.0},
        {"task_id": "p06_missing_meta", "pillar": "p06", "pass_at_1": 1.0},  # NO depth, NO target_tokens!
    ]
    e1 = build_ecl_analysis(rows)
    e2 = build_ecl_analysis(list(reversed(rows)))
    assert e1 == e2
    assert e1["unknown_context_tasks"] == 1
    assert 8192 not in e1["contexts"]
    assert e1["depths"] == [25, 75]


# ---------------------------------------------------------------------------
# Case 7: Design2Code plain text / broken layout rejected; real HTML graded
# ---------------------------------------------------------------------------
def test_reg07_design2code_text_only_rejected_and_real_html_graded() -> None:
    import dataclasses
    from bench_tc.core.design2code_renderer import find_headless_browser

    task = next(x for x in w6.build_p15_multimodal(42) if x.id == "p15_design2code_01")
    # 1. Removing image changes task_hash() identity!
    no_img = dataclasses.replace(task, budgets={**task.budgets, "content_parts": []})
    assert task.task_hash() != no_img.task_hash()

    if find_headless_browser() is None:
        pytest.skip("Headless Chromium not available on this host")

    # 2. Plain text / keyword stuffing without proper rendered layout MUST FAIL!
    req_txt = " ".join(task.grader["params"]["required_text"])
    plain_out = w1.GraderRegistry.grade({"content": f"<html><body>dark blue card {req_txt}</body></html>"}, task.grader)
    assert plain_out.passed is False

    # 3. Real oracle HTML PASSES real isolated headless Chromium render!
    good_out = w1.GraderRegistry.grade(task.oracle, task.grader)
    assert good_out.passed is True and good_out.submetrics.get("renderer_available") is True


# ---------------------------------------------------------------------------
# Case 8: Synthetic $0.75/call with $0.50 cap -> 0 calls; uncapped 3x10=30 tokens
# ---------------------------------------------------------------------------
def test_reg08_budget_cap_050_vs_075_and_uncapped_3x10_tokens() -> None:
    calls_made = 0

    def _handler(_body: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal calls_made
        calls_made += 1
        return {
            "content": '{"ans": 42}',
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    with w1.MockOpenAIServer(_handler) as srv:
        client = w1.OpenAICompatClient(srv.base_url, "")
        cap = w1.CapabilityProfile(
            model="synth-pricey",
            backend="mock",
            max_context=32768,
            streaming=True,
            tools=True,
            json_schema=True,
            reasoning=False,
            vision=False,
            multi_image=False,
            audio=False,
            host_tools={},
        )
        task = w1.TaskSpec(
            id="p04_budget_test",
            pillar="p04",
            title="Budget Test",
            family_aliases=[],
            version="2.0.0",
            difficulty="sanity",
            capabilities_required=[],
            system="",
            prompt="Return JSON",
            seed=42,
            grader={"type": "json_exact", "params": {"expected": {"ans": 42}}},
            oracle={"content": '{"ans": 42}'},
            negative_controls=[],
            budgets={"max_tokens": 1000, "max_turns": 1, "wall_s": 30},
        )
        # 1. Capped at $0.50 while 1 call upper bound is $0.75 -> ZERO HTTP calls made!
        ledger = BudgetLedger(max_usd=0.50, strict_budget=True, per_call_reserve_override=0.75)
        row_cap = w6._eval_single_turn_task(client, "synth-pricey", task, cap, samples=3, temperature=0.0, budget_ledger=ledger)
        assert calls_made == 0
        assert row_cap["execution_status"] == ExecutionStatus.SKIPPED.value
        assert row_cap["failure_reason"] == w1.FailureReason.BUDGET_EXHAUSTED.value

        # 2. Separate uncapped run with samples=3 -> exact 3 x 10 = 30 prompt tokens!
        row_uncap = w6._eval_single_turn_task(client, "synth-pricey", task, cap, samples=3, temperature=0.0, budget_ledger=None)
        assert calls_made == 3
        assert row_uncap["prompt_tokens"] == 30
        assert row_uncap["pass_at_1"] == 1.0


# ---------------------------------------------------------------------------
# Case 9: Two concurrent runs + 1 pending -> exact run_dir export/notify, 0 uploads
# ---------------------------------------------------------------------------
def test_reg09_concurrent_runs_exact_run_dir_no_wrong_run_or_upload(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    run_a = tmp_path / "runs" / "run_A"
    run_b = tmp_path / "runs" / "run_B"
    run_pending = tmp_path / "runs" / "run_PENDING"
    for d in (run_a, run_b, run_pending):
        d.mkdir(parents=True)

    rows_a = [{"task_id": "p01_t1", "pillar": "p01", "pass_at_1": 1.0, "execution_status": "ok", "grade_status": "valid"}]
    rows_b = [{"task_id": "p01_t1", "pillar": "p01", "pass_at_1": 0.0, "execution_status": "ok", "grade_status": "valid"}]
    (run_a / "results.json").write_text(json.dumps({"run_id": "run_A", "models": [{"model": "model-A", "backend": "omlx", "summary": w6.compute_all_indices(rows_a), "tasks": rows_a}]}), encoding="utf-8")
    (run_b / "results.json").write_text(json.dumps({"run_id": "run_B", "models": [{"model": "model-B", "backend": "omlx", "summary": w6.compute_all_indices(rows_b), "tasks": rows_b}]}), encoding="utf-8")
    (run_pending / "checkpoint.jsonl").write_text('{"model":"model-P"}\n', encoding="utf-8")

    # Export Obsidian note explicitly targeting run_A -> MUST read run_A, never run_B or run_PENDING
    note_a = export_obsidian_vault_note(run_a, tmp_path / "vault")
    txt_a = note_a.read_text(encoding="utf-8")
    assert "run_A" in txt_a and "model-A" in txt_a and "model-B" not in txt_a

    # Notify dry-run targeting run_A -> payload contains run_A and makes ZERO network uploads!
    sent_urls: List[str] = []
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=10: sent_urls.append(str(req)))
    out = preview_notification("discord:https://example.invalid/hook", "Run done", "Composite 100.0", run_id="run_A")
    assert out["run_id"] == "run_A" and out["dry_run"] is True
    assert send_notification("discord:https://example.invalid/hook", "Run done", "Composite 100.0", run_id="run_A", dry_run=True) is True
    assert sent_urls == []


# ---------------------------------------------------------------------------
# Case 10: Empty local discovery + OPENAI_API_KEY set -> ZERO cloud calls by default
# ---------------------------------------------------------------------------
def test_reg10_empty_discovery_with_cloud_key_zero_cloud_calls(monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-never-use-by-default")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-use-by-default")
    monkeypatch.setattr(w1, "discover_live_models", lambda **kwargs: [])
    plan = build_auto_plan(include_cloud=False)
    assert plan["local_only"] is True
    assert plan["selected_models"] == []


# ---------------------------------------------------------------------------
# Case 11: Clean offline demo without owner files (run -> report -> share -> bundle -> verify)
# ---------------------------------------------------------------------------
def test_reg11_clean_offline_demo_without_owner_files(tmp_path: pathlib.Path) -> None:
    run_dir = tmp_path / "clean_demo"
    run_dir.mkdir()
    tasks = [
        {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "execution_status": "ok", "grade_status": "valid", "ttft_s": 0.2, "decode_tps": 90.0, "peak_footprint_gb": 12.0, "estimated_cost_usd": 0.0},
        {"task_id": "p04_json_01", "pillar": "p04", "pass_at_1": 1.0, "execution_status": "ok", "grade_status": "valid", "ttft_s": 0.2, "decode_tps": 90.0, "peak_footprint_gb": 12.0, "estimated_cost_usd": 0.0},
    ]
    m_reps = [{"model": "offline-demo-model", "backend": "omlx", "summary": w6.compute_all_indices(tasks), "tasks": tasks}]
    doc = {"run_id": "clean_demo", "schema_version": "2.0.0", "protocol_version": "2.0.0", "version": w1.BENCH_TC_VERSION, "seed": 42, "hardware": {"chip": "Generic CPU", "ram_gb": 32}, "models": m_reps}
    (run_dir / "results.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    (run_dir / "traces.jsonl").write_text('{"secret_private_prompt": "do not publish"}\n', encoding="utf-8")

    _, html = w6.render_reports("clean_demo", run_dir, m_reps, doc["hardware"])
    assert (run_dir / "report.html").exists() and "#fcfcf8" in html
    build_share_pack(run_dir, out_dir=run_dir / "share_pack")
    assert (run_dir / "share_pack" / "x_post.txt").exists()

    import tarfile

    pub_bundle = tmp_path / "clean_demo_public.tar.gz"
    create_bundle(run_dir, pub_bundle, public=True)
    v = verify_bundle(pub_bundle)
    assert v["valid"] is True and v["file_integrity"] is True and v["bundle_visibility"] == "public_allowlist"
    with tarfile.open(pub_bundle, "r:gz") as tf:
        names = tf.getnames()
    assert not any("traces.jsonl" in nm for nm in names)


# ---------------------------------------------------------------------------
# Case 12: Legacy vs new scoring protocol separated, no retroactive overwrite
# ---------------------------------------------------------------------------
def test_reg12_legacy_vs_new_protocol_separation(tmp_path: pathlib.Path) -> None:
    legacy_tasks = [{"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0}]
    new_tasks = [{"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "execution_status": "ok", "grade_status": "valid"}]
    legacy_doc = {"run_id": "leg_v5", "version": "5.0.0", "seed": 42, "models": [{"model": "legacy-m", "backend": "omlx", "summary": w6.compute_all_indices(legacy_tasks), "tasks": legacy_tasks}]}
    new_doc = {"run_id": "new_v6", "schema_version": "2.0.0", "protocol_version": "2.0.0", "version": w1.BENCH_TC_VERSION, "seed": 42, "models": [{"model": "new-m", "backend": "omlx", "summary": w6.compute_all_indices(new_tasks), "tasks": new_tasks}]}

    # Non-destructive legacy normalization
    leg_orig_json = json.dumps(legacy_doc)
    norm_leg, warns = normalize_legacy_run(legacy_doc)
    assert json.dumps(legacy_doc) == leg_orig_json  # original untouched!
    assert norm_leg["legacy_compat"] is True and len(warns) >= 1

    # Comparing incompatible protocols -> INCOMPATIBLE verdict (no winner!)
    cmp = compare_models(
        legacy_doc["models"][0],
        new_doc["models"][0],
        run_meta_a={"protocol_version": "5.0.0", "seed": 42},
        run_meta_b={"protocol_version": "2.0.0", "seed": 42},
        use_cache=False,
    )
    assert cmp.verdict_code == VerdictCode.INCOMPATIBLE
    assert cmp.winner is None

    # Public Pages separates Legacy Archive from Current Protocol
    bdir = tmp_path / "baselines"
    bdir.mkdir()
    (bdir / "leg.json").write_text(json.dumps(legacy_doc), encoding="utf-8")
    (bdir / "new.json").write_text(json.dumps(new_doc), encoding="utf-8")
    build_pages_site(bdir, tmp_path / "site")
    html = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "Legacy Protocol Archive" in html and "new-m" in html and "legacy-m" in html
