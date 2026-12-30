"""
bench-tc Regression Gate (`bench-tc diff`) & Overthinking Analytics (ID-02, v2).

Built on the unified `bench_tc.core.comparison.compare_models()` engine:
  - Strict `delta = B - A` direction across Composite, Simple Accuracy, per-pillar
    deltas, telemetry deltas, and 95% confidence intervals (antisymmetric on A/B swap).
  - Preserves continuous multi-sample proportions (e.g. 0 -> 0.66) without binary collapse.
  - Rejects incompatible or zero-overlap runs in CI (`--fail-on-drop`).
  - Reproducible thinking-budget sweeps (e.g. 2K / 4K / 8K) measuring extra correct answers
    per +1,000 tokens and per minute, strictly separated from canonical pass@1.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

from bench_tc.agents.chaos import compute_chaos_resilience_index
from bench_tc.core.comparison import compare_models


def _load_model_entry(path: pathlib.Path, model_filter: Optional[str] = None) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "results.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    models = data.get("models") or []
    if not models:
        raise ValueError(f"No models found in {p}")
    chosen = models[0]
    if model_filter:
        hits = [m for m in models if model_filter.lower() in str(m.get("model", "")).lower()]
        if not hits:
            raise ValueError(f"Model '{model_filter}' not found in {p}")
        chosen = hits[0]
    meta = {
        "run_id": str(data.get("run_id") or p.parent.name),
        "version": data.get("version"),
        "protocol_version": data.get("protocol_version") or data.get("version"),
        "seed": data.get("seed"),
        "grader_version": data.get("grader_version"),
    }
    return meta["run_id"], chosen, meta


def analyze_overthinking(task_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute wasted thinking tokens, thinking-to-answer ratio & accuracy-per-1K-thinking curve (ID-02)."""
    scored = [t for t in task_rows if t.get("pass_at_1") is not None]
    total_think = 0
    total_ans = 0
    wasted_think = 0
    passed_n = 0
    trunc_n = 0
    buckets_def = [
        ("0-250", 0, 250),
        ("251-1000", 251, 1000),
        ("1001-3000", 1001, 3000),
        ("3001+", 3001, 10**9),
    ]
    b_rows: Dict[str, List[float]] = {lbl: [] for lbl, _, _ in buckets_def}

    for t in scored:
        pass_rate = float(t["pass_at_1"])
        ok = pass_rate >= 1.0 - 1e-9
        th = int(t.get("thinking_tokens_est") or 0)
        ans = int(t.get("answer_tokens_est") or max(0, int(t.get("completion_tokens") or 0) - th))
        total_think += th
        total_ans += ans
        if ok:
            passed_n += 1
        else:
            wasted_think += th
        if str(t.get("failure_reason", "")).lower() == "truncated_thinking" or int(t.get("truncated_thinking_turns") or 0) > 0:
            trunc_n += 1
        for lbl, lo, hi in buckets_def:
            if lo <= th <= hi:
                b_rows[lbl].append(pass_rate)
                break

    acc_pct = (100.0 * sum(float(t["pass_at_1"]) for t in scored) / len(scored)) if scored else 0.0
    ratio = round(total_think / max(total_ans, 1), 3)
    acc_per_1k = round(acc_pct / max(total_think / 1000.0, 0.001), 3) if total_think > 0 else round(acc_pct, 3)
    buckets_out = [
        {
            "bucket": lbl,
            "n_tasks": len(vals),
            "pass_rate_pct": round(100.0 * sum(vals) / len(vals), 2) if vals else None,
        }
        for lbl, vals in b_rows.items()
        if vals
    ]
    return {
        "scored_tasks": len(scored),
        "passed_tasks": passed_n,
        "thinking_tokens_total": total_think,
        "answer_tokens_total": total_ans,
        "wasted_thinking_tokens": wasted_think,
        "wasted_thinking_pct": round(100.0 * wasted_think / max(total_think, 1), 2),
        "thinking_to_answer_ratio": ratio,
        "accuracy_per_1k_thinking_tokens": acc_per_1k,
        "truncation_rate_pct": round(100.0 * trunc_n / max(len(scored), 1), 2),
        "thinking_buckets": buckets_out,
    }


def diff_runs(
    run_a: pathlib.Path,
    run_b: pathlib.Path,
    *,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    delta_threshold: float = 1.0,
    resamples: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compare baseline run_a (A) against candidate run_b (B) in strict `B - A` direction.
    Delegates all scoring, bootstrap CIs, McNemar, and verdicts to `compare_models`.
    """
    rid_a, ma, meta_a = _load_model_entry(run_a, model_a)
    rid_b, mb, meta_b = _load_model_entry(run_b, model_b)

    tasks_a = ma.get("tasks") or []
    tasks_b = mb.get("tasks") or []
    cmp = compare_models(
        ma,
        mb,
        run_meta_a=meta_a,
        run_meta_b=meta_b,
        delta_threshold=delta_threshold,
        resamples=resamples,
        seed=seed,
    )

    regressions = [
        {
            "task_id": d["task_id"],
            "pillar": d["pillar"],
            "pass_a": d["pass_a"],
            "pass_b": d["pass_b"],
            "delta": d["delta"],
            "reason_b": d["reason_b"],
            "details_b": d["details_b"],
        }
        for d in cmp.disagreements["a_wins"]
    ]
    improvements = [
        {
            "task_id": d["task_id"],
            "pillar": d["pillar"],
            "pass_a": d["pass_a"],
            "pass_b": d["pass_b"],
            "delta": d["delta"],
            "reason_a": d["reason_a"],
        }
        for d in cmp.disagreements["b_wins"]
    ]

    # Paired clean vs chaos resilience on matched common tasks using consistent ratio & pct
    map_a = {t["task_id"]: t for t in tasks_a if t.get("pass_at_1") is not None}
    map_b = {t["task_id"]: t for t in tasks_b if t.get("pass_at_1") is not None}
    chaos_rows_b = [t for t in tasks_b if t.get("chaos_profile") or int(t.get("chaos_faults_injected") or 0) > 0]
    chaos_resilience: Optional[Dict[str, Any]] = None
    if chaos_rows_b:
        paired_chaos_ids = [t["task_id"] for t in chaos_rows_b if t["task_id"] in map_a and t["task_id"] in map_b]
        if paired_chaos_ids:
            clean_paired = 100.0 * sum(float(map_a[k]["pass_at_1"]) for k in paired_chaos_ids) / len(paired_chaos_ids)
            chaos_paired = 100.0 * sum(float(map_b[k]["pass_at_1"]) for k in paired_chaos_ids) / len(paired_chaos_ids)
        else:
            clean_paired = cmp.score_a or 0.0
            chaos_paired = cmp.score_b or 0.0
        res_ratio = compute_chaos_resilience_index(clean_paired, chaos_paired)
        faults_tot = sum(int(t.get("chaos_faults_injected") or 0) for t in chaos_rows_b)
        inj_rows = [t for t in chaos_rows_b if t.get("transient_error_injected") or int(t.get("chaos_faults_injected") or 0) > 0]
        rec_rows = [t for t in inj_rows if t.get("recovered_from_transient_error")]
        chaos_resilience = {
            "chaos_profile": next((str(t["chaos_profile"]) for t in chaos_rows_b if t.get("chaos_profile")), "active"),
            "paired_tasks": len(paired_chaos_ids),
            "clean_paired_pct": round(clean_paired, 2),
            "chaos_paired_pct": round(chaos_paired, 2),
            "resilience_ratio": res_ratio,
            "resilience_index_pct": round(res_ratio * 100.0, 2) if clean_paired > 1e-9 else None,
            "faults_injected_total": faults_tot,
            "fault_injected_tasks": len(inj_rows),
            "recovery_rate_pct": round(100.0 * len(rec_rows) / max(len(inj_rows), 1), 2) if inj_rows else None,
        }

    # Prefer full model summary composites when common overlap is 0 so callers still see baseline/candidate scores
    sa_idx = ((ma.get("summary") or {}).get("indices") or {}).get("composite")
    sb_idx = ((mb.get("summary") or {}).get("indices") or {}).get("composite")
    comp_a = cmp.score_a if cmp.score_a is not None else (float(sa_idx) if isinstance(sa_idx, (int, float)) else None)
    comp_b = cmp.score_b if cmp.score_b is not None else (float(sb_idx) if isinstance(sb_idx, (int, float)) else None)
    delta_comp = cmp.delta if cmp.delta is not None else (round(comp_b - comp_a, 2) if (comp_a is not None and comp_b is not None) else None)

    return {
        "direction": "B - A",
        "metric": cmp.metric_name,
        "run_a": rid_a,
        "run_b": rid_b,
        "model_a": cmp.model_a,
        "model_b": cmp.model_b,
        "protocol_compatible": cmp.protocol_compatible,
        "incompatibility_reasons": cmp.incompatibility_reasons,
        "verdict_code": cmp.verdict_code.value,
        "winner": cmp.winner,
        "verdict_en": cmp.verdict_en,
        "verdict_el": cmp.verdict_el,
        "reason_en": cmp.reason_en,
        "reason_el": cmp.reason_el,
        "common_tasks": cmp.coverage["common_tasks"],
        "weighted_rows": cmp.coverage["weighted_rows"],
        "base_tasks": cmp.coverage["base_tasks"],
        "composite_a": comp_a,
        "composite_b": comp_b,
        "delta_composite": delta_comp,
        "unrounded_delta_composite": cmp.unrounded_delta,
        "ci_95_diff": cmp.ci_95 if cmp.ci_95 is not None else [0.0, 0.0],
        "simple_accuracy_a": cmp.simple_accuracy_a,
        "simple_accuracy_b": cmp.simple_accuracy_b,
        "simple_accuracy_delta_pp": cmp.simple_accuracy_delta_pp,
        "simple_accuracy_ci_95_pp": cmp.simple_accuracy_ci_95_pp,
        "mcnemar_p": cmp.mcnemar.get("p_value") if cmp.mcnemar.get("applicable") else None,
        "mcnemar_applicable": bool(cmp.mcnemar.get("applicable")),
        "mcnemar_method": cmp.mcnemar.get("method"),
        "significant_05": bool(cmp.mcnemar.get("significant_05")),
        "regressions": regressions,
        "improvements": improvements,
        "unchanged_pass": cmp.coverage["unchanged_pass"],
        "unchanged_fail": cmp.coverage["unchanged_fail"],
        "pillar_deltas": cmp.pillar_deltas,
        "p17_comparison": cmp.p17_comparison,
        "telemetry_deltas": cmp.telemetry_deltas,
        "overthinking_a": analyze_overthinking(tasks_a),
        "overthinking_b": analyze_overthinking(tasks_b),
        "chaos_resilience": chaos_resilience,
        "comparison": cmp.to_dict(),
    }


def render_diff_markdown(rep: Dict[str, Any]) -> str:
    ca_s = f"{rep['composite_a']:.2f}" if isinstance(rep.get("composite_a"), (int, float)) else "N/A"
    cb_s = f"{rep['composite_b']:.2f}" if isinstance(rep.get("composite_b"), (int, float)) else "N/A"
    dc_s = f"{rep['delta_composite']:+.2f} pts" if isinstance(rep.get("delta_composite"), (int, float)) else "N/A"
    ci_s = str(rep.get("ci_95_diff")) if rep.get("ci_95_diff") is not None else "N/A"
    mc_s = f"McNemar ({rep.get('mcnemar_method')}) `p={rep['mcnemar_p']}`" if rep.get("mcnemar_applicable") else "McNemar N/A (non-binary or empty)"

    lines = [
        f"# bench-tc Regression Diff (`B − A`): `{rep['model_a']}` → `{rep['model_b']}`",
        "",
        f"- **Decision:** **{rep['verdict_en']}** (`{rep['verdict_code']}`) — {rep['reason_en']}",
        f"- **Baseline (A):** `{rep['run_a']}` (`{rep['model_a']}`) — Composite **{ca_s}**",
        f"- **Candidate (B):** `{rep['run_b']}` (`{rep['model_b']}`) — Composite **{cb_s}**",
        f"- **Composite Delta (B − A):** **{dc_s}** · Paired Stratified 95% CI `{ci_s}` · {mc_s}",
        f"- **Coverage:** `{rep['common_tasks']} common` ({rep.get('weighted_rows', 0)} weighted rows across {rep.get('base_tasks', 0)} base tasks) · Regressions **{len(rep['regressions'])}** · Improvements **{len(rep['improvements'])}** · Unchanged Pass `{rep['unchanged_pass']}` · Unchanged Fail `{rep['unchanged_fail']}`",
        "",
        "## Per-Pillar Delta (`B − A`)",
        "| Pillar | Baseline A | Candidate B | Delta (B − A) | Pairs |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for pid, dv in rep["pillar_deltas"].items():
        lines.append(f"| `{pid.upper()}` | {dv['a']:.2f} | {dv['b']:.2f} | {dv['delta']:+.2f} | {dv.get('n_pairs', '—')} |")

    if rep["regressions"]:
        lines += ["", "## Regressions (`A > B`)", "| Task | Pillar | A -> B | Reason (B) | Details |", "| --- | --- | --- | --- | --- |"]
        for r in rep["regressions"][:40]:
            lines.append(f"| `{r['task_id']}` | `{r['pillar'].upper()}` | {r.get('pass_a', 1):.2f} -> {r.get('pass_b', 0):.2f} | `{r['reason_b']}` | {r['details_b'].replace('|', '/')} |")

    if rep["improvements"]:
        lines += ["", "## Improvements (`B > A`)", "| Task | Pillar | A -> B | Previous Failure |", "| --- | --- | --- | --- |"]
        for r in rep["improvements"][:40]:
            lines.append(f"| `{r['task_id']}` | `{r['pillar'].upper()}` | {r.get('pass_a', 0):.2f} -> {r.get('pass_b', 1):.2f} | `{r['reason_a']}` |")

    ot_a, ot_b = rep["overthinking_a"], rep["overthinking_b"]
    lines += [
        "",
        "## Overthinking & Compute Efficiency",
        "| Metric | Baseline A | Candidate B |",
        "| --- | ---: | ---: |",
        f"| Wasted Thinking Tokens (Failed Tasks) | {ot_a['wasted_thinking_tokens']} ({ot_a['wasted_thinking_pct']}%) | {ot_b['wasted_thinking_tokens']} ({ot_b['wasted_thinking_pct']}%) |",
        f"| Thinking-to-Answer Token Ratio | {ot_a['thinking_to_answer_ratio']}x | {ot_b['thinking_to_answer_ratio']}x |",
        f"| Accuracy per 1K Thinking Tokens | {ot_a['accuracy_per_1k_thinking_tokens']} | {ot_b['accuracy_per_1k_thinking_tokens']} |",
        f"| Thinking Truncation Rate | {ot_a['truncation_rate_pct']}% | {ot_b['truncation_rate_pct']}% |",
    ]
    cr = rep.get("chaos_resilience")
    if cr:
        lines += [
            "",
            "## Chaos Resilience Index (Paired Clean vs Chaos)",
            f"- **Chaos Profile:** `{cr['chaos_profile']}` ({cr['paired_tasks']} paired tasks)",
            f"- **Resilience Index (B / A):** `{cr['resilience_index_pct']}%` (ratio `{cr['resilience_ratio']}`)",
            f"- **Total Faults Injected:** `{cr['faults_injected_total']}` · **Tool Recovery Rate:** `{cr['recovery_rate_pct']}%`",
        ]
    return "\n".join(lines) + "\n"


def compute_thinking_budget_gains(sweep_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Compute marginal gain of increasing thinking budget (e.g. 2048 -> 4096 -> 8192):
      - extra correct answers vs baseline budget
      - extra correct answers per +1,000 additional completion tokens
      - extra correct answers per additional wall minute
    Diagnostic only — NEVER overwrites canonical pass@1!
    """
    if not sweep_rows:
        return []
    ordered = sorted(sweep_rows, key=lambda r: int(r["max_tokens"]))
    out: List[Dict[str, Any]] = []
    prev: Optional[Dict[str, Any]] = None
    for row in ordered:
        ot = row.get("overthinking") or {}
        solved = float(row.get("solved_tasks", ot.get("passed_tasks", 0)))
        tot_tok = int(row.get("total_completion_tokens", (ot.get("thinking_tokens_total", 0) + ot.get("answer_tokens_total", 0))))
        wall_s = float(row.get("total_wall_s", 0.0))
        entry = dict(row)
        entry["diagnostic_only"] = True
        if prev is None:
            entry["delta_solved"] = 0.0
            entry["extra_solved_per_1k_tokens"] = None
            entry["extra_solved_per_min"] = None
        else:
            d_solved = round(solved - prev["solved"], 4)
            d_tok = tot_tok - prev["tokens"]
            d_min = (wall_s - prev["wall_s"]) / 60.0
            entry["delta_solved"] = d_solved
            entry["extra_solved_per_1k_tokens"] = round(d_solved / (d_tok / 1000.0), 4) if d_tok > 0 else None
            entry["extra_solved_per_min"] = round(d_solved / d_min, 4) if d_min > 1e-6 else None
        out.append(entry)
        prev = {"solved": solved, "tokens": tot_tok, "wall_s": wall_s}
    return out


def render_thinking_sweep_markdown(model: str, sweep_rows: List[Dict[str, Any]]) -> str:
    """Render Accuracy vs Thinking Token Budget scaling table (`--sweep-max-tokens`, ID-02)."""
    enriched = compute_thinking_budget_gains(sweep_rows)
    lines = [
        f"# bench-tc Test-Time Compute Scaling Curve (Diagnostic) — `{model}`",
        "",
        "> Diagnostic repeat sweep only — does NOT replace canonical `pass@1`.",
        "",
        "| Max Tokens | Composite | Scored | Δ Solved | +Solved / 1K Extra Tok | +Solved / Extra Min | Wasted Thinking Tok | Truncation % |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in enriched:
        ot = r["overthinking"]
        comp_s = f"{r['composite']:.2f}" if isinstance(r.get("composite"), (int, float)) else "N/A"
        e_tok = f"{r['extra_solved_per_1k_tokens']:+.3f}" if r.get("extra_solved_per_1k_tokens") is not None else "—"
        e_min = f"{r['extra_solved_per_min']:+.3f}" if r.get("extra_solved_per_min") is not None else "—"
        lines.append(
            f"| {r['max_tokens']} | **{comp_s}** | {ot['scored_tasks']} | {r['delta_solved']:+.2f} | "
            f"{e_tok} | {e_min} | {ot['wasted_thinking_tokens']} ({ot['wasted_thinking_pct']}%) | {ot['truncation_rate_pct']}% |"
        )
    return "\n".join(lines) + "\n"


def run_thinking_sweep(
    *,
    models: List[str],
    budgets: List[int],
    pillars: List[str],
    profile: str,
    samples: int,
    seed: int,
    temperature: float,
    base_url: str,
    backend_name: str,
    out_dir: pathlib.Path,
    task_filter: Optional[List[str]] = None,
    concurrency: int = 0,
    tool_mode: str = "native",
) -> Dict[str, Any]:
    """Run reproducible Accuracy vs Thinking Compute scaling sweep across max_tokens budgets (e.g. 2048,4096,8192)."""
    from bench_tc import runner as w6

    out_dir.mkdir(parents=True, exist_ok=True)
    per_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}
    for tok_budget in budgets:
        b_dir = out_dir / f"max_tokens_{tok_budget}"
        w6.run_master_suite(
            models=models,
            pillars=pillars,
            profile=profile,
            samples=samples,
            seed=seed,
            temperature=temperature,
            base_url=base_url,
            backend_name=backend_name,
            run_dir=b_dir,
            desktop_report=None,
            task_filter=task_filter,
            max_tokens_override=int(tok_budget),
            concurrency=concurrency,
            tool_mode=tool_mode,
        )
        res_p = b_dir / "results.json"
        if res_p.exists():
            doc = json.loads(res_p.read_text(encoding="utf-8"))
            for mr in doc.get("models") or []:
                m_id = str(mr.get("model") or "")
                if m_id in per_model:
                    trows = mr.get("tasks") or []
                    ot = analyze_overthinking(trows)
                    tot_ctok = sum(int(t.get("completion_tokens") or 0) for t in trows if t.get("pass_at_1") is not None)
                    tot_wall = sum(float(t.get("wall_s") or 0.0) for t in trows if t.get("pass_at_1") is not None)
                    per_model[m_id].append({
                        "max_tokens": int(tok_budget),
                        "composite": (mr.get("summary") or {}).get("indices", {}).get("composite"),
                        "solved_tasks": sum(float(t["pass_at_1"]) for t in trows if t.get("pass_at_1") is not None),
                        "total_completion_tokens": tot_ctok,
                        "total_wall_s": round(tot_wall, 3),
                        "overthinking": ot,
                    })

    enriched_models = {m: compute_thinking_budget_gains(rows) for m, rows in per_model.items() if rows}
    md_parts = [render_thinking_sweep_markdown(m, rows) for m, rows in enriched_models.items()]
    md_path = out_dir / "thinking_sweep.md"
    json_path = out_dir / "thinking_sweep.json"
    md_path.write_text("\n".join(md_parts), encoding="utf-8")
    payload = {"diagnostic_only": True, "budgets": budgets, "models": enriched_models}
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[THINK-SWEEP] Wrote {md_path} and {json_path}")
    return payload


def cmd_diff(
    run_a: pathlib.Path,
    run_b: pathlib.Path,
    *,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    fail_on_drop: Optional[float] = None,
    out_path: Optional[pathlib.Path] = None,
) -> int:
    rep = diff_runs(run_a, run_b, model_a=model_a, model_b=model_b)
    md = render_diff_markdown(rep)
    ca_s = f"{rep['composite_a']:.2f}" if isinstance(rep.get("composite_a"), (int, float)) else "N/A"
    cb_s = f"{rep['composite_b']:.2f}" if isinstance(rep.get("composite_b"), (int, float)) else "N/A"
    dc_s = f"{rep['delta_composite']:+.2f}" if isinstance(rep.get("delta_composite"), (int, float)) else "N/A"
    print(
        f"\n[DIFF] {rep['model_a']} ({ca_s}) -> {rep['model_b']} ({cb_s}) | B-A={dc_s} | CI95={rep['ci_95_diff']} "
        f"| verdict={rep['verdict_code']} | McNemar p={rep['mcnemar_p']} | regressions={len(rep['regressions'])} improvements={len(rep['improvements'])}"
    )
    ot_a, ot_b = rep["overthinking_a"], rep["overthinking_b"]
    print(
        f"[OVERTHINK] A: wasted={ot_a['wasted_thinking_tokens']} ({ot_a['wasted_thinking_pct']}%) ratio={ot_a['thinking_to_answer_ratio']}x "
        f"| B: wasted={ot_b['wasted_thinking_tokens']} ({ot_b['wasted_thinking_pct']}%) ratio={ot_b['thinking_to_answer_ratio']}x"
    )
    if rep.get("chaos_resilience"):
        cr = rep["chaos_resilience"]
        print(f"[CHAOS-RESILIENCE] profile={cr['chaos_profile']} index={cr['resilience_index_pct']}% faults={cr['faults_injected_total']} recovery={cr['recovery_rate_pct']}%")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"[DIFF] wrote {out_path}")
    if fail_on_drop is not None:
        if not rep["protocol_compatible"] or rep["common_tasks"] == 0 or rep["delta_composite"] is None:
            print(f"[DIFF-GATE] FAILED: incompatible or empty comparison (compatible={rep['protocol_compatible']}, common={rep['common_tasks']}).")
            return 1
        if rep["delta_composite"] < -abs(float(fail_on_drop)):
            print(f"[DIFF-GATE] FAILED: Composite dropped by {rep['delta_composite']:+.2f} pts (threshold -{abs(fail_on_drop):.2f}).")
            return 1
    return 0
