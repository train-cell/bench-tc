"""
bench-tc Regression Gate (`bench-tc diff`) & Overthinking Analytics (ID-02).

Compares two saved runs (e.g. Q8_0 vs Q4_K_M, base vs DPO/SFT, oMLX v1 vs v2),
computes exact task-level Regressions (PASS -> FAIL), Improvements (FAIL -> PASS),
Exact McNemar p-values, paired bootstrap 95% CIs, hardware/cost deltas, and
test-time compute / overthinking efficiency metrics.
"""
from __future__ import annotations

import collections
import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

from bench_tc.core.stats import paired_comparison


def _load_model_entry(path: pathlib.Path, model_filter: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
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
    return str(data.get("run_id") or p.parent.name), chosen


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
        ok = float(t["pass_at_1"]) >= 1.0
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
                b_rows[lbl].append(1.0 if ok else 0.0)
                break

    acc_pct = (100.0 * passed_n / len(scored)) if scored else 0.0
    ratio = round(total_think / max(total_ans, 1), 3)
    acc_per_1k = round(acc_pct / max(total_think / 1000.0, 0.001), 3) if total_think > 0 else acc_pct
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
) -> Dict[str, Any]:
    """Compare baseline run_a against candidate run_b with exact task diffs & McNemar p-value."""
    rid_a, ma = _load_model_entry(run_a, model_a)
    rid_b, mb = _load_model_entry(run_b, model_b)

    tasks_a = ma.get("tasks") or []
    tasks_b = mb.get("tasks") or []
    map_a = {t["task_id"]: t for t in tasks_a if t.get("pass_at_1") is not None}
    map_b = {t["task_id"]: t for t in tasks_b if t.get("pass_at_1") is not None}
    common = sorted(set(map_a) & set(map_b))

    regressions: List[Dict[str, Any]] = []
    improvements: List[Dict[str, Any]] = []
    unchanged_pass = 0
    unchanged_fail = 0
    pillar_a: Dict[str, List[float]] = collections.defaultdict(list)
    pillar_b: Dict[str, List[float]] = collections.defaultdict(list)

    for tid in common:
        ta, tb = map_a[tid], map_b[tid]
        pa = float(ta["pass_at_1"]) >= 1.0
        pb = float(tb["pass_at_1"]) >= 1.0
        pid = str(ta.get("pillar") or tb.get("pillar") or "?")
        pillar_a[pid].append(1.0 if pa else 0.0)
        pillar_b[pid].append(1.0 if pb else 0.0)
        if pa and not pb:
            regressions.append({
                "task_id": tid,
                "pillar": pid,
                "reason_b": tb.get("failure_reason", "wrong_answer"),
                "details_b": str(tb.get("details", ""))[:140],
            })
        elif (not pa) and pb:
            improvements.append({
                "task_id": tid,
                "pillar": pid,
                "reason_a": ta.get("failure_reason", "wrong_answer"),
            })
        elif pa and pb:
            unchanged_pass += 1
        else:
            unchanged_fail += 1

    cmp = paired_comparison(ma.get("model", rid_a), tasks_a, mb.get("model", rid_b), tasks_b)
    sa = (ma.get("summary") or {}).get("indices") or {}
    sb = (mb.get("summary") or {}).get("indices") or {}
    comp_a = float(sa.get("composite") or 0.0)
    comp_b = float(sb.get("composite") or 0.0)
    delta_comp = round(comp_b - comp_a, 2)

    tel_a = (ma.get("summary") or {}).get("telemetry") or {}
    tel_b = (mb.get("summary") or {}).get("telemetry") or {}

    def _d(k: str, fallback: Optional[str] = None) -> Optional[float]:
        va = tel_a.get(k) if tel_a.get(k) is not None else (tel_a.get(fallback) if fallback else None)
        vb = tel_b.get(k) if tel_b.get(k) is not None else (tel_b.get(fallback) if fallback else None)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            return round(float(vb) - float(va), 4)
        return None

    pillar_deltas: Dict[str, Dict[str, float]] = {}
    for pid in sorted(set(pillar_a) | set(pillar_b)):
        va = round(100.0 * sum(pillar_a[pid]) / max(len(pillar_a[pid]), 1), 2)
        vb = round(100.0 * sum(pillar_b[pid]) / max(len(pillar_b[pid]), 1), 2)
        pillar_deltas[pid] = {"a": va, "b": vb, "delta": round(vb - va, 2)}

    chaos_rows_b = [t for t in tasks_b if t.get("chaos_profile") or int(t.get("chaos_faults_injected") or 0) > 0]
    chaos_resilience: Optional[Dict[str, Any]] = None
    if chaos_rows_b:
        faults_tot = sum(int(t.get("chaos_faults_injected") or 0) for t in chaos_rows_b)
        inj_rows = [t for t in chaos_rows_b if t.get("transient_error_injected") or int(t.get("chaos_faults_injected") or 0) > 0]
        rec_rows = [t for t in inj_rows if t.get("recovered_from_transient_error")]
        res_idx = round(100.0 * comp_b / comp_a, 2) if comp_a > 0 else None
        chaos_resilience = {
            "chaos_profile": next((str(t["chaos_profile"]) for t in chaos_rows_b if t.get("chaos_profile")), "active"),
            "resilience_index_pct": res_idx,
            "faults_injected_total": faults_tot,
            "recovery_rate_pct": round(100.0 * len(rec_rows) / max(len(inj_rows), 1), 2) if inj_rows else None,
        }

    return {
        "run_a": rid_a,
        "run_b": rid_b,
        "model_a": ma.get("model", rid_a),
        "model_b": mb.get("model", rid_b),
        "common_tasks": len(common),
        "composite_a": comp_a,
        "composite_b": comp_b,
        "delta_composite": delta_comp,
        "mcnemar_p": cmp["mcnemar_p"],
        "significant_05": cmp["significant_05"],
        "ci_95_diff": cmp["ci_95_pp"],
        "regressions": regressions,
        "improvements": improvements,
        "unchanged_pass": unchanged_pass,
        "unchanged_fail": unchanged_fail,
        "pillar_deltas": pillar_deltas,
        "telemetry_deltas": {
            "decode_tps_p50": _d("decode_tps_p50"),
            "ttft_p50_s": _d("ttft_p50_s"),
            "peak_vram_gb": _d("peak_vram_gb"),
            "estimated_cost_usd": _d("total_cost_usd", "estimated_cost_usd"),
        },
        "overthinking_a": analyze_overthinking(tasks_a),
        "overthinking_b": analyze_overthinking(tasks_b),
        "chaos_resilience": chaos_resilience,
    }


def render_diff_markdown(rep: Dict[str, Any]) -> str:
    sig = "SIGNIFICANT (p < 0.05)" if rep["significant_05"] else "not significant"
    lines = [
        f"# bench-tc Regression Diff: `{rep['model_a']}` → `{rep['model_b']}`",
        "",
        f"- **Baseline (A):** `{rep['run_a']}` (`{rep['model_a']}`) — Composite **{rep['composite_a']:.2f}**",
        f"- **Candidate (B):** `{rep['run_b']}` (`{rep['model_b']}`) — Composite **{rep['composite_b']:.2f}**",
        f"- **Delta:** **{rep['delta_composite']:+.2f} pts** · Exact McNemar `p={rep['mcnemar_p']}` ({sig}) · 95% CI `{rep['ci_95_diff']}`",
        f"- **Task Transitions ({rep['common_tasks']} common):** Regressions **{len(rep['regressions'])}** · Improvements **{len(rep['improvements'])}** · Unchanged Pass `{rep['unchanged_pass']}` · Unchanged Fail `{rep['unchanged_fail']}`",
        "",
        "## Per-Pillar Delta",
        "| Pillar | Baseline A | Candidate B | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for pid, dv in rep["pillar_deltas"].items():
        lines.append(f"| `{pid.upper()}` | {dv['a']:.2f} | {dv['b']:.2f} | {dv['delta']:+.2f} |")

    if rep["regressions"]:
        lines += ["", "## Regressions (`PASS → FAIL`)", "| Task | Pillar | Reason | Details |", "| --- | --- | --- | --- |"]
        for r in rep["regressions"][:40]:
            lines.append(f"| `{r['task_id']}` | `{r['pillar'].upper()}` | `{r['reason_b']}` | {r['details_b'].replace('|', '/')} |")

    if rep["improvements"]:
        lines += ["", "## Improvements (`FAIL → PASS`)", "| Task | Pillar | Previous Failure |", "| --- | --- | --- |"]
        for r in rep["improvements"][:40]:
            lines.append(f"| `{r['task_id']}` | `{r['pillar'].upper()}` | `{r['reason_a']}` |")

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
            "## Chaos Resilience Index (Clean vs Chaos)",
            f"- **Chaos Profile:** `{cr['chaos_profile']}`",
            f"- **Resilience Index (B / A):** `{cr['resilience_index_pct']}%`",
            f"- **Total Faults Injected:** `{cr['faults_injected_total']}` · **Tool Recovery Rate:** `{cr['recovery_rate_pct']}%`",
        ]
    return "\n".join(lines) + "\n"


def render_thinking_sweep_markdown(model: str, sweep_rows: List[Dict[str, Any]]) -> str:
    """Render Accuracy vs Thinking Token Budget scaling table (`--sweep-max-tokens`, ID-02)."""
    lines = [
        f"# bench-tc Test-Time Compute Scaling Curve — `{model}`",
        "",
        "| Max Tokens | Composite | Scored | Wasted Thinking Tok | Think/Answer Ratio | Acc / 1K Think Tok | Truncation % |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sweep_rows:
        ot = r["overthinking"]
        lines.append(
            f"| {r['max_tokens']} | **{r['composite']:.2f}** | {ot['scored_tasks']} | "
            f"{ot['wasted_thinking_tokens']} ({ot['wasted_thinking_pct']}%) | "
            f"{ot['thinking_to_answer_ratio']}x | {ot['accuracy_per_1k_thinking_tokens']} | {ot['truncation_rate_pct']}% |"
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
    """Run Accuracy vs Thinking Compute scaling sweep across multiple max_tokens budgets (ID-02)."""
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
                    per_model[m_id].append({
                        "max_tokens": int(tok_budget),
                        "composite": float((mr.get("summary") or {}).get("indices", {}).get("composite") or 0.0),
                        "overthinking": analyze_overthinking(mr.get("tasks") or []),
                    })

    md_parts = [render_thinking_sweep_markdown(m, rows) for m, rows in per_model.items() if rows]
    md_path = out_dir / "thinking_sweep.md"
    json_path = out_dir / "thinking_sweep.json"
    md_path.write_text("\n".join(md_parts), encoding="utf-8")
    payload = {"budgets": budgets, "models": per_model}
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
    print(f"\n[DIFF] {rep['model_a']} ({rep['composite_a']:.2f}) -> {rep['model_b']} ({rep['composite_b']:.2f}) | delta={rep['delta_composite']:+.2f} | McNemar p={rep['mcnemar_p']} | regressions={len(rep['regressions'])} improvements={len(rep['improvements'])}")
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
    if fail_on_drop is not None and rep["delta_composite"] < -abs(float(fail_on_drop)):
        print(f"[DIFF-GATE] FAILED: Composite dropped by {rep['delta_composite']:+.2f} pts (threshold -{abs(fail_on_drop):.2f}).")
        return 1
    return 0
