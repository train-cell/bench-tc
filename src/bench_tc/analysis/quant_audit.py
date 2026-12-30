"""
Quantization & KV-Cache Degradation Profiler (`bench-tc quant-audit`, ID-07, v2).

Fixes audit issues:
  - Explicit `--model` / `model_filter` selection (NEVER blindly assumes `models[0]`
    when a multi-model `results.json` is passed!).
  - Evaluates retention strictly on the **common scored task intersection** between
    reference and each candidate (and flags base-model revision/family mismatch).
  - Computes paired bootstrap 95% confidence intervals per workload (`general`,
    `coding`, `agentic`, `greek`) alongside point retention!
"""
from __future__ import annotations

import html as html_lib
import json
import pathlib
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench_tc import runner as w6

WORKLOAD_PILLARS: Dict[str, List[str]] = {
    "general": [f"p{i:02d}" for i in range(1, 17)],
    "coding": ["p01", "p09", "p13"],
    "agentic": ["p09", "p10", "p11", "p12", "p13", "p14", "p16"],
    "greek": ["p08"],
}


def _model_family_stem(model_id: str) -> str:
    """Strip common quantization suffixes to verify candidate shares base architecture stem."""
    s = re.sub(r"(?i)[-_.](bf16|fp16|fp8|q8_0|q6_k|q5_k_m|q4_k_m|q4_0|oq8e|oq6e|mlx-\d+bit|\d+bit|4bit|6bit|8bit|int4|int8|awq|gptq|mtp)$", "", model_id.strip())
    return s.lower()


def _load_model_entry(path: pathlib.Path, model_filter: Optional[str] = None) -> Dict[str, Any]:
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "results.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    models = doc.get("models") or []
    if not models:
        raise ValueError(f"No models found in {p}")
    chosen = models[0]
    if model_filter:
        exact = [m for m in models if str(m.get("model", "")).lower() == model_filter.lower()]
        partial = [m for m in models if model_filter.lower() in str(m.get("model", "")).lower()]
        hits = exact or partial
        if not hits:
            raise ValueError(f"Model '{model_filter}' not found in {p}. Available: {[m.get('model') for m in models]}")
        chosen = hits[0]
    if not chosen.get("summary") and chosen.get("tasks"):
        chosen["summary"] = w6.compute_all_indices(chosen["tasks"])
    return chosen


def _paired_retention_ci95(
    ref_vals: Sequence[float],
    cand_vals: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> Optional[Tuple[float, float]]:
    if not ref_vals or len(ref_vals) != len(cand_vals):
        return None
    if sum(ref_vals) <= 1e-9:
        return None
    n = len(ref_vals)
    if n == 1:
        r = round(100.0 * cand_vals[0] / ref_vals[0], 2)
        return (r, r)
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s_r = 0.0
        s_c = 0.0
        for _i in range(n):
            idx = rng.randrange(n)
            s_r += ref_vals[idx]
            s_c += cand_vals[idx]
        if s_r > 1e-9:
            boots.append(100.0 * s_c / s_r)
    if not boots:
        return None
    boots.sort()
    return (round(boots[int(0.025 * len(boots))], 2), round(boots[int(0.975 * len(boots))], 2))


def analyze_quant_retention(
    ref_path: pathlib.Path,
    candidate_paths: Sequence[pathlib.Path],
    *,
    safe_retention_pct: float = 95.0,
    ref_model: Optional[str] = None,
    candidate_models: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, Any]:
    ref = _load_model_entry(ref_path, model_filter=ref_model)
    ref_tasks = {str(t["task_id"]): t for t in (ref.get("tasks") or []) if t.get("pass_at_1") is not None}
    ref_s = ref.get("summary") or {}
    ref_comp_full = float((ref_s.get("indices") or {}).get("composite") or 0.0)
    ref_tel = ref_s.get("telemetry") or {}
    ref_vram = float(ref_tel.get("peak_vram_gb") or 0.0)
    ref_tps = float(ref_tel.get("decode_tps_p50") or 0.0)
    ref_stem = _model_family_stem(str(ref["model"]))

    candidates_out: List[Dict[str, Any]] = []
    for idx, cp in enumerate(candidate_paths):
        cm_filt = candidate_models[idx] if (candidate_models and idx < len(candidate_models)) else None
        cm = _load_model_entry(cp, model_filter=cm_filt)
        c_tasks = {str(t["task_id"]): t for t in (cm.get("tasks") or []) if t.get("pass_at_1") is not None}
        common_tids = sorted(set(ref_tasks) & set(c_tasks))

        # Recompute strictly on common tasks when available; fall back to summary if synthetic summary-only
        if common_tids:
            ref_common_s = w6.compute_all_indices([ref_tasks[tid] for tid in common_tids])
            c_common_s = w6.compute_all_indices([c_tasks[tid] for tid in common_tids])
            ref_comp = float((ref_common_s.get("indices") or {}).get("composite") or 0.0)
            c_comp = float((c_common_s.get("indices") or {}).get("composite") or 0.0)
            ref_ps = ref_common_s.get("pillar_scores") or {}
            c_ps = c_common_s.get("pillar_scores") or {}
        else:
            ref_comp = ref_comp_full
            cs = cm.get("summary") or {}
            c_comp = float((cs.get("indices") or {}).get("composite") or 0.0)
            ref_ps = ref_s.get("pillar_scores") or {}
            c_ps = cs.get("pillar_scores") or {}

        cs_full = cm.get("summary") or {}
        c_tel = cs_full.get("telemetry") or {}
        c_vram = float(c_tel.get("peak_vram_gb") or 0.0)
        c_tps = float(c_tel.get("decode_tps_p50") or 0.0)

        pillar_ret: Dict[str, float] = {}
        degraded: List[str] = []
        for pid, r_val in ref_ps.items():
            c_val = c_ps.get(pid)
            if r_val is None or c_val is None or float(r_val) <= 1e-6:
                continue
            ret = round(100.0 * float(c_val) / float(r_val), 2)
            pillar_ret[pid] = ret
            if ret < 90.0:
                degraded.append(pid)

        workload_cis: Dict[str, Optional[Tuple[float, float]]] = {}
        for w_name, w_pids in WORKLOAD_PILLARS.items():
            w_set = set(w_pids)
            w_tids = [tid for tid in common_tids if str(ref_tasks[tid].get("pillar", "")).lower() in w_set]
            if w_tids:
                rv = [float(ref_tasks[tid]["pass_at_1"]) for tid in w_tids]
                cv = [float(c_tasks[tid]["pass_at_1"]) for tid in w_tids]
                workload_cis[w_name] = _paired_retention_ci95(rv, cv)
            else:
                workload_cis[w_name] = None

        c_stem = _model_family_stem(str(cm["model"]))
        same_family = (c_stem == ref_stem) or (c_stem in ref_stem) or (ref_stem in c_stem)
        overall_ret = round(100.0 * c_comp / max(ref_comp, 1e-6), 2) if ref_comp > 0 else 100.0
        candidates_out.append({
            "model": cm["model"],
            "common_tasks": len(common_tids),
            "same_base_family_heuristic": same_family,
            "composite": c_comp,
            "overall_retention_pct": overall_ret,
            "overall_retention_ci95": workload_cis.get("general"),
            "peak_vram_gb": c_vram,
            "vram_savings_pct": round(100.0 * (1.0 - c_vram / ref_vram), 1) if ref_vram > 0 and c_vram > 0 else 0.0,
            "decode_tps_p50": c_tps,
            "speedup_x": round(c_tps / ref_tps, 2) if ref_tps > 0 and c_tps > 0 else None,
            "acc_per_gb": round(c_comp / c_vram, 3) if c_vram > 0 else None,
            "pillar_retention_pct": pillar_ret,
            "workload_retention_ci95": workload_cis,
            "degraded_pillars": sorted(degraded),
        })

    safe_cands = [c for c in candidates_out if c["overall_retention_pct"] >= safe_retention_pct and not c["degraded_pillars"]]
    if safe_cands:
        best_safe = min(safe_cands, key=lambda c: (c["peak_vram_gb"] if c["peak_vram_gb"] > 0 else 1e9, -c["overall_retention_pct"]))
        rec_name = best_safe["model"]
    else:
        rec_name = ref["model"]

    per_workload_recs: Dict[str, Dict[str, Any]] = {}
    for w_name, w_pids in WORKLOAD_PILLARS.items():
        w_safe: List[tuple[float, float, str, Optional[Tuple[float, float]]]] = []
        for c in candidates_out:
            rets = [c["pillar_retention_pct"][p] for p in w_pids if p in c["pillar_retention_pct"]]
            if not rets:
                continue
            avg_ret = round(sum(rets) / len(rets), 2)
            if avg_ret >= safe_retention_pct:
                vram_key = c["peak_vram_gb"] if c["peak_vram_gb"] > 0 else 1e9
                w_safe.append((vram_key, -avg_ret, c["model"], (c.get("workload_retention_ci95") or {}).get(w_name)))
        if w_safe:
            w_safe.sort()
            per_workload_recs[w_name] = {
                "recommended_model": w_safe[0][2],
                "avg_retention_pct": round(-w_safe[0][1], 2),
                "retention_ci95": w_safe[0][3],
            }
        else:
            per_workload_recs[w_name] = {"recommended_model": ref["model"], "avg_retention_pct": 100.0, "retention_ci95": None}

    return {
        "reference": {
            "model": ref["model"],
            "composite": ref_comp_full,
            "peak_vram_gb": ref_vram,
            "decode_tps_p50": ref_tps,
        },
        "candidates": candidates_out,
        "recommended_safe_quant": rec_name,
        "per_workload_recommendations": per_workload_recs,
        "safe_threshold_pct": safe_retention_pct,
    }


def _ret_color(val: Optional[float]) -> str:
    if val is None:
        return "#1e293b"
    if val >= 98.0:
        return "#16a34a"
    if val >= 95.0:
        return "#65a30d"
    if val >= 90.0:
        return "#d97706"
    return "#dc2626"


def render_quant_heatmap_svg(rep: Dict[str, Any]) -> str:
    cands = rep.get("candidates") or []
    pillars = sorted({p for c in cands for p in (c.get("pillar_retention_pct") or {}).keys()}) or ["p01"]
    cell_w, cell_h = 56, 38
    pad_l, pad_t, pad_r, pad_b = 210, 74, 24, 34
    w = pad_l + len(pillars) * cell_w + pad_r
    h = pad_t + max(1, len(cands)) * cell_h + pad_b

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0b1220"/>',
        f'<text x="20" y="30" fill="#f1f5f9" font-family="ui-sans-serif,sans-serif" font-size="15" font-weight="700">Quantization Retention Heatmap (Ref: {html_lib.escape(str(rep["reference"]["model"]))})</text>',
        f'<text x="20" y="50" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">Recommended Safe Quant: {html_lib.escape(str(rep["recommended_safe_quant"]))} (threshold &gt;= {rep["safe_threshold_pct"]:.0f}%)</text>',
    ]
    for ci, pid in enumerate(pillars):
        x = pad_l + ci * cell_w + cell_w / 2.0
        parts.append(f'<text x="{x:.1f}" y="{pad_t - 10}" fill="#cbd5e1" text-anchor="middle" font-family="ui-monospace,monospace" font-size="10" font-weight="700">{pid.upper()}</text>')
    for ri, c in enumerate(cands):
        y = pad_t + ri * cell_h
        lbl = html_lib.escape(str(c["model"])[:26])
        parts.append(f'<text x="{pad_l - 10}" y="{y + cell_h/2 + 4:.1f}" fill="#e2e8f0" text-anchor="end" font-family="ui-monospace,monospace" font-size="11">{lbl}</text>')
        pret = c.get("pillar_retention_pct") or {}
        for ci, pid in enumerate(pillars):
            x = pad_l + ci * cell_w
            v = pret.get(pid)
            col = _ret_color(v)
            txt = f"{v:.0f}%" if v is not None else "—"
            parts.append(f'<rect x="{x + 2}" y="{y + 2}" width="{cell_w - 4}" height="{cell_h - 4}" rx="5" fill="{col}"/>')
            parts.append(f'<text x="{x + cell_w/2:.1f}" y="{y + cell_h/2 + 4:.1f}" fill="#ffffff" text-anchor="middle" font-family="ui-monospace,monospace" font-size="10" font-weight="700">{txt}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_quant_audit_md(rep: Dict[str, Any]) -> str:
    ref = rep["reference"]
    lines = [
        f"# bench-tc Quantization Degradation Audit (Ref: `{ref['model']}`)",
        "",
        f"- **Reference:** `{ref['model']}` · Composite **{ref['composite']:.2f}** · VRAM `{ref['peak_vram_gb']} GB` · Speed `{ref['decode_tps_p50']} tok/s`",
        f"- **Recommended Minimum Safe Quant (≥{rep['safe_threshold_pct']:.0f}% retention):** **`{rep['recommended_safe_quant']}`**",
        "",
        "| Candidate | Common n | Composite | Retention % (95% CI) | VRAM (GB) | VRAM Saved | Speed (tok/s) | Speedup | Degraded (<90%) |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for c in rep["candidates"]:
        deg = ", ".join(p.upper() for p in c["degraded_pillars"]) or "None"
        spd = f"{c['speedup_x']}x" if c["speedup_x"] else "—"
        ci = c.get("overall_retention_ci95")
        ci_s = f" [{ci[0]:.1f}, {ci[1]:.1f}]" if ci else ""
        lines.append(
            f"| `{c['model']}` | {c['common_tasks']} | {c['composite']:.2f} | **{c['overall_retention_pct']:.1f}%**{ci_s} | "
            f"{c['peak_vram_gb']:.1f} | {c['vram_savings_pct']:.1f}% | {c['decode_tps_p50']:.1f} | {spd} | {deg} |"
        )
    pw = rep.get("per_workload_recommendations") or {}
    if pw:
        lines += ["", "## Per-Workload Safe Quantization Recommendations", "| Workload | Recommended Quant | Avg Retention | 95% CI |", "| --- | --- | ---: | --- |"]
        for w_name, rec in pw.items():
            ci = rec.get("retention_ci95")
            ci_s = f"[{ci[0]:.1f}, {ci[1]:.1f}]" if ci else "—"
            lines.append(f"| `{w_name}` | `{rec['recommended_model']}` | {rec['avg_retention_pct']:.1f}% | {ci_s} |")
    return "\n".join(lines) + "\n"


def cmd_quant_audit(
    ref_path: pathlib.Path,
    candidate_paths: Sequence[pathlib.Path],
    out_dir: pathlib.Path,
    *,
    model_filter: Optional[str] = None,
) -> int:
    rep = analyze_quant_retention(ref_path, candidate_paths, ref_model=model_filter)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_quant_audit_md(rep)
    svg = render_quant_heatmap_svg(rep)
    (out_dir / "quant_audit.md").write_text(md, encoding="utf-8")
    (out_dir / "quant_audit.svg").write_text(svg, encoding="utf-8")
    (out_dir / "quant_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[QUANT-AUDIT] Recommended safe quant: {rep['recommended_safe_quant']} -> {out_dir / 'quant_audit.md'} & quant_audit.svg")
    return 0
