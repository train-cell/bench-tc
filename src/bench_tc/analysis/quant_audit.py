"""
Quantization & KV-Cache Degradation Profiler (`bench-tc quant-audit`, ID-07).

Compares a reference full-precision/high-bit model (e.g. BF16 / Q8_0) against
quantized candidates (Q6_K, MLX-6bit, MLX-4bit, Q4_K_M, FP8, KV-4bit) and reports:
  - Pillar-by-pillar retention % (candidate / reference * 100)
  - Accuracy-per-GB-VRAM & Accuracy-per-tok/s efficiency
  - Automatic identification of degraded pillars (<90% retention)
  - Recommended minimum safe quantization (smallest VRAM with >=95% overall retention)
"""
from __future__ import annotations

import html as html_lib
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence

from bench_tc import runner as w6

WORKLOAD_PILLARS: Dict[str, List[str]] = {
    "general": [f"p{i:02d}" for i in range(1, 17)],
    "coding": ["p01", "p09", "p13"],
    "agentic": ["p09", "p10", "p11", "p12", "p13", "p14", "p16"],
    "greek": ["p08"],
}


def _load_first_model(path: pathlib.Path) -> Dict[str, Any]:
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "results.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    models = doc.get("models") or []
    if not models:
        raise ValueError(f"No models found in {p}")
    mr = models[0]
    if not mr.get("summary") and mr.get("tasks"):
        mr["summary"] = w6.compute_all_indices(mr["tasks"])
    return mr


def analyze_quant_retention(
    ref_path: pathlib.Path,
    candidate_paths: Sequence[pathlib.Path],
    *,
    safe_retention_pct: float = 95.0,
) -> Dict[str, Any]:
    ref = _load_first_model(ref_path)
    ref_s = ref.get("summary") or {}
    ref_comp = float((ref_s.get("indices") or {}).get("composite") or 0.0)
    ref_ps = ref_s.get("pillar_scores") or {}
    ref_tel = ref_s.get("telemetry") or {}
    ref_vram = float(ref_tel.get("peak_vram_gb") or 0.0)
    ref_tps = float(ref_tel.get("decode_tps_p50") or 0.0)

    candidates_out: List[Dict[str, Any]] = []
    for cp in candidate_paths:
        cm = _load_first_model(cp)
        cs = cm.get("summary") or {}
        c_comp = float((cs.get("indices") or {}).get("composite") or 0.0)
        c_ps = cs.get("pillar_scores") or {}
        c_tel = cs.get("telemetry") or {}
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

        overall_ret = round(100.0 * c_comp / max(ref_comp, 1e-6), 2) if ref_comp > 0 else 100.0
        candidates_out.append({
            "model": cm["model"],
            "composite": c_comp,
            "overall_retention_pct": overall_ret,
            "peak_vram_gb": c_vram,
            "vram_savings_pct": round(100.0 * (1.0 - c_vram / ref_vram), 1) if ref_vram > 0 and c_vram > 0 else 0.0,
            "decode_tps_p50": c_tps,
            "speedup_x": round(c_tps / ref_tps, 2) if ref_tps > 0 and c_tps > 0 else None,
            "acc_per_gb": round(c_comp / c_vram, 3) if c_vram > 0 else None,
            "pillar_retention_pct": pillar_ret,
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
        w_safe: List[tuple[float, float, str]] = []
        for c in candidates_out:
            rets = [c["pillar_retention_pct"][p] for p in w_pids if p in c["pillar_retention_pct"]]
            if not rets:
                continue
            avg_ret = round(sum(rets) / len(rets), 2)
            if avg_ret >= safe_retention_pct:
                vram_key = c["peak_vram_gb"] if c["peak_vram_gb"] > 0 else 1e9
                w_safe.append((vram_key, -avg_ret, c["model"]))
        if w_safe:
            w_safe.sort()
            per_workload_recs[w_name] = {"recommended_model": w_safe[0][2], "avg_retention_pct": round(-w_safe[0][1], 2)}
        else:
            per_workload_recs[w_name] = {"recommended_model": ref["model"], "avg_retention_pct": 100.0}

    return {
        "reference": {
            "model": ref["model"],
            "composite": ref_comp,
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
    """Render a standalone SVG Pillar x Candidate Quantization Retention Heatmap (ID-07)."""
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
        "| Candidate | Composite | Retention % | VRAM (GB) | VRAM Saved | Speed (tok/s) | Speedup | Acc/GB | Degraded Pillars (<90%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for c in rep["candidates"]:
        deg = ", ".join(p.upper() for p in c["degraded_pillars"]) or "None"
        spd = f"{c['speedup_x']}x" if c["speedup_x"] else "—"
        lines.append(
            f"| `{c['model']}` | {c['composite']:.2f} | **{c['overall_retention_pct']:.1f}%** | "
            f"{c['peak_vram_gb']:.1f} | {c['vram_savings_pct']:.1f}% | {c['decode_tps_p50']:.1f} | {spd} | {c['acc_per_gb'] or '—'} | {deg} |"
        )
    pw = rep.get("per_workload_recommendations") or {}
    if pw:
        lines += ["", "## Per-Workload Safe Quantization Recommendations", "| Workload | Recommended Quant | Avg Retention |", "| --- | --- | ---: |"]
        for w_name, rec in pw.items():
            lines.append(f"| `{w_name}` | `{rec['recommended_model']}` | {rec['avg_retention_pct']:.1f}% |")
    return "\n".join(lines) + "\n"


def cmd_quant_audit(ref_path: pathlib.Path, candidate_paths: Sequence[pathlib.Path], out_dir: pathlib.Path) -> int:
    rep = analyze_quant_retention(ref_path, candidate_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_quant_audit_md(rep)
    svg = render_quant_heatmap_svg(rep)
    (out_dir / "quant_audit.md").write_text(md, encoding="utf-8")
    (out_dir / "quant_audit.svg").write_text(svg, encoding="utf-8")
    (out_dir / "quant_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[QUANT-AUDIT] Recommended safe quant: {rep['recommended_safe_quant']} -> {out_dir / 'quant_audit.md'} & quant_audit.svg")
    return 0
