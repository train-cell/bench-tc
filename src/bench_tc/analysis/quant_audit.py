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

import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence

from bench_tc import runner as w6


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

    return {
        "reference": {
            "model": ref["model"],
            "composite": ref_comp,
            "peak_vram_gb": ref_vram,
            "decode_tps_p50": ref_tps,
        },
        "candidates": candidates_out,
        "recommended_safe_quant": rec_name,
        "safe_threshold_pct": safe_retention_pct,
    }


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
    return "\n".join(lines) + "\n"


def cmd_quant_audit(ref_path: pathlib.Path, candidate_paths: Sequence[pathlib.Path], out_dir: pathlib.Path) -> int:
    rep = analyze_quant_retention(ref_path, candidate_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = render_quant_audit_md(rep)
    (out_dir / "quant_audit.md").write_text(md, encoding="utf-8")
    (out_dir / "quant_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[QUANT-AUDIT] Recommended safe quant: {rep['recommended_safe_quant']} -> {out_dir / 'quant_audit.md'}")
    return 0
