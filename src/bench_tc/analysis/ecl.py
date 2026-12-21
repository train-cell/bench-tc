"""
Effective Context Length (ECL) & 2D Needle-Depth Heatmap (`bench-tc ecl`, ID-08).

Computes:
  - ECL@90: largest context length maintaining >= 90% of baseline (4K/8K) accuracy
  - Lost-in-the-Middle Dip: edge depth (10%/90%) accuracy minus middle depth (30-70%) accuracy
  - TTFT & VRAM scaling per context bucket
  - Standalone valid XML 2D SVG Heatmap (Context Length x Needle Depth)
"""
from __future__ import annotations

import collections
import html as html_lib
import json
import pathlib
import random
from typing import Any, Dict, List, Optional, Sequence


def build_ecl_analysis(task_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ctx_rows = [t for t in task_rows if t.get("pass_at_1") is not None and (t.get("target_tokens") or t.get("pillar") == "p06")]
    by_ctx: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    grid_vals: Dict[tuple[int, int], List[float]] = collections.defaultdict(list)

    for idx, t in enumerate(ctx_rows):
        ctx = int(t.get("target_tokens") or 8192)
        raw_d = t.get("needle_depth_pct")
        depth = int(raw_d) if raw_d is not None else [10, 30, 50, 70, 90][idx % 5]
        by_ctx[ctx].append(t)
        grid_vals[(ctx, depth)].append(float(t["pass_at_1"]) * 100.0)

    contexts = sorted(by_ctx.keys())
    depths = sorted({d for _, d in grid_vals.keys()}) or [10, 30, 50, 70, 90]

    bucket_stats: List[Dict[str, Any]] = []
    for ctx in contexts:
        rows = by_ctx[ctx]
        acc = round(100.0 * sum(float(r["pass_at_1"]) for r in rows) / len(rows), 2)
        ttfts = [float(r["ttft_s"]) for r in rows if r.get("ttft_s") is not None]
        vrams = [float(r["peak_footprint_gb"]) for r in rows if r.get("peak_footprint_gb")]
        bucket_stats.append({
            "context_tokens": ctx,
            "label": f"{ctx // 1024}K" if ctx >= 1024 else str(ctx),
            "n_tasks": len(rows),
            "accuracy_pct": acc,
            "ttft_mean_s": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
            "vram_peak_gb": round(max(vrams), 2) if vrams else None,
        })

    base_acc = bucket_stats[0]["accuracy_pct"] if bucket_stats else 0.0
    threshold = 0.90 * base_acc
    ecl_90 = 0
    for b in bucket_stats:
        if b["accuracy_pct"] >= threshold and b["accuracy_pct"] > 0:
            ecl_90 = b["context_tokens"]
        else:
            break

    edge_scores: List[float] = []
    mid_scores: List[float] = []
    matrix: Dict[str, Dict[str, Optional[float]]] = {}
    for ctx in contexts:
        ck = str(ctx)
        matrix[ck] = {}
        for d in depths:
            vals = grid_vals.get((ctx, d))
            v = round(sum(vals) / len(vals), 1) if vals else None
            matrix[ck][str(d)] = v
            if v is not None:
                if d <= 20 or d >= 80:
                    edge_scores.append(v)
                elif 30 <= d <= 70:
                    mid_scores.append(v)

    edge_mean = (sum(edge_scores) / len(edge_scores)) if edge_scores else 0.0
    mid_mean = (sum(mid_scores) / len(mid_scores)) if mid_scores else 0.0
    litm_dip = round(edge_mean - mid_mean, 2)

    return {
        "contexts": contexts,
        "depths": depths,
        "baseline_accuracy_pct": base_acc,
        "ecl_90_tokens": ecl_90,
        "ecl_90_label": f"{ecl_90 // 1024}K" if ecl_90 >= 1024 else str(ecl_90),
        "lost_in_the_middle_dip_pp": litm_dip,
        "buckets": bucket_stats,
        "matrix": matrix,
    }


def _cell_color(val: Optional[float]) -> str:
    if val is None:
        return "#1e293b"
    if val >= 90:
        return "#16a34a"
    if val >= 70:
        return "#65a30d"
    if val >= 45:
        return "#d97706"
    return "#dc2626"


def render_ecl_svg_heatmap(ecl: Dict[str, Any], title: str = "Effective Context Length (ECL) Heatmap") -> str:
    contexts = ecl.get("contexts") or []
    depths = ecl.get("depths") or []
    cell_w, cell_h = 92, 46
    pad_l, pad_t, pad_r, pad_b = 110, 74, 30, 48
    w = pad_l + max(1, len(contexts)) * cell_w + pad_r
    h = pad_t + max(1, len(depths)) * cell_h + pad_b

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0b1220"/>',
        f'<text x="20" y="32" fill="#f1f5f9" font-family="ui-sans-serif,sans-serif" font-size="16" font-weight="700">{html_lib.escape(title)}</text>',
        f'<text x="20" y="54" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11">ECL@90: {html_lib.escape(ecl["ecl_90_label"])}  |  Lost-in-the-Middle Dip: {ecl["lost_in_the_middle_dip_pp"]:+.1f} pp</text>',
    ]
    for ci, ctx in enumerate(contexts):
        x = pad_l + ci * cell_w
        lbl = f"{ctx // 1024}K" if ctx >= 1024 else str(ctx)
        parts.append(f'<text x="{x + cell_w/2:.1f}" y="{pad_t - 10}" fill="#cbd5e1" text-anchor="middle" font-family="ui-monospace,monospace" font-size="11" font-weight="700">{lbl}</text>')
    for ri, d in enumerate(depths):
        y = pad_t + ri * cell_h
        parts.append(f'<text x="{pad_l - 12}" y="{y + cell_h/2 + 4:.1f}" fill="#cbd5e1" text-anchor="end" font-family="ui-monospace,monospace" font-size="11">Depth {d}%</text>')
        for ci, ctx in enumerate(contexts):
            x = pad_l + ci * cell_w
            v = (ecl["matrix"].get(str(ctx)) or {}).get(str(d))
            col = _cell_color(v)
            txt = f"{v:.0f}%" if v is not None else "—"
            parts.append(f'<rect x="{x + 3}" y="{y + 3}" width="{cell_w - 6}" height="{cell_h - 6}" rx="6" fill="{col}"/>')
            parts.append(f'<text x="{x + cell_w/2:.1f}" y="{y + cell_h/2 + 4:.1f}" fill="#ffffff" text-anchor="middle" font-family="ui-monospace,monospace" font-size="12" font-weight="700">{txt}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _parse_context_token_label(lbl: str) -> int:
    s = lbl.strip().upper()
    if s.endswith("K"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def run_live_ecl_sweep(
    model: str,
    *,
    contexts: Sequence[int] = (4096, 8192),
    depths: Sequence[int] = (10, 50, 90),
    base_url: Optional[str] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run live 2D Needle-in-Haystack (Context x Depth) probes against an inference endpoint (ID-08)."""
    from bench_tc.core import engine as w1

    m_base, m_auth, _ = w1.resolve_model_endpoint(model)
    if base_url and base_url.rstrip("/") != w1.DEFAULT_OMLX_BASE_URL.rstrip("/"):
        m_base = base_url
        if ":8000" in m_base:
            m_auth = w1.load_omlx_api_key()
    proto = w1.resolve_model_protocol(model)
    client = w1.OpenAICompatClient(m_base, m_auth, protocol=proto)

    rng = random.Random(seed + 8080)
    rows: List[Dict[str, Any]] = []
    for ctx_tok in contexts:
        # ~3.6 chars/token conservative haystack filler
        n_lines = max(20, int(ctx_tok * 3.2 // 72))
        for depth in depths:
            needle_code = f"ECL-{rng.randint(1000, 9999)}-{depth}"
            ins_idx = max(0, min(n_lines - 1, int(round(n_lines * (depth / 100.0)))))
            lines = [f"[2026-12-14T10:{i%60:02d}:{i%60:02d}Z] node={i%17:02d} latency_ms={rng.randint(10, 490)} status=OK" for i in range(n_lines)]
            lines.insert(ins_idx, f"[2026-12-14T11:00:00Z] AUDIT_NEEDLE_KEY={needle_code} status=CRITICAL")
            prompt = (
                "Find the exact value of AUDIT_NEEDLE_KEY in the system log below.\n"
                "End your reply with: FINAL_ANSWER: <exact AUDIT_NEEDLE_KEY>\n\n"
                + "\n".join(lines)
            )
            resp, tel = client.chat(
                model=model,
                messages=[{"role": "system", "content": "Extract the exact AUDIT_NEEDLE_KEY. End with FINAL_ANSWER: <value>."}, {"role": "user", "content": prompt}],
                max_tokens=512,
                temperature=0.0,
                stream=True,
                timeout=180.0,
            )
            out = w1.GraderRegistry.grade(resp, {"type": "exact", "params": {"expected": needle_code}}, telemetry=tel)
            rows.append({
                "task_id": f"ecl_{ctx_tok}_d{depth}",
                "pillar": "p06",
                "target_tokens": int(ctx_tok),
                "needle_depth_pct": int(depth),
                "pass_at_1": 1.0 if out.passed else 0.0,
                "failure_reason": out.failure_reason.value,
                "details": out.details,
                "ttft_s": tel.ttft_s,
                "peak_footprint_gb": tel.peak_footprint_gb,
            })
    return rows


def cmd_ecl(
    from_results: Optional[pathlib.Path],
    out_dir: pathlib.Path,
    model_filter: Optional[str] = None,
    *,
    contexts_raw: Optional[str] = None,
    depths_raw: Optional[str] = None,
    base_url: Optional[str] = None,
    seed: int = 42,
) -> int:
    if from_results is not None:
        p = pathlib.Path(from_results)
        if p.is_dir():
            p = p / "results.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        models = doc.get("models") or []
        if not models:
            raise ValueError(f"No models in {p}")
        chosen = next((m for m in models if not model_filter or model_filter.lower() in m["model"].lower()), models[0])
        model_name = str(chosen["model"])
        task_rows = chosen.get("tasks") or []
    else:
        if not model_filter:
            raise ValueError("Specify either --from-results <results.json> or --model <model_id> for live ECL sweep.")
        ctxs = [_parse_context_token_label(x) for x in (contexts_raw or "4K,8K").split(",") if x.strip()]
        deps = [int(x.strip()) for x in (depths_raw or "10,50,90").split(",") if x.strip()]
        model_name = model_filter
        task_rows = run_live_ecl_sweep(model_name, contexts=ctxs, depths=deps, base_url=base_url, seed=seed)

    ecl = build_ecl_analysis(task_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = render_ecl_svg_heatmap(ecl, title=f"ECL Heatmap — {model_name}")
    (out_dir / "ecl_heatmap.svg").write_text(svg, encoding="utf-8")
    (out_dir / "ecl_report.json").write_text(json.dumps({"model": model_name, "ecl": ecl, "tasks": task_rows}, indent=2), encoding="utf-8")
    md_lines = [
        f"# Effective Context Length (ECL) Report — `{model_name}`",
        "",
        f"- **ECL@90:** **{ecl['ecl_90_label']}** (`{ecl['ecl_90_tokens']}` tokens)",
        f"- **Baseline Accuracy:** {ecl['baseline_accuracy_pct']:.2f}%",
        f"- **Lost-in-the-Middle Dip (Edges − Middle):** `{ecl['lost_in_the_middle_dip_pp']:+.2f} pp`",
        "",
        "| Context | Tasks | Accuracy % | Mean TTFT (s) | Peak VRAM (GB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for b in ecl["buckets"]:
        md_lines.append(f"| `{b['label']}` | {b['n_tasks']} | {b['accuracy_pct']:.1f}% | {b['ttft_mean_s'] or '—'} | {b['vram_peak_gb'] or '—'} |")
    (out_dir / "ecl_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[ECL] {model_name}: ECL@90={ecl['ecl_90_label']} | LITM dip={ecl['lost_in_the_middle_dip_pp']:+.2f}pp -> {out_dir}")
    return 0
