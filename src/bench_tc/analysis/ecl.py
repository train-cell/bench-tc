"""
Effective Context Length (ECL) & 2D Needle-Depth Heatmap (`bench-tc ecl`, ID-08).

v2 Rigor Guarantees:
  - Strictly order-invariant: shuffling input rows produces identical output.
  - NEVER fabricates `needle_depth_pct` from row index when depth is absent.
  - NEVER defaults missing `target_tokens` to 8192 silently; tracks unknown-length rows separately.
  - Tracks requested `target_tokens`, actual `prompt_tokens`, `token_count_method`, and deviation %.
  - Explicitly distinguishes `mode = "live_sweep"` vs `"reconstructed_from_run"`.
  - When depth data is absent, hides/replaces the 2D heatmap with an explicit unavailable notice.
"""
from __future__ import annotations

import collections
import html as html_lib
import json
import pathlib
import random
from typing import Any, Dict, List, Optional, Sequence


def build_ecl_analysis(
    task_rows: List[Dict[str, Any]],
    *,
    mode: str = "reconstructed_from_run",
) -> Dict[str, Any]:
    # Sort deterministically by task_id so row order NEVER influences any metric
    ctx_rows = sorted(
        [
            t for t in task_rows
            if t.get("pass_at_1") is not None and (t.get("target_tokens") is not None or str(t.get("pillar") or "").lower() == "p06")
        ],
        key=lambda t: (str(t.get("task_id") or ""), int(t.get("target_tokens") or 0), int(t.get("needle_depth_pct") or -1)),
    )
    by_ctx: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    unknown_ctx_rows: List[Dict[str, Any]] = []
    grid_vals: Dict[tuple[int, int], List[float]] = collections.defaultdict(list)
    rows_with_depth = 0
    rows_missing_depth = 0

    for t in ctx_rows:
        raw_ctx = t.get("target_tokens")
        if raw_ctx is None:
            unknown_ctx_rows.append(t)
            continue
        ctx = int(raw_ctx)
        by_ctx[ctx].append(t)
        raw_d = t.get("needle_depth_pct")
        if raw_d is not None:
            rows_with_depth += 1
            grid_vals[(ctx, int(raw_d))].append(float(t["pass_at_1"]) * 100.0)
        else:
            rows_missing_depth += 1

    contexts = sorted(by_ctx.keys())
    has_depth_data = rows_with_depth > 0
    depths = sorted({d for _, d in grid_vals.keys()}) if has_depth_data else []

    bucket_stats: List[Dict[str, Any]] = []
    for ctx in contexts:
        rows = by_ctx[ctx]
        acc = round(100.0 * sum(float(r["pass_at_1"]) for r in rows) / len(rows), 2)
        ttfts = [float(r["ttft_s"]) for r in rows if r.get("ttft_s") is not None]
        vrams = [float(r["peak_footprint_gb"]) for r in rows if r.get("peak_footprint_gb")]
        actual_toks = [int(r["prompt_tokens"]) for r in rows if r.get("prompt_tokens") and int(r["prompt_tokens"]) > 0]
        methods = sorted({str(r.get("token_count_method") or "unknown") for r in rows})
        mean_actual = round(sum(actual_toks) / len(actual_toks), 1) if actual_toks else None
        dev_pct = round(100.0 * (mean_actual - ctx) / max(ctx, 1), 2) if mean_actual is not None else None
        bucket_stats.append({
            "context_tokens": ctx,
            "target_tokens": ctx,
            "actual_prompt_tokens_mean": mean_actual,
            "token_deviation_pct": dev_pct,
            "token_count_methods": methods,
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
    if has_depth_data:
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

    litm_dip: Optional[float] = None
    if has_depth_data and edge_scores and mid_scores:
        edge_mean = sum(edge_scores) / len(edge_scores)
        mid_mean = sum(mid_scores) / len(mid_scores)
        litm_dip = round(edge_mean - mid_mean, 2)

    return {
        "mode": mode,
        "contexts": contexts,
        "depths": depths,
        "has_depth_data": has_depth_data,
        "rows_with_depth": rows_with_depth,
        "rows_missing_depth": rows_missing_depth,
        "unknown_context_tasks": len(unknown_ctx_rows),
        "baseline_accuracy_pct": base_acc,
        "ecl_90_tokens": ecl_90,
        "ecl_90_label": f"{ecl_90 // 1024}K" if ecl_90 >= 1024 else str(ecl_90),
        "lost_in_the_middle_dip_pp": litm_dip,
        "buckets": bucket_stats,
        "matrix": matrix,
    }


def _cell_color(val: Optional[float]) -> str:
    if val is None:
        return "#405463"
    if val >= 90:
        return "#00634f"
    if val >= 70:
        return "#2e8b57"
    if val >= 45:
        return "#d97706"
    return "#dc2626"


def render_ecl_svg_heatmap(ecl: Dict[str, Any], title: str = "Effective Context Length (ECL) Heatmap") -> str:
    contexts = ecl.get("contexts") or []
    depths = ecl.get("depths") or []
    has_depth = bool(ecl.get("has_depth_data")) and bool(depths)
    mode_lbl = str(ecl.get("mode") or "reconstructed_from_run")

    if not has_depth:
        w, h = 620, 140
        dip_s = "N/A (no needle_depth_pct recorded)"
        return "\n".join([
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
            f'<rect width="{w}" height="{h}" rx="12" fill="#101f2a"/>',
            f'<text x="20" y="34" fill="#f6f3eb" font-family="ui-sans-serif,sans-serif" font-size="16" font-weight="700">{html_lib.escape(title)}</text>',
            f'<text x="20" y="60" fill="#becad1" font-family="ui-monospace,monospace" font-size="11">ECL@90: {html_lib.escape(str(ecl.get("ecl_90_label", "0")))}  |  Mode: {html_lib.escape(mode_lbl)}  |  LITM Dip: {dip_s}</text>',
            '<text x="20" y="96" fill="#ffd083" font-family="ui-sans-serif,sans-serif" font-size="12">2D depth heatmap hidden: source rows contain no explicit needle_depth_pct. Run `bench-tc ecl --model ...` for a live depth sweep.</text>',
            "</svg>",
        ])

    cell_w, cell_h = 92, 46
    pad_l, pad_t, pad_r, pad_b = 110, 78, 30, 48
    w = pad_l + max(1, len(contexts)) * cell_w + pad_r
    h = pad_t + max(1, len(depths)) * cell_h + pad_b
    dip = ecl.get("lost_in_the_middle_dip_pp")
    dip_txt = f"{dip:+.1f} pp" if isinstance(dip, (int, float)) else "N/A"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#101f2a"/>',
        f'<text x="20" y="32" fill="#f6f3eb" font-family="ui-sans-serif,sans-serif" font-size="16" font-weight="700">{html_lib.escape(title)}</text>',
        f'<text x="20" y="54" fill="#becad1" font-family="ui-monospace,monospace" font-size="11">ECL@90: {html_lib.escape(str(ecl["ecl_90_label"]))}  |  LITM Dip: {dip_txt}  |  Mode: {html_lib.escape(mode_lbl)}</text>',
    ]
    for ci, ctx in enumerate(contexts):
        x = pad_l + ci * cell_w
        lbl = f"{ctx // 1024}K" if ctx >= 1024 else str(ctx)
        parts.append(f'<text x="{x + cell_w/2:.1f}" y="{pad_t - 10}" fill="#f6f3eb" text-anchor="middle" font-family="ui-monospace,monospace" font-size="11" font-weight="700">{lbl}</text>')
    for ri, d in enumerate(depths):
        y = pad_t + ri * cell_h
        parts.append(f'<text x="{pad_l - 12}" y="{y + cell_h/2 + 4:.1f}" fill="#becad1" text-anchor="end" font-family="ui-monospace,monospace" font-size="11">Depth {d}%</text>')
        for ci, ctx in enumerate(contexts):
            x = pad_l + ci * cell_w
            v = (ecl["matrix"].get(str(ctx)) or {}).get(str(d))
            col = _cell_color(v)
            txt = f"{v:.0f}%" if v is not None else "N/A"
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
                "prompt_tokens": tel.prompt_tokens,
                "token_count_method": tel.token_count_method,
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
        mode = "reconstructed_from_run"
    else:
        if not model_filter:
            raise ValueError("Specify either --from-results <results.json> or --model <model_id> for live ECL sweep.")
        ctxs = [_parse_context_token_label(x) for x in (contexts_raw or "4K,8K").split(",") if x.strip()]
        deps = [int(x.strip()) for x in (depths_raw or "10,50,90").split(",") if x.strip()]
        model_name = model_filter
        task_rows = run_live_ecl_sweep(model_name, contexts=ctxs, depths=deps, base_url=base_url, seed=seed)
        mode = "live_sweep"

    ecl = build_ecl_analysis(task_rows, mode=mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = render_ecl_svg_heatmap(ecl, title=f"ECL Heatmap — {model_name}")
    (out_dir / "ecl_heatmap.svg").write_text(svg, encoding="utf-8")
    (out_dir / "ecl_report.json").write_text(json.dumps({"model": model_name, "ecl": ecl, "tasks": task_rows}, indent=2), encoding="utf-8")
    dip = ecl["lost_in_the_middle_dip_pp"]
    dip_s = f"{dip:+.2f} pp" if isinstance(dip, (int, float)) else "N/A (depth not recorded)"
    md_lines = [
        f"# Effective Context Length (ECL) Report — `{model_name}`",
        "",
        f"- **Mode:** `{mode}`",
        f"- **ECL@90:** **{ecl['ecl_90_label']}** (`{ecl['ecl_90_tokens']}` tokens)",
        f"- **Baseline Accuracy:** {ecl['baseline_accuracy_pct']:.2f}%",
        f"- **Lost-in-the-Middle Dip (Edges − Middle):** `{dip_s}`",
        f"- **Depth Coverage:** {ecl['rows_with_depth']} with explicit depth, {ecl['rows_missing_depth']} missing depth, {ecl['unknown_context_tasks']} without target_tokens",
        "",
        "| Context Target | Mean Actual Tokens | Deviation % | Tasks | Accuracy % | Mean TTFT (s) | Peak VRAM (GB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in ecl["buckets"]:
        dev = f"{b['token_deviation_pct']:+.1f}%" if b["token_deviation_pct"] is not None else "N/A"
        act = f"{b['actual_prompt_tokens_mean']:.0f}" if b["actual_prompt_tokens_mean"] is not None else "N/A"
        md_lines.append(f"| `{b['label']}` | {act} | {dev} | {b['n_tasks']} | {b['accuracy_pct']:.1f}% | {b['ttft_mean_s'] or 'N/A'} | {b['vram_peak_gb'] or 'N/A'} |")
    (out_dir / "ecl_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[ECL] {model_name} ({mode}): ECL@90={ecl['ecl_90_label']} | LITM dip={dip_s} -> {out_dir}")
    return 0
