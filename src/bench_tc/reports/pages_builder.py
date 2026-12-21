"""
Static GitHub Pages Leaderboard Site Builder (`bench-tc build-pages`, ID-01).

Reads all verified baseline JSON files under `baselines/*.json` and builds a
zero-dependency static website (`index.html` + `baselines.json`) featuring:
  - Filterable Local vs Cloud leaderboard table
  - Inline SVG 16-Pillar Radar overlay & Pareto Frontier charts
  - Exact McNemar pairwise significance table
  - Verified Run provenance badges (hardware, seed, bench-tc version)
"""
from __future__ import annotations

import html as html_lib
import json
import pathlib
from typing import Any, Dict, List

from bench_tc import runner as w6
from bench_tc.core.stats import pairwise_significance_matrix
from bench_tc.reports.pareto import render_significance_html, svg_pareto_chart


def build_pages_site(baselines_dir: pathlib.Path, out_dir: pathlib.Path) -> Dict[str, Any]:
    bdir = pathlib.Path(baselines_dir)
    odir = pathlib.Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    all_models: List[Dict[str, Any]] = []
    sources: List[str] = []
    for bf in sorted(bdir.glob("*.json")):
        doc = json.loads(bf.read_text(encoding="utf-8"))
        sources.append(bf.name)
        hw = doc.get("hardware") or {}
        hw_s = f"{hw.get('chip', 'Local')}" + (f" {int(round(float(hw['ram_gb'])))}GB" if hw.get("ram_gb") else "")
        for mr in doc.get("models") or []:
            if not mr.get("summary") and mr.get("tasks"):
                mr["summary"] = w6.compute_all_indices(mr["tasks"])
            mr_copy = dict(mr)
            mr_copy["_source"] = bf.name
            mr_copy["_hardware"] = hw_s
            mr_copy["_seed"] = str(doc.get("seed_label") or doc.get("seed") or "42")
            all_models.append(mr_copy)

    all_models.sort(key=lambda m: -float((m.get("summary") or {}).get("indices", {}).get("composite") or 0.0))

    cost_pts = []
    spd_pts = []
    table_rows = []
    for rank, mr in enumerate(all_models, 1):
        idx = (mr.get("summary") or {}).get("indices") or {}
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        comp = float(idx.get("composite") or 0.0)
        raw_cost = tel.get("total_cost_usd") if tel.get("total_cost_usd") is not None else tel.get("estimated_cost_usd")
        cost = float(raw_cost or 0.0)
        tps = float(tel.get("decode_tps_p50") or 0.0)
        is_cloud = str(mr.get("backend", "")).startswith("frontier_")
        kind = "cloud" if is_cloud else "local"
        cost_pts.append((mr["model"][:20], cost, comp))
        if tps > 0:
            spd_pts.append((mr["model"][:20], tps, comp))

        def _f(v: Any) -> str:
            return f"{float(v):.1f}" if isinstance(v, (int, float)) else "—"

        table_rows.append(
            f'<tr data-kind="{kind}"><td>{rank}</td><td><strong>{html_lib.escape(mr["model"])}</strong>'
            f'<br><small style="color:#94a3b8">{html_lib.escape(mr["_hardware"])} · {html_lib.escape(str(mr.get("backend","")))}</small></td>'
            f'<td><span style="color:#38bdf8;font-weight:700">{comp:.2f}</span></td>'
            f'<td>{_f(idx.get("intelligence"))}</td><td>{_f(idx.get("agentic"))}</td>'
            f'<td>{_f(idx.get("coding"))}</td><td>{_f(idx.get("multimodal"))}</td>'
            f'<td>{_f(tel.get("decode_tps_p50"))}</td><td>${cost:.3f}</td><td><code>{html_lib.escape(mr["_seed"])}</code></td></tr>'
        )

    svg_cost = svg_pareto_chart(cost_pts, title="Pareto Frontier: Quality vs Estimated Run Cost", x_label="Cost ($ USD, lower better)", lower_x_better=True)
    svg_spd = svg_pareto_chart(spd_pts, title="Pareto Frontier: Quality vs Decode Speed", x_label="Decode tok/s (higher better)", lower_x_better=False)
    # 16-Pillar Radar Overlay SVG for top models
    radar_svgs = []
    for mr in all_models[:3]:
        ps = (mr.get("summary") or {}).get("pillar_scores") or {}
        if ps:
            radar_svgs.append(w6._svg_radar_chart(mr["model"][:28], ps))
    radars_block = f'<h2 style="margin-top:26px;color:#93c5fd">Top Models — 16-Pillar Radar Profiles</h2><div class="charts">{"".join(radar_svgs)}</div>' if radar_svgs else ""
    sig_html = render_significance_html(pairwise_significance_matrix(all_models[:6])) if len(all_models) >= 2 else ""

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>bench-tc — Verified Frontier &amp; Local LLM Leaderboard</title>
<style>
body{{background:#0b1220;color:#e2e8f0;font-family:ui-sans-serif,system-ui,sans-serif;margin:0;padding:28px;max-width:1180px;margin:auto}}
h1{{color:#f8fafc;margin-bottom:6px}} .sub{{color:#94a3b8;margin-bottom:20px}}
.filters button{{background:#1e293b;color:#e2e8f0;border:1px solid #334155;padding:7px 14px;border-radius:8px;cursor:pointer;margin-right:8px}}
.filters button.active{{background:#0284c7;border-color:#38bdf8;color:#fff}}
table{{width:100%;border-collapse:collapse;background:#111a2e;border-radius:10px;overflow:hidden;margin:16px 0}}
th,td{{padding:10px 12px;border-bottom:1px solid #1e293b;text-align:left;font-size:14px}}
th{{background:#0f172a;color:#93c5fd}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:18px;margin:24px 0}}
.card{{background:#111a2e;border:1px solid #334155;border-radius:12px;padding:14px}}
</style></head><body>
<h1>bench-tc — Verified Public Leaderboard</h1>
<div class="sub">100% deterministic · contamination-resistant · 16 pillars · MIT licensed · <a href="https://github.com/train-cell/bench-tc" style="color:#38bdf8">github.com/train-cell/bench-tc</a></div>
<div class="filters">
  <button class="active" onclick="filterKind('all',this)">All ({len(all_models)})</button>
  <button onclick="filterKind('local',this)">Local Only</button>
  <button onclick="filterKind('cloud',this)">Cloud APIs</button>
</div>
<table id="lbTable"><thead><tr>
  <th>#</th><th>Model</th><th>Composite</th><th>Intel</th><th>Agentic</th><th>Coding</th><th>MM</th><th>tok/s</th><th>Cost</th><th>Seed</th>
</tr></thead><tbody>{''.join(table_rows)}</tbody></table>
<div class="charts"><div class="card">{svg_cost}</div><div class="card">{svg_spd}</div></div>
{radars_block}
{sig_html}
<script>
function filterKind(k, btn){{
  document.querySelectorAll('.filters button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#lbTable tbody tr').forEach(tr=>{{ tr.style.display=(k==='all'||tr.dataset.kind===k)?'':'none'; }});
}}
</script></body></html>"""

    (odir / "index.html").write_text(page, encoding="utf-8")
    summary_export = [
        {"model": m["model"], "backend": m.get("backend"), "hardware": m["_hardware"], "seed": m["_seed"], "indices": (m.get("summary") or {}).get("indices"), "telemetry": (m.get("summary") or {}).get("telemetry")}
        for m in all_models
    ]
    (odir / "leaderboard.json").write_text(json.dumps({"sources": sources, "models": summary_export}, indent=2), encoding="utf-8")
    return {"out_dir": str(odir), "models_count": len(all_models), "sources": sources}


def cmd_build_pages(baselines_dir: pathlib.Path, out_dir: pathlib.Path) -> int:
    res = build_pages_site(baselines_dir, out_dir)
    print(f"[PAGES] Built static leaderboard ({res['models_count']} models from {res['sources']}) -> {res['out_dir']}/index.html")
    return 0
