"""
Protocol-Grouped Editorial Static Leaderboard Site Builder (`bench-tc build-pages`, ID-01, v2).

Fixes all audit issues:
  - Editorial light theme matching `editorial_report.py` (`#fcfcf8`, `#142734`, `#00634f`, `#112e3e`, responsive, EL+EN friendly, zero CDN).
  - Displays `protocol_version` and `scored/planned` coverage on EVERY row.
  - Ranks ONLY within compatible protocol tracks (separating `multimodal`, `tools`, and `text_only` tracks).
  - Isolates legacy `2.0.0-wave1` / unversioned historical runs into a separate Legacy Archive section so they NEVER distort current certified tracks!
  - Preserves exact `0.0` numeric scores (`<td>0.0</td>`) distinctly from `N/A`.
"""
from __future__ import annotations

import collections
import html as html_lib
import json
import pathlib
from typing import Any, Dict, List

from bench_tc import runner as w6
from bench_tc.core.schema import PROTOCOL_VERSION
from bench_tc.core.stats import pairwise_significance_matrix
from bench_tc.reports.editorial_report import _svg_editorial_radar
from bench_tc.reports.pareto import render_significance_html, svg_pareto_chart


def _infer_track(mr: Dict[str, Any], proto: str) -> str:
    if proto.startswith("2.") or proto == "legacy_unversioned":
        return "legacy_archive"
    idx = (mr.get("summary") or {}).get("indices") or {}
    if idx.get("multimodal") is not None:
        return "multimodal_full"
    if idx.get("agentic") is not None:
        return "tools_and_text"
    return "text_only"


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
        proto = str(doc.get("protocol_version") or doc.get("version") or "legacy_unversioned")
        for mr in doc.get("models") or []:
            if not mr.get("summary") and mr.get("tasks"):
                mr["summary"] = w6.compute_all_indices(mr["tasks"])
            mr_copy = dict(mr)
            mr_copy["_source"] = bf.name
            mr_copy["_hardware"] = hw_s
            mr_copy["_seed"] = str(doc.get("seed_label") or doc.get("seed") or "42")
            mr_copy["_protocol_version"] = proto
            mr_copy["_track"] = _infer_track(mr_copy, proto)
            all_models.append(mr_copy)

    by_track: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for mr in all_models:
        by_track[mr["_track"]].append(mr)
    def _track_sort_key(rec: Dict[str, Any]) -> float:
        c = ((rec.get("summary") or {}).get("indices") or {}).get("composite")
        return -float(c) if isinstance(c, (int, float)) else 1.0

    for trk in by_track:
        by_track[trk].sort(key=_track_sort_key)

    track_meta = [
        ("multimodal_full", "Track A · Full Multimodal + Tools + Text"),
        ("tools_and_text", "Track B · Tools + Text (No Vision)"),
        ("text_only", "Track C · Text-Only Evaluation"),
        ("legacy_archive", "Legacy Protocol Archive (Isolated — Not Ranked Against Current Protocol)"),
    ]

    cost_pts = []
    spd_pts = []

    def _f(v: Any) -> str:
        return f"{float(v):.1f}" if isinstance(v, (int, float)) else "N/A"

    track_sections_html: List[str] = []
    for t_key, t_title in track_meta:
        items = by_track.get(t_key) or []
        if not items:
            continue
        rows = []
        for rank, mr in enumerate(items, 1):
            summ = mr.get("summary") or {}
            idx = summ.get("indices") or {}
            tel = summ.get("telemetry") or {}
            cov = summ.get("coverage") or {}
            comp_v = idx.get("composite")
            comp_str = f"{float(comp_v):.2f}" if isinstance(comp_v, (int, float)) else "N/A"
            raw_cost = tel.get("total_cost_usd") if tel.get("total_cost_usd") is not None else tel.get("estimated_cost_usd")
            cost = float(raw_cost or 0.0)
            tps = float(tel.get("decode_tps_p50") or 0.0)
            is_cloud = str(mr.get("backend", "")).startswith("frontier_")
            kind = "cloud" if is_cloud else "local"
            if t_key != "legacy_archive" and isinstance(comp_v, (int, float)):
                cost_pts.append((mr["model"][:20], cost, float(comp_v)))
                if tps > 0:
                    spd_pts.append((mr["model"][:20], tps, float(comp_v)))
            scored_n = summ.get("scored_tasks", len([t for t in (mr.get("tasks") or []) if t.get("pass_at_1") is not None]))
            planned_n = cov.get("planned_tasks", len(mr.get("tasks") or []))
            rows.append(
                f'<tr data-kind="{kind}"><td>{rank}</td><td><strong>{html_lib.escape(mr["model"])}</strong>'
                f'<br><small class="muted">{html_lib.escape(mr["_hardware"])} · {html_lib.escape(str(mr.get("backend","")))}</small></td>'
                f'<td><code>{html_lib.escape(mr["_protocol_version"])}</code></td>'
                f'<td>{scored_n}/{planned_n}</td>'
                f'<td><strong>{comp_str}</strong></td>'
                f'<td>{_f(idx.get("intelligence"))}</td><td>{_f(idx.get("agentic"))}</td>'
                f'<td>{_f(idx.get("coding"))}</td><td>{_f(idx.get("multimodal"))}</td>'
                f'<td>{_f(tel.get("decode_tps_p50"))}</td><td>${cost:.3f}</td><td><code>{html_lib.escape(mr["_seed"])}</code></td></tr>'
            )
        legacy_note = (
            '<p class="warn-note">Historical protocol entries are preserved transparently for reproducibility and strictly isolated from current protocol rankings.</p>'
            if t_key == "legacy_archive"
            else ""
        )
        track_sections_html.append(
            f'<section class="track-sec"><h2>{html_lib.escape(t_title)} ({len(items)})</h2>{legacy_note}'
            f'<div class="table-scroll"><table class="lbTable"><thead><tr>'
            f'<th>#</th><th>Model</th><th>Protocol</th><th>Scored/Plan</th><th>Composite</th>'
            f'<th>Intel</th><th>Agentic</th><th>Coding</th><th>MM</th><th>tok/s</th><th>Cost</th><th>Seed</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>'
        )

    non_legacy = [m for m in all_models if m["_track"] != "legacy_archive"]
    non_legacy.sort(key=lambda m: -float(((m.get("summary") or {}).get("indices") or {}).get("composite") or 0.0))

    svg_cost = svg_pareto_chart(cost_pts, title="Pareto Frontier: Quality vs Estimated Run Cost", x_label="Cost ($ USD, lower better)", lower_x_better=True) if cost_pts else ""
    svg_spd = svg_pareto_chart(spd_pts, title="Pareto Frontier: Quality vs Decode Speed", x_label="Decode tok/s (higher better)", lower_x_better=False) if spd_pts else ""
    radar_src = non_legacy[:3] if non_legacy else all_models[:3]
    radar_title = "Top Models — 16-Pillar Radar Profiles" if non_legacy else "Legacy Archive — 16-Pillar Radar Profiles (Historical Reference)"
    radar_svgs = [_svg_editorial_radar(mr["model"][:28], (mr.get("summary") or {}).get("pillar_scores") or {}) for mr in radar_src if (mr.get("summary") or {}).get("pillar_scores")]
    radars_block = f'<h2>{radar_title}</h2><div class="charts">{"".join(radar_svgs)}</div>' if radar_svgs else ""
    sig_html = render_significance_html(pairwise_significance_matrix(non_legacy[:6])) if len(non_legacy) >= 2 else ""

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>bench-tc — Protocol-Grouped Public Leaderboard</title>
<style>
:root{{--bg:#fcfcf8;--surface:#f4f3ec;--card:#fff;--ink:#142734;--muted:#4a5d6a;--accent:#00634f;--navy:#112e3e;--rule:#d6d8d2}}
*{{box-sizing:border-box}}
body{{background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;margin:0;padding:24px 18px;max-width:1220px;margin:auto;line-height:1.5}}
h1{{color:var(--navy);margin:0 0 6px;font-size:clamp(22px,3vw,32px)}}
h2{{color:var(--navy);font-size:18px;margin:24px 0 8px;border-bottom:1px solid var(--rule);padding-bottom:5px}}
.sub,.muted{{color:var(--muted);font-size:13.5px}}
.warn-note{{background:#fef3c7;color:#78350f;border:1px solid #f59e0b;border-radius:8px;padding:8px 12px;font-size:13px}}
.filters{{margin:14px 0}}
.filters button{{background:var(--card);color:var(--ink);border:1px solid var(--rule);padding:6px 14px;border-radius:6px;cursor:pointer;margin-right:8px;font-weight:600}}
.filters button.active{{background:var(--navy);border-color:var(--navy);color:#fcfcf8}}
.table-scroll{{width:100%;overflow-x:auto;border:1px solid var(--rule);border-radius:10px;background:var(--card)}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 10px;border-bottom:1px solid var(--rule);text-align:left;white-space:nowrap}}
th{{background:var(--surface);color:var(--navy)}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px;margin:20px 0}}
.card,.radar-card{{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:14px}}
</style></head><body>
<h1>bench-tc — Verified Protocol-Grouped Leaderboard</h1>
<div class="sub">Current Protocol <code>{html_lib.escape(PROTOCOL_VERSION)}</code> · Ranked strictly within compatible protocol &amp; capability tracks · <a href="https://github.com/train-cell/bench-tc" style="color:var(--accent)">github.com/train-cell/bench-tc</a></div>
<div class="filters">
  <button class="active" onclick="filterKind('all',this)">All ({len(all_models)})</button>
  <button onclick="filterKind('local',this)">Local Only</button>
  <button onclick="filterKind('cloud',this)">Cloud APIs</button>
</div>
{"".join(track_sections_html) or '<p class="muted">No baseline JSON files found.</p>'}
<div class="charts">{f'<div class="card">{svg_cost}</div>' if svg_cost else ''}{f'<div class="card">{svg_spd}</div>' if svg_spd else ''}</div>
{radars_block}
{sig_html}
<script>
function filterKind(k, btn){{
  document.querySelectorAll('.filters button').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.lbTable tbody tr').forEach(tr=>{{ tr.style.display=(k==='all'||tr.dataset.kind===k)?'':'none'; }});
}}
</script></body></html>"""

    (odir / "index.html").write_text(page, encoding="utf-8")
    summary_export = [
        {
            "model": m["model"],
            "backend": m.get("backend"),
            "protocol_version": m["_protocol_version"],
            "track": m["_track"],
            "hardware": m["_hardware"],
            "seed": m["_seed"],
            "indices": (m.get("summary") or {}).get("indices"),
            "telemetry": (m.get("summary") or {}).get("telemetry"),
        }
        for m in all_models
    ]
    (odir / "leaderboard.json").write_text(
        json.dumps({"protocol_version": PROTOCOL_VERSION, "sources": sources, "tracks": {k: len(v) for k, v in by_track.items()}, "models": summary_export}, indent=2),
        encoding="utf-8",
    )
    return {"out_dir": str(odir), "models_count": len(all_models), "sources": sources, "tracks": {k: len(v) for k, v in by_track.items()}}


def cmd_build_pages(baselines_dir: pathlib.Path, out_dir: pathlib.Path) -> int:
    res = build_pages_site(baselines_dir, out_dir)
    print(f"[PAGES] Built protocol-grouped editorial leaderboard ({res['models_count']} models, tracks={res['tracks']}) -> {res['out_dir']}/index.html")
    return 0
