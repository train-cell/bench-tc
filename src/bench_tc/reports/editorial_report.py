"""
Editorial Static Local HTML Report for bench-tc (Section D — UI v2).

Visual & accessibility contract (aligned with bench-tc editorial design system):
  - Palette: paper `#fcfcf8`, surface `#f4f3ec`, ink `#142734`, muted `#4a5d6a`,
    teal `#00634f`, navy `#112e3e`, rust `#a43a24`, rule `#d6d8d2`.
  - Max-width `1220px`, sticky `244px` numbered navigation sidebar with live
    active-section highlighting, collapsing cleanly to single-column at `<=850px`,
    readable at `360px` without horizontal page overflow (local horizontal scroll
    on wide tables & pill nav).
  - Keyboard focus outlines, skip-to-content link, ARIA labels,
    `@media (prefers-reduced-motion: reduce)`, and crisp `@media print`.
  - Built-in offline Greek (`EL`) + English (`EN`) language switch (zero CDN!).
  - 3 Structured Screens:
      01. Decision, Paired 95% CI & Coverage (never declares fake winner on CI crossing 0)
      02. 16-Pillar Breakdown, Paired Deltas & Interactive Task / Trace Diff Explorer
      03. Latency, Memory, Cost, Reliability, Pareto/Radar SVGs & Reproducibility
"""
from __future__ import annotations

import datetime
import html as html_lib
import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Tuple

from bench_tc.core.comparison import compare_models
from bench_tc.core.stats import pairwise_significance_matrix
from bench_tc.reports.interactive_spa import render_interactive_spa_section
from bench_tc.reports.pareto import svg_pareto_chart

ALL_16_PILLARS: Tuple[str, ...] = tuple(f"p{i:02d}" for i in range(1, 17))
PILLAR_LABELS: Dict[str, Tuple[str, str]] = {
    "p01": ("P01 Coding", "P01 Κώδικας"),
    "p02": ("P02 Math", "P02 Μαθηματικά"),
    "p03": ("P03 STEM", "P03 Επιστήμες"),
    "p04": ("P04 Instruction", "P04 Οδηγίες"),
    "p05": ("P05 Tools", "P05 Εργαλεία"),
    "p06": ("P06 Long Ctx", "P06 Μεγάλο Πλαίσιο"),
    "p07": ("P07 Logic", "P07 Λογική"),
    "p08": ("P08 Greek", "P08 Ελληνικά"),
    "p09": ("P09 Terminal", "P09 Τερματικό"),
    "p10": ("P10 Stateful/MCP", "P10 Συναλλαγές/MCP"),
    "p11": ("P11 Search/RAG", "P11 Αναζήτηση/RAG"),
    "p12": ("P12 Work/Office", "P12 Γραφείο/Έγγραφα"),
    "p13": ("P13 Security", "P13 Ασφάλεια"),
    "p14": ("P14 Planning", "P14 Σχεδιασμός"),
    "p15": ("P15 Multimodal", "P15 Πολυτροπικά"),
    "p16": ("P16 Memory", "P16 Μνήμη"),
}


def _fmt(v: Any, dec: int = 2, suffix: str = "") -> str:
    if isinstance(v, (int, float)) and not math.isnan(float(v)):
        return f"{float(v):.{dec}f}{suffix}"
    return "N/A"


def _svg_ci_zero_bar(delta: Optional[float], ci95: Optional[Tuple[float, float]], label_a: str, label_b: str) -> str:
    """Clean editorial horizontal 95% CI bar around 0 in SVG (zero external libs)."""
    if delta is None or ci95 is None:
        return '<div class="empty-note">Insufficient paired tasks for 95% CI calculation.</div>'
    lo, hi = float(ci95[0]), float(ci95[1])
    span = max(3.5, abs(lo) + 0.8, abs(hi) + 0.8, abs(delta) + 0.8)
    w, h = 680, 128
    pad_l, pad_r = 44, 44
    plot_w = w - pad_l - pad_r

    def _x(val: float) -> float:
        return pad_l + ((val + span) / (2.0 * span)) * plot_w

    x0 = _x(0.0)
    xlo = _x(lo)
    xhi = _x(hi)
    xd = _x(delta)
    crosses = lo <= 0.0 <= hi
    dot_col = "#b45309" if crosses else ("#00634f" if delta > 0 else "#a43a24")
    ticks = []
    step = max(1, int(round(span / 3.0)))
    for t in range(-step * 3, step * 3 + 1, step):
        if -span <= t <= span:
            tx = _x(float(t))
            ticks.append(
                f'<line x1="{tx:.1f}" y1="42" x2="{tx:.1f}" y2="76" stroke="{"#142734" if t == 0 else "#d6d8d2"}" stroke-width="{"2" if t == 0 else "1"}"/>'
                f'<text x="{tx:.1f}" y="96" text-anchor="middle" fill="#4a5d6a" font-family="ui-monospace,monospace" font-size="11">{t:+d}</text>'
            )
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Composite difference 95% confidence interval" '
        f'style="width:100%;max-width:680px;height:auto;display:block">'
        f'<text x="{pad_l}" y="20" fill="#4a5d6a" font-size="11" font-family="ui-monospace,monospace">Δ = B − A ({html_lib.escape(label_b[:22])} − {html_lib.escape(label_a[:22])})</text>'
        f'<line x1="{pad_l}" y1="59" x2="{w - pad_r}" y2="59" stroke="#d6d8d2" stroke-width="2"/>'
        f'{"".join(ticks)}'
        f'<line x1="{xlo:.1f}" y1="59" x2="{xhi:.1f}" y2="59" stroke="#112e3e" stroke-width="6" stroke-linecap="round"/>'
        f'<line x1="{xlo:.1f}" y1="49" x2="{xlo:.1f}" y2="69" stroke="#112e3e" stroke-width="2.5"/>'
        f'<line x1="{xhi:.1f}" y1="49" x2="{xhi:.1f}" y2="69" stroke="#112e3e" stroke-width="2.5"/>'
        f'<circle cx="{xd:.1f}" cy="59" r="8" fill="{dot_col}" stroke="#fcfcf8" stroke-width="2.5"/>'
        f'<text x="{xd:.1f}" y="36" text-anchor="middle" fill="{dot_col}" font-family="ui-monospace,monospace" font-size="12" font-weight="700">{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]</text>'
        f'<text x="{x0:.1f}" y="116" text-anchor="middle" fill="#4a5d6a" font-size="11">0 = parity · {"CI crosses 0 (uncertain)" if crosses else "CI excludes 0"}</text>'
        f'</svg>'
    )


def _svg_editorial_radar(title: str, pillar_scores: Dict[str, Optional[float]]) -> str:
    """Crisp editorial light-background 16-pillar radar chart (N/A visually marked at dashed center)."""
    cx, cy, radius = 175, 170, 112
    n = len(ALL_16_PILLARS)
    rings = "".join(
        f'<circle cx="{cx}" cy="{cy}" r="{radius * pct / 100.0:.1f}" fill="none" stroke="#d6d8d2" stroke-dasharray="3,3"/>'
        for pct in (25, 50, 75, 100)
    )
    axes = []
    pts = []
    na_markers = []
    for i, pid in enumerate(ALL_16_PILLARS):
        ang = -math.pi / 2 + (2 * math.pi * i / n)
        x_end = cx + radius * math.cos(ang)
        y_end = cy + radius * math.sin(ang)
        lx = cx + (radius + 20) * math.cos(ang)
        ly = cy + (radius + 20) * math.sin(ang) + 4
        axes.append(f'<line x1="{cx}" y1="{cy}" x2="{x_end:.1f}" y2="{y_end:.1f}" stroke="#d6d8d2" stroke-width="1"/>')
        axes.append(f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#4a5d6a" font-size="9.5" font-family="ui-monospace,monospace" text-anchor="middle">{pid.upper()}</text>')
        val = pillar_scores.get(pid)
        if isinstance(val, (int, float)):
            vr = radius * (float(val) / 100.0)
            pts.append(f"{cx + vr * math.cos(ang):.1f},{cy + vr * math.sin(ang):.1f}")
        else:
            pts.append(f"{cx:.1f},{cy:.1f}")
            na_markers.append(f'<circle cx="{x_end:.1f}" cy="{y_end:.1f}" r="3" fill="#a43a24" opacity="0.65"/>')
    poly = f'<polygon points="{" ".join(pts)}" fill="rgba(0,99,79,0.16)" stroke="#00634f" stroke-width="2"/>'
    return (
        f'<div class="radar-card"><h4>{html_lib.escape(title[:36])}</h4>'
        f'<svg viewBox="0 0 350 340" width="310" height="300" role="img" aria-label="16-pillar profile for {html_lib.escape(title[:36])}">'
        f'{rings}{"".join(axes)}{poly}{"".join(na_markers)}</svg></div>'
    )


def _sort_comp_key(rec: Dict[str, Any]) -> float:
    c = ((rec.get("summary") or {}).get("indices") or {}).get("composite")
    return -float(c) if isinstance(c, (int, float)) else 1.0


def render_editorial_report_html(
    run_id: str,
    model_reports: List[Dict[str, Any]],
    hw: Dict[str, Any],
    *,
    version: str = "5.0.0",
    seed_label: str = "42",
    manifest_hash: str = "",
) -> str:
    """Render complete zero-CDN editorial static HTML report (EL+EN, responsive 360/768/1440px)."""
    ranked = sorted(model_reports, key=_sort_comp_key)

    # Top paired comparison when >=2 models exist (B = #1 candidate, A = #2 baseline)
    top_cmp = None
    if len(ranked) >= 2:
        try:
            top_cmp = compare_models(ranked[1], ranked[0], resamples=4000, seed=42)
        except Exception:
            top_cmp = None

    # Decision banner (Screen 1)
    if top_cmp is not None:
        vc = top_cmp.verdict_code.value
        badge_cls = "badge-good" if vc in ("b_superior", "a_superior") else ("badge-warn" if vc == "uncertain" else "badge-muted")
        decision_html = f"""
        <div class="verdict-card">
          <div class="verdict-top">
            <span class="badge {badge_cls}" data-en="{html_lib.escape(top_cmp.verdict_en)}" data-el="{html_lib.escape(top_cmp.verdict_el)}">{html_lib.escape(top_cmp.verdict_en)}</span>
            <span class="mono-meta">Δ = B − A · {top_cmp.coverage['base_tasks']} base tasks × {top_cmp.coverage['n_seeds']} seed(s) = {top_cmp.coverage['weighted_rows']} pairs</span>
          </div>
          <h2 class="verdict-title" data-en="{html_lib.escape(top_cmp.reason_en)}" data-el="{html_lib.escape(top_cmp.reason_el)}">{html_lib.escape(top_cmp.reason_en)}</h2>
          <div class="ci-wrap">{_svg_ci_zero_bar(top_cmp.delta, (top_cmp.ci_95[0], top_cmp.ci_95[1]) if top_cmp.ci_95 and len(top_cmp.ci_95) == 2 else None, top_cmp.model_a, top_cmp.model_b)}</div>
        </div>
        """
    elif ranked:
        top = ranked[0]
        ind0 = (top.get("summary") or {}).get("indices") or {}
        cov0 = (top.get("summary") or {}).get("coverage") or {}
        decision_html = f"""
        <div class="verdict-card">
          <div class="verdict-top">
            <span class="badge badge-muted" data-en="Single-Model Profile" data-el="Προφίλ Ενός Μοντέλου">Single-Model Profile</span>
            <span class="mono-meta">{cov0.get('scored_tasks', top['summary'].get('scored_tasks', 0))} scored / {cov0.get('planned_tasks', len(top.get('tasks') or []))} planned · {cov0.get('pillars_scored_16', 0)}/16 pillars</span>
          </div>
          <h2 class="verdict-title">{html_lib.escape(str(top['model']))} — Composite {_fmt(ind0.get('composite'))}</h2>
          <p class="muted" data-en="Add a second run with bench-tc compare to compute paired 95% confidence intervals and McNemar verdicts." data-el="Σύγκρινε με δεύτερο run μέσω bench-tc compare για συζευγμένο 95% CI και έλεγχο McNemar.">Add a second run with <code>bench-tc compare</code> to compute paired 95% confidence intervals and McNemar verdicts.</p>
        </div>
        """
    else:
        decision_html = '<div class="verdict-card"><p class="muted">No scored models in this run.</p></div>'

    # Top KPI cards for Screen 1
    kpi_cards = []
    if ranked:
        top = ranked[0]
        ind = (top.get("summary") or {}).get("indices") or {}
        cov = (top.get("summary") or {}).get("coverage") or {}
        tel = (top.get("summary") or {}).get("telemetry") or {}
        pillars_scored_n = cov.get("pillars_scored_16")
        if pillars_scored_n is None:
            ps0 = (top.get("summary") or {}).get("pillar_scores") or {}
            pillars_scored_n = sum(1 for pid in ALL_16_PILLARS if ps0.get(pid) is not None)
        kpis = [
            ("Composite (45/40/15)", "Composite (45/40/15)", _fmt(ind.get("composite")), f"{pillars_scored_n}/16 pillars", f"{pillars_scored_n}/16 πυλώνες"),
            ("Intelligence (P01–P08)", "Νοημοσύνη (P01–P08)", _fmt(ind.get("intelligence")), "Weighted 8 pillars", "Σταθμισμένοι 8 πυλώνες"),
            ("Agentic (P09–P14, P16)", "Agentic (P09–P14, P16)", _fmt(ind.get("agentic")), "Equal-weighted 7 pillars", "Ισοβαρώς 7 πυλώνες"),
            ("Multimodal (P15)", "Πολυτροπικά (P15)", _fmt(ind.get("multimodal")), "Vision / Audio gated", "Έλεγχος όρασης / ήχου"),
            ("Scored / Infra Err", "Βαθμολογημένα / Σφάλματα", f"{top['summary'].get('scored_tasks', 0)} / {top['summary'].get('infra_error_tasks', 0)}", f"Skipped: {top['summary'].get('skipped_tasks', 0)}", f"Παραλείφθηκαν: {top['summary'].get('skipped_tasks', 0)}"),
            ("Decode p50 / TTFT p50", "Ταχύτητα / TTFT p50", f"{_fmt(tel.get('decode_tps_p50'), 1, ' t/s')}", f"TTFT {_fmt(tel.get('ttft_p50_s'), 2, 's')}", f"TTFT {_fmt(tel.get('ttft_p50_s'), 2, 's')}"),
        ]
        if ind.get("p17_multi_agent") is not None:
            kpis.append(("P17 Multi-Agent (Standalone)", "P17 Πολυπρακτορικό (Εκτός)", _fmt(ind.get("p17_multi_agent")), "Outside Composite", "Εκτός Composite"))
        for en_l, el_l, val_s, sub_en, sub_el in kpis:
            kpi_cards.append(
                f'<div class="kpi"><div class="kpi-lbl" data-en="{html_lib.escape(en_l)}" data-el="{html_lib.escape(el_l)}">{html_lib.escape(en_l)}</div>'
                f'<div class="kpi-val">{html_lib.escape(val_s)}</div>'
                f'<div class="kpi-sub" data-en="{html_lib.escape(sub_en)}" data-el="{html_lib.escape(sub_el)}">{html_lib.escape(sub_en)}</div></div>'
            )

    # Leaderboard table rows (Screen 2)
    lb_rows = []
    cost_pts: List[Tuple[str, float, float]] = []
    speed_pts: List[Tuple[str, float, float]] = []
    mem_pts: List[Tuple[str, float, float]] = []
    for idx, mr in enumerate(ranked, 1):
        ind = (mr.get("summary") or {}).get("indices") or {}
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        cov = (mr.get("summary") or {}).get("coverage") or {}
        cost_usd = float(tel.get("total_cost_usd") or tel.get("estimated_cost_usd") or 0.0)
        cost_str = f"${cost_usd:.3f}" if cost_usd > 0 else "$0.00 (local)"
        vram = float(tel.get("peak_vram_gb") or 0.0)
        if isinstance(ind.get("composite"), (int, float)):
            c_val = float(ind["composite"])
            cost_pts.append((mr["model"][:24], cost_usd, c_val))
            if isinstance(tel.get("decode_tps_p50"), (int, float)) and float(tel["decode_tps_p50"]) > 0:
                speed_pts.append((mr["model"][:24], float(tel["decode_tps_p50"]), c_val))
            if vram > 0:
                mem_pts.append((mr["model"][:24], vram, c_val))
        lb_rows.append(
            f"<tr><td>{idx}</td><td><code>{html_lib.escape(str(mr['model']))}</code></td>"
            f"<td>{html_lib.escape(str(mr.get('backend', '—')))}</td>"
            f"<td><strong>{_fmt(ind.get('composite'))}</strong></td>"
            f"<td>{_fmt(ind.get('intelligence'))}</td><td>{_fmt(ind.get('agentic'))}</td>"
            f"<td>{_fmt(ind.get('coding'))}</td><td>{_fmt(ind.get('multimodal'))}</td>"
            f"<td>{_fmt(ind.get('pass_at_k'))}</td><td>{_fmt(ind.get('pass_pow_k'))}</td>"
            f"<td>{mr['summary'].get('scored_tasks', 0)}/{cov.get('planned_tasks', len(mr.get('tasks') or []))}</td>"
            f"<td>{_fmt(tel.get('decode_tps_p50'), 1)}</td><td>{_fmt(tel.get('ttft_p50_s'), 2, 's')}</td>"
            f"<td>{vram:.1f} GB</td><td>{cost_str}</td><td>{_fmt(tel.get('thinking_truncation_rate'), 1, '%')}</td></tr>"
        )

    # Pillar breakdown + paired delta table (Screen 2)
    pillar_rows = []
    for pid in ALL_16_PILLARS:
        en_lbl, el_lbl = PILLAR_LABELS.get(pid, (pid.upper(), pid.upper()))
        cells = []
        for mr in ranked[:6]:
            ps = (mr.get("summary") or {}).get("pillar_scores") or {}
            v = ps.get(pid)
            cell_txt = _fmt(v, 1) if v is not None else '<span class="na-pill">N/A</span>'
            cells.append(f"<td>{cell_txt}</td>")
        delta_cell = ""
        if top_cmp is not None:
            pd = (top_cmp.pillar_deltas or {}).get(pid) or {}
            dv = pd.get("delta")
            if isinstance(dv, (int, float)):
                cls = "delta-pos" if dv > 0.5 else ("delta-neg" if dv < -0.5 else "delta-flat")
                delta_cell = f'<td class="{cls}">{dv:+.1f}</td>'
            else:
                delta_cell = '<td><span class="na-pill">N/A</span></td>'
        pillar_rows.append(
            f'<tr><td data-en="{html_lib.escape(en_lbl)}" data-el="{html_lib.escape(el_lbl)}">{html_lib.escape(en_lbl)}</td>'
            + "".join(cells)
            + delta_cell
            + "</tr>"
        )
    pillar_model_headers = "".join(f"<th>{html_lib.escape(str(m['model'])[:20])}</th>" for m in ranked[:6])
    delta_header = "<th>Δ (B − A)</th>" if top_cmp is not None else ""

    # Pairwise statistical significance table (Holm adjusted; bounded to top-8 leaders for O(1) scaling on 100+ models)
    sig_scope = ranked[:8]
    sig_pairs = pairwise_significance_matrix(sig_scope) if len(sig_scope) >= 2 else []
    sig_rows_html = []
    for sp in sig_pairs[:21]:
        ci = sp.get("composite_delta_ci95") or sp.get("ci95")
        ci_s = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if isinstance(ci, (list, tuple)) and len(ci) == 2 else "N/A"
        sig_lbl = "SIGNIFICANT" if sp.get("significant_05") else "not significant"
        sig_rows_html.append(
            f"<tr><td><code>{html_lib.escape(str(sp['model_a'])[:24])}</code></td>"
            f"<td><code>{html_lib.escape(str(sp['model_b'])[:24])}</code></td>"
            f"<td>{sp.get('common_tasks', 0)}</td>"
            f"<td>{_fmt(sp.get('delta_pp'), 2)} pp</td>"
            f"<td>{ci_s}</td>"
            f"<td>{sp.get('mcnemar_p', 'N/A')}</td>"
            f"<td>{sp.get('holm_adjusted_p', sp.get('mcnemar_p', 'N/A'))}</td>"
            f"<td>{sig_lbl}</td></tr>"
        )
    sig_block = (
        '<div class="table-scroll"><table><thead><tr>'
        '<th data-en="Model A" data-el="Μοντέλο A">Model A</th>'
        '<th data-en="Model B" data-el="Μοντέλο B">Model B</th>'
        '<th data-en="Shared n" data-el="Κοινά n">Shared n</th>'
        '<th data-en="Δ Simple" data-el="Απλή Δ">Δ Simple</th>'
        '<th>95% CI</th><th>McNemar p</th><th>Holm p</th>'
        '<th data-en="Result" data-el="Αποτέλεσμα">Result</th></tr></thead>'
        f'<tbody>{"".join(sig_rows_html)}</tbody></table></div>'
        if sig_rows_html else '<p class="muted" data-en="Single-model run (pairwise statistics appear with ≥2 models)." data-el="Εκτέλεση ενός μοντέλου (στατιστικά ζευγών εμφανίζονται με ≥2 μοντέλα).">Single-model run (pairwise statistics appear with ≥2 models).</p>'
    )

    # Disagreement drilldown summary (Screen 2) when >=2 models compared
    disagree_html = ""
    if top_cmp is not None and top_cmp.disagreements:
        bw = list(top_cmp.disagreements.get("b_wins") or [])[:10]
        aw = list(top_cmp.disagreements.get("a_wins") or [])[:10]
        bw_tags = " ".join(f'<span class="na-pill"><code>{html_lib.escape(str(x.get("task_id") or ""))}</code></span>' for x in bw) or '<span class="muted">—</span>'
        aw_tags = " ".join(f'<span class="na-pill"><code>{html_lib.escape(str(x.get("task_id") or ""))}</code></span>' for x in aw) or '<span class="muted">—</span>'
        disagree_html = (
            '<div class="verdict-card" style="border-left-color:var(--navy)">'
            f'<div class="mono-meta" data-en="PAIRED TASK DISAGREEMENTS (TOP {len(bw)} B WINS · TOP {len(aw)} A WINS)" '
            f'data-el="ΔΙΑΦΩΝΙΕΣ ΣΕ ΚΟΙΝΑ TASKS ({len(bw)} ΝΙΚΕΣ B · {len(aw)} ΝΙΚΕΣ A)">'
            f'PAIRED TASK DISAGREEMENTS ({len(bw)} B WINS · {len(aw)} A WINS)</div>'
            f'<div style="margin-top:8px"><strong class="delta-pos">{html_lib.escape(top_cmp.model_b[:26])} &gt; {html_lib.escape(top_cmp.model_a[:26])}:</strong> {bw_tags}</div>'
            f'<div style="margin-top:6px"><strong class="delta-neg">{html_lib.escape(top_cmp.model_a[:26])} &gt; {html_lib.escape(top_cmp.model_b[:26])}:</strong> {aw_tags}</div>'
            '</div>'
        )

    # Telemetry & Failure Breakdown table (Screen 3)
    rel_rows: List[str] = []
    for mr in ranked[:8]:
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        meta = mr.get("metadata") or {}
        rev = str(meta.get("model_revision") or meta.get("quantization") or "—")
        tasks_m = list(mr.get("tasks") or [])
        n_infra = int((mr.get("summary") or {}).get("infra_error_tasks") or 0)
        n_to = sum(1 for t in tasks_m if "timeout" in str(t.get("failure_reason") or "").lower())
        n_tr = sum(1 for t in tasks_m if "trunc" in str(t.get("failure_reason") or "").lower() or int(t.get("truncated_thinking_turns") or 0) > 0)
        n_wa = sum(1 for t in tasks_m if t.get("pass_at_1") == 0.0 and "timeout" not in str(t.get("failure_reason") or "").lower())
        rel_rows.append(
            f"<tr><td><code>{html_lib.escape(str(mr['model'])[:28])}</code></td>"
            f"<td>{html_lib.escape(rev[:18])}</td>"
            f"<td>{_fmt(tel.get('ttft_p50_s'), 2, 's')} / {_fmt(tel.get('ttft_p95_s'), 2, 's')}</td>"
            f"<td>{_fmt(tel.get('prefill_tps_p50'), 1)} / {_fmt(tel.get('decode_tps_p50'), 1)}</td>"
            f"<td>{n_wa}</td><td>{n_tr}</td><td>{n_to}</td><td>{n_infra}</td></tr>"
        )
    rel_block = (
        '<div class="table-scroll"><table><thead><tr>'
        '<th data-en="Model" data-el="Μοντέλο">Model</th>'
        '<th data-en="Quant / Rev" data-el="Quant / Έκδοση">Quant / Rev</th>'
        '<th>TTFT p50 / p95</th><th>Prefill / Decode (t/s)</th>'
        '<th data-en="Wrong" data-el="Λάθη">Wrong</th>'
        '<th data-en="Truncated" data-el="Περικοπή">Truncated</th>'
        '<th data-en="Timeouts" data-el="Timeouts">Timeouts</th>'
        '<th data-en="Infra Err" data-el="Σφάλματα Υποδ.">Infra Err</th>'
        f'</tr></thead><tbody>{"".join(rel_rows)}</tbody></table></div>'
    )

    # Charts (Screen 3): swap useless $0 cost chart for Memory/Speed when all local!
    charts_html = []
    any_nonzero_cost = any(p[1] > 0 for p in cost_pts)
    if any_nonzero_cost and cost_pts:
        charts_html.append(svg_pareto_chart(cost_pts, title="Pareto Frontier: Quality vs Estimated Run Cost", x_label="Estimated Run Cost ($ USD, lower better)", lower_x_better=True))
    elif mem_pts:
        charts_html.append(svg_pareto_chart(mem_pts, title="Pareto Frontier: Quality vs Peak Memory Footprint", x_label="Peak Memory (GB, lower better)", lower_x_better=True))
    if speed_pts:
        charts_html.append(svg_pareto_chart(speed_pts, title="Pareto Frontier: Quality vs Decode Speed", x_label="Decode Speed p50 (tok/s, higher better)", lower_x_better=False))
    radars_html = "".join(_svg_editorial_radar(str(mr["model"]), (mr.get("summary") or {}).get("pillar_scores") or {}) for mr in ranked[:8])

    repro_cmd = (
        f"bench-tc run --models {','.join(str(m['model']) for m in ranked[:3])} "
        f"--seed {str(seed_label).split()[0]} --offload-mode shared"
    )
    hw_str = f"{hw.get('chip') or hw.get('cpu') or 'Local Host'} · {hw.get('ram_gb') or 'N/A'} GB · {hw.get('macos_version') or hw.get('os') or ''}"
    spa_section = render_interactive_spa_section(model_reports)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>bench-tc v{html_lib.escape(version)} — {html_lib.escape(run_id)}</title>
<style>
:root {{
  --bg: #fcfcf8;
  --surface: #f4f3ec;
  --card: #ffffff;
  --ink: #142734;
  --muted: #4a5d6a;
  --accent: #00634f;
  --navy: #112e3e;
  --warn: #b45309;
  --bad: #a43a24;
  --rule: #d6d8d2;
  --radius: 10px;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55;
  font-size: 15px;
}}
a {{ color: var(--accent); }}
a:focus-visible, button:focus-visible, select:focus-visible, input:focus-visible {{
  outline: 2.5px solid var(--accent);
  outline-offset: 2px;
}}
.skip-link {{
  position: absolute; left: -9999px; top: 8px;
  background: var(--navy); color: #fff; padding: 8px 14px; border-radius: 6px; z-index: 100;
}}
.skip-link:focus {{ left: 12px; }}
.shell {{
  max-width: 1220px;
  margin: 0 auto;
  padding: 24px 20px 64px;
  display: grid;
  grid-template-columns: 244px minmax(0, 1fr);
  gap: 32px;
  align-items: start;
}}
.sidebar {{
  position: sticky;
  top: 20px;
  border-right: 1px solid var(--rule);
  padding-right: 20px;
}}
.brand {{ display: flex; align-items: center; gap: 10px; margin-bottom: 14px; }}
.brand-bars {{ display: flex; align-items: flex-end; gap: 3px; height: 22px; }}
.brand-bars span {{ display: block; width: 5px; background: var(--accent); border-radius: 1px; }}
.brand-bars span:nth-child(1) {{ height: 9px; }}
.brand-bars span:nth-child(2) {{ height: 15px; }}
.brand-bars span:nth-child(3) {{ height: 22px; }}
.brand-name {{ font-weight: 800; font-size: 17px; letter-spacing: -0.02em; color: var(--navy); }}
.lang-toggle {{
  display: inline-flex; border: 1px solid var(--rule); border-radius: 6px; overflow: hidden; margin-bottom: 16px;
}}
.lang-toggle button {{
  border: none; background: var(--card); color: var(--muted); padding: 5px 11px;
  font-size: 12px; font-weight: 700; cursor: pointer;
}}
.lang-toggle button.active {{ background: var(--navy); color: #fcfcf8; }}
.nav-list {{ list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 4px; }}
.nav-list a {{
  display: flex; gap: 8px; padding: 7px 10px; border-radius: 6px;
  text-decoration: none; color: var(--muted); font-size: 13.5px; font-weight: 500;
}}
.nav-list a:hover {{ background: var(--surface); color: var(--ink); }}
.nav-list a.active {{ background: var(--surface); color: var(--navy); font-weight: 700; border-left: 3px solid var(--accent); }}
.nav-num {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--accent); }}
.side-meta {{ margin-top: 20px; padding-top: 14px; border-top: 1px solid var(--rule); font-size: 12px; color: var(--muted); word-break: break-word; }}
main {{ min-width: 0; max-width: 100%; }}
.page-header {{ border-bottom: 2px solid var(--navy); padding-bottom: 16px; margin-bottom: 24px; }}
.eyebrow {{ font-family: ui-monospace, monospace; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent); font-weight: 700; }}
h1 {{ margin: 6px 0 8px; font-size: clamp(20px, 3vw, 34px); line-height: 1.15; letter-spacing: -0.02em; color: var(--navy); overflow-wrap: anywhere; word-break: break-word; }}
h2 {{ margin: 28px 0 12px; font-size: clamp(18px, 2.4vw, 21px); color: var(--navy); border-bottom: 1px solid var(--rule); padding-bottom: 6px; }}
h3 {{ margin: 18px 0 8px; font-size: 16px; color: var(--navy); }}
.muted {{ color: var(--muted); }}
.mono-meta {{ font-family: ui-monospace, monospace; font-size: 12px; color: var(--muted); overflow-wrap: anywhere; }}
.verdict-card {{
  background: var(--card); border: 1px solid var(--rule); border-left: 4px solid var(--accent);
  border-radius: var(--radius); padding: 16px 18px; margin-bottom: 20px; max-width: 100%; overflow: hidden;
}}
.verdict-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
.verdict-title {{ margin: 4px 0 12px; border: none; padding: 0; font-size: clamp(16px, 2.2vw, 20px); overflow-wrap: anywhere; }}
.ci-wrap {{ width: 100%; max-width: 100%; overflow: hidden; }}
.ci-wrap svg {{ width: 100%; max-width: 100%; height: auto; display: block; }}
.badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: 0.02em; }}
.badge-good {{ background: #e6f4ef; color: #00634f; }}
.badge-warn {{ background: #fef3c7; color: #92400e; }}
.badge-muted {{ background: var(--surface); color: var(--navy); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin: 16px 0 24px; }}
.kpi {{ background: var(--card); border: 1px solid var(--rule); border-radius: var(--radius); padding: 13px 14px; }}
.kpi-lbl {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
.kpi-val {{ font-size: 24px; font-weight: 800; color: var(--navy); margin: 4px 0 2px; font-variant-numeric: tabular-nums; }}
.kpi-sub {{ font-size: 11.5px; color: var(--muted); font-family: ui-monospace, monospace; }}
.table-scroll {{ width: 100%; overflow-x: auto; border: 1px solid var(--rule); border-radius: var(--radius); background: var(--card); margin: 12px 0 20px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }}
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
th {{ background: var(--surface); color: var(--navy); font-weight: 700; }}
.na-pill {{ display: inline-block; padding: 1px 6px; border-radius: 4px; background: var(--surface); color: var(--muted); font-family: ui-monospace, monospace; font-size: 11px; }}
.delta-pos {{ color: var(--accent); font-weight: 700; }}
.delta-neg {{ color: var(--bad); font-weight: 700; }}
.delta-flat {{ color: var(--muted); }}
.charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(280px, 100%), 1fr)); gap: 16px; margin: 16px 0; }}
.radar-card {{ background: var(--card); border: 1px solid var(--rule); border-radius: var(--radius); padding: 14px; text-align: center; max-width: 100%; overflow: hidden; }}
.radar-card svg {{ max-width: 100%; height: auto; }}
.radar-card h4 {{ margin: 0 0 8px; font-size: 14px; color: var(--navy); }}
.repro-box {{
  background: var(--navy); color: #f6f3eb; padding: 14px 16px; border-radius: var(--radius);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; overflow-x: auto;
  display: flex; justify-content: space-between; align-items: center; gap: 12px;
}}
.copy-btn {{ background: #00634f; color: #fff; border: none; padding: 6px 11px; border-radius: 6px; font-size: 12px; font-weight: 700; cursor: pointer; flex-shrink: 0; }}
/* Editorial overrides for embedded SPA */
.spa-explorer {{ background: var(--card) !important; border: 1px solid var(--rule) !important; color: var(--ink) !important; }}
.spa-explorer h2 {{ color: var(--navy) !important; border: none !important; }}
.spa-explorer select, .spa-explorer input {{ background: var(--bg) !important; color: var(--ink) !important; border: 1px solid var(--rule) !important; }}
.spa-explorer thead tr {{ background: var(--surface) !important; color: var(--navy) !important; }}
@media (max-width: 850px) {{
  .shell {{ grid-template-columns: minmax(0, 1fr); gap: 16px; padding: 14px 12px 48px; }}
  .sidebar {{ position: static; min-width: 0; max-width: 100%; border-right: none; border-bottom: 1px solid var(--rule); padding-right: 0; padding-bottom: 12px; }}
  .nav-list {{ flex-direction: row; overflow-x: auto; max-width: 100%; padding-bottom: 4px; }}
  .nav-list a {{ white-space: nowrap; flex-shrink: 0; }}
  .side-meta {{ display: none; }}
}}
@media (prefers-reduced-motion: reduce) {{
  html {{ scroll-behavior: auto; }}
  * {{ transition: none !important; animation: none !important; }}
}}
@media print {{
  .sidebar, .copy-btn, .spa-explorer {{ display: none !important; }}
  .shell {{ display: block; padding: 0; max-width: none; }}
  body {{ background: #fff; font-size: 11pt; }}
  .verdict-card, .kpi, .table-scroll {{ break-inside: avoid; }}
}}
</style>
</head>
<body>
<a class="skip-link" href="#main-content">Skip to content</a>
<div class="shell">
  <aside class="sidebar" aria-label="Report navigation">
    <div class="brand">
      <div class="brand-bars" aria-hidden="true"><span></span><span></span><span></span></div>
      <div class="brand-name">bench-tc</div>
    </div>
    <div class="lang-toggle" role="group" aria-label="Language switch">
      <button type="button" id="btnEn" class="active" onclick="setLang('en')">EN</button>
      <button type="button" id="btnEl" onclick="setLang('el')">EL</button>
    </div>
    <nav>
      <ul class="nav-list">
        <li><a href="#sec-decision" class="active"><span class="nav-num">01</span><span data-en="Decision & Coverage" data-el="Απόφαση & Κάλυψη">Decision &amp; Coverage</span></a></li>
        <li><a href="#sec-leaderboard"><span class="nav-num">02</span><span data-en="Leaderboard & Pillars" data-el="Κατάταξη & Πυλώνες">Leaderboard &amp; Pillars</span></a></li>
        <li><a href="#sec-explorer"><span class="nav-num">03</span><span data-en="Task Drilldown" data-el="Επιθεώρηση Tasks">Task Drilldown</span></a></li>
        <li><a href="#sec-efficiency"><span class="nav-num">04</span><span data-en="Latency, Cost & Proofs" data-el="Ταχύτητα, Κόστος & Αποδείξεις">Latency, Cost &amp; Proofs</span></a></li>
      </ul>
    </nav>
    <div class="side-meta">
      <div><strong>Run:</strong> <code>{html_lib.escape(run_id)}</code></div>
      <div><strong>Version:</strong> v{html_lib.escape(version)}</div>
      <div><strong>Seed:</strong> {html_lib.escape(str(seed_label))}</div>
      {f'<div><strong>Manifest:</strong> <code>{html_lib.escape(manifest_hash)}</code></div>' if manifest_hash else ''}
    </div>
  </aside>

  <main id="main-content">
    <header class="page-header">
      <div class="eyebrow" data-en="DETERMINISTIC LLM BENCHMARK REPORT" data-el="ΝΤΕΤΕΡΜΙΝΙΣΤΙΚΗ ΑΝΑΦΟΡΑ BENCHMARK LLM">DETERMINISTIC LLM BENCHMARK REPORT</div>
      <h1>{html_lib.escape(run_id)}</h1>
      <div class="mono-meta">{html_lib.escape(hw_str)} · Generated {datetime.datetime.now().isoformat(timespec="seconds")}</div>
    </header>

    <section id="sec-decision" aria-labelledby="h-decision">
      <h2 id="h-decision" data-en="01 · Decision, Paired CI & Coverage" data-el="01 · Απόφαση, Διάστημα Εμπιστοσύνης & Κάλυψη">01 · Decision, Paired CI &amp; Coverage</h2>
      {decision_html}
      <div class="kpi-grid">{"".join(kpi_cards)}</div>
    </section>

    <section id="sec-leaderboard" aria-labelledby="h-lb">
      <h2 id="h-lb" data-en="02 · Ranked Indices & 16-Pillar Breakdown" data-el="02 · Κατάταξη Δεικτών & Ανάλυση 16 Πυλώνων">02 · Ranked Indices &amp; 16-Pillar Breakdown</h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th>#</th><th>Model</th><th>Backend</th><th>Composite</th><th>Intel</th><th>Agentic</th><th>Coding</th><th>MM</th><th>pass@k</th><th>pass^k</th><th>Scored</th><th>Decode</th><th>TTFT</th><th>Memory</th><th>Cost</th><th>Trunc%</th></tr></thead>
          <tbody>{"".join(lb_rows)}</tbody>
        </table>
      </div>
      <h3 data-en="16-Pillar Matrix (N/A separated from 0)" data-el="Πίνακας 16 Πυλώνων (N/A διακριτό από 0)">16-Pillar Matrix (N/A separated from 0)</h3>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Pillar</th>{pillar_model_headers}{delta_header}</tr></thead>
          <tbody>{"".join(pillar_rows)}</tbody>
        </table>
      </div>
      <h3 data-en="Pairwise Statistical Tests (McNemar + Holm)" data-el="Στατιστικοί Έλεγχοι Ζευγών (McNemar + Holm)">Pairwise Statistical Tests (McNemar + Holm)</h3>
      {sig_block}
      {disagree_html}
    </section>

    <section id="sec-explorer" aria-labelledby="h-exp">
      <h2 id="h-exp" data-en="03 · Interactive Task & Trace Explorer" data-el="03 · Διαδραστική Επιθεώρηση Tasks & Traces">03 · Interactive Task &amp; Trace Explorer</h2>
      {spa_section}
    </section>

    <section id="sec-efficiency" aria-labelledby="h-eff">
      <h2 id="h-eff" data-en="04 · Efficiency Profiles & Reproducibility" data-el="04 · Προφίλ Απόδοσης & Αναπαραγωγιμότητα">04 · Efficiency Profiles &amp; Reproducibility</h2>
      <h3 data-en="Latency Tail (p50/p95) & Failure Mode Breakdown" data-el="Καθυστέρηση (p50/p95) & Κατανομή Σφαλμάτων">Latency Tail (p50/p95) &amp; Failure Mode Breakdown</h3>
      {rel_block}
      <div class="charts-grid">{"".join(f'<div class="radar-card">{c}</div>' for c in charts_html)}</div>
      <div class="charts-grid">{radars_html}</div>
      <h3 data-en="Exact Reproduction Command" data-el="Ακριβής Εντολή Αναπαραγωγής">Exact Reproduction Command</h3>
      <div class="repro-box">
        <code id="reproCmd">{html_lib.escape(repro_cmd)}</code>
        <button type="button" class="copy-btn" onclick="copyRepro()" data-en="Copy" data-el="Αντιγραφή">Copy</button>
      </div>
    </section>
  </main>
</div>
<script>
function setLang(lang) {{
  document.documentElement.lang = lang;
  document.getElementById("btnEn").classList.toggle("active", lang === "en");
  document.getElementById("btnEl").classList.toggle("active", lang === "el");
  document.querySelectorAll("[data-en][data-el]").forEach(el => {{
    el.textContent = el.getAttribute("data-" + lang);
  }});
}}
function copyRepro() {{
  const txt = document.getElementById("reproCmd").textContent;
  if (navigator.clipboard) navigator.clipboard.writeText(txt);
}}
(function spy() {{
  const links = [...document.querySelectorAll(".nav-list a")];
  const secs = links.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  if (!("IntersectionObserver" in window)) return;
  const obs = new IntersectionObserver(entries => {{
    entries.forEach(en => {{
      if (en.isIntersecting) {{
        links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + en.target.id));
      }}
    }});
  }}, {{ rootMargin: "-20% 0px -65% 0px" }});
  secs.forEach(s => obs.observe(s));
}})();
</script>
</body>
</html>
"""
