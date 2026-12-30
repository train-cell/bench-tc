"""
Editorial Static Local HTML Speed Report (`speed_report.html`, Section D).

Answers the owner's primary local question cleanly and offline (zero CDN):
  «Πόσο γρήγορο είναι εδώ το μοντέλο μου;» / "How fast is my model here?"

Features:
  - Editorial light theme matching `editorial_report.py` (`#fcfcf8`, `#142734`, `#00634f`, `#112e3e`)
  - Responsive 360px / 768px / 1440px, EL+EN toggle, keyboard/focus/ARIA/print/reduced-motion
  - Strictly separates TTFT p50, Per-Request Decode p50 (exact vs proxy), Total Window
    Throughput, and Goodput with explicit definitions, sources, and sample size `n`
  - Synchronized inline SVG charts: Throughput vs Concurrency + Latency (TTFT/E2E) vs Concurrency
  - Interactive Latency SLA Finder (filter scenarios meeting user TTFT & decode thresholds)
  - Optional head-to-head comparison panel showing `what_changed` & `permitted_conclusions`
  - Explicit honest banners for `provisional_partial`, `unsupported_scenarios`, missing usage,
    unknown hardware, or offline/empty states — and copyable CLI command (zero fake buttons!)
"""
from __future__ import annotations

import html as html_lib
import json
import math
from typing import Any, Dict, List, Optional


def _fmt(v: Any, dec: int = 1, unit: str = "") -> str:
    if isinstance(v, (int, float)) and not math.isnan(float(v)):
        return f"{float(v):.{dec}f}{unit}"
    return "N/A"


def _svg_concurrency_charts(scenarios: List[Dict[str, Any]]) -> Tuple[str, str]:
    """Build synchronized inline SVG charts: Throughput vs Concurrency & Latency vs Concurrency."""
    by_c: Dict[int, List[Dict[str, Any]]] = {}
    for s in scenarios:
        c = int((s.get("scenario") or {}).get("concurrency") or 1)
        by_c.setdefault(c, []).append(s)
    cs = sorted(by_c.keys())
    if not cs:
        empty = '<div class="empty-note">No completed scenarios available for plotting.</div>'
        return empty, empty

    def _med(xs: List[float]) -> Optional[float]:
        if not xs:
            return None
        s = sorted(xs)
        return s[len(s) // 2]

    tp_pts: List[Tuple[int, float, Optional[float]]] = []
    lat_pts: List[Tuple[int, float, float]] = []
    for c in cs:
        rows = by_c[c]
        tot_vals = [float(r["window_throughput"]["total_output_tps"]) for r in rows if (r.get("window_throughput") or {}).get("total_output_tps") is not None]
        user_vals = [
            float(r["decode_tps_exact"]["p50"] if (r.get("decode_tps_exact") or {}).get("p50") is not None else r["decode_tps_proxy"]["p50"])
            for r in rows
            if ((r.get("decode_tps_exact") or {}).get("p50") is not None or (r.get("decode_tps_proxy") or {}).get("p50") is not None)
        ]
        ttft_vals = [float(r["ttft_ms"]["p50"]) for r in rows if (r.get("ttft_ms") or {}).get("p50") is not None]
        ttft_p95_vals = [float(r["ttft_ms"]["p95"]) for r in rows if (r.get("ttft_ms") or {}).get("p95") is not None]
        tot_m = _med(tot_vals)
        if tot_m is not None:
            tp_pts.append((c, tot_m, _med(user_vals)))
        tm = _med(ttft_vals)
        t95 = _med(ttft_p95_vals)
        if tm is not None:
            lat_pts.append((c, tm, t95 if t95 is not None else tm))

    w, h = 520, 230
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 42
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    # Chart 1: Throughput vs Concurrency
    if tp_pts:
        max_y = max(max(p[1], p[2] or 0.0) for p in tp_pts) * 1.18 or 10.0
        n_c = max(len(tp_pts), 1)
        bw = min(44.0, (pw / n_c) * 0.34)
        elems = [
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Throughput vs Concurrency" style="width:100%;height:auto;display:block">',
            f'<text x="{pad_l}" y="20" fill="#112e3e" font-size="13" font-weight="700">Total Throughput vs Per-Request Decode (tok/s)</text>',
            f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#d6d8d2"/>',
        ]
        for i, (c, tot_tps, usr_tps) in enumerate(tp_pts):
            cx = pad_l + (i + 0.5) * (pw / n_c)
            h_tot = (tot_tps / max_y) * ph
            elems.append(f'<rect x="{cx - bw - 2:.1f}" y="{h - pad_b - h_tot:.1f}" width="{bw:.1f}" height="{h_tot:.1f}" rx="3" fill="#00634f"/>')
            elems.append(f'<text x="{cx - bw/2 - 2:.1f}" y="{h - pad_b - h_tot - 5:.1f}" text-anchor="middle" fill="#00634f" font-size="10.5" font-weight="700" font-family="ui-monospace,monospace">{tot_tps:.1f}</text>')
            if usr_tps is not None:
                h_u = (usr_tps / max_y) * ph
                elems.append(f'<rect x="{cx + 2:.1f}" y="{h - pad_b - h_u:.1f}" width="{bw:.1f}" height="{h_u:.1f}" rx="3" fill="#112e3e"/>')
                elems.append(f'<text x="{cx + bw/2 + 2:.1f}" y="{h - pad_b - h_u - 5:.1f}" text-anchor="middle" fill="#112e3e" font-size="10.5" font-family="ui-monospace,monospace">{usr_tps:.1f}</text>')
            elems.append(f'<text x="{cx:.1f}" y="{h - pad_b + 16}" text-anchor="middle" fill="#4a5d6a" font-size="11" font-family="ui-monospace,monospace">c={c}</text>')
        elems.append(f'<text x="{w - pad_r}" y="{h - 6}" text-anchor="end" fill="#4a5d6a" font-size="10">■ Teal: Total window tok/s  ·  ■ Navy: Per-request tok/s</text></svg>')
        svg_tp = "".join(elems)
    else:
        svg_tp = '<div class="empty-note">No throughput data.</div>'

    # Chart 2: TTFT p50 vs p95 by Concurrency
    if lat_pts:
        max_l = max(p[2] for p in lat_pts) * 1.18 or 10.0
        n_l = max(len(lat_pts), 1)
        bw = min(44.0, (pw / n_l) * 0.34)
        elems2 = [
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="TTFT Latency vs Concurrency" style="width:100%;height:auto;display:block">',
            f'<text x="{pad_l}" y="20" fill="#112e3e" font-size="13" font-weight="700">TTFT p50 &amp; p95 by Concurrency (ms, lower is better)</text>',
            f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#d6d8d2"/>',
        ]
        for i, (c, p50, p95) in enumerate(lat_pts):
            cx = pad_l + (i + 0.5) * (pw / n_l)
            h50 = (p50 / max_l) * ph
            h95 = (p95 / max_l) * ph
            elems2.append(f'<rect x="{cx - bw - 2:.1f}" y="{h - pad_b - h50:.1f}" width="{bw:.1f}" height="{h50:.1f}" rx="3" fill="#00634f"/>')
            elems2.append(f'<text x="{cx - bw/2 - 2:.1f}" y="{h - pad_b - h50 - 5:.1f}" text-anchor="middle" fill="#00634f" font-size="10.5" font-weight="700" font-family="ui-monospace,monospace">{p50:.0f}</text>')
            elems2.append(f'<rect x="{cx + 2:.1f}" y="{h - pad_b - h95:.1f}" width="{bw:.1f}" height="{h95:.1f}" rx="3" fill="#b45309"/>')
            elems2.append(f'<text x="{cx + bw/2 + 2:.1f}" y="{h - pad_b - h95 - 5:.1f}" text-anchor="middle" fill="#b45309" font-size="10.5" font-family="ui-monospace,monospace">{p95:.0f}</text>')
            elems2.append(f'<text x="{cx:.1f}" y="{h - pad_b + 16}" text-anchor="middle" fill="#4a5d6a" font-size="11" font-family="ui-monospace,monospace">c={c}</text>')
        elems2.append(f'<text x="{w - pad_r}" y="{h - 6}" text-anchor="end" fill="#4a5d6a" font-size="10">■ Teal: TTFT p50 (ms)  ·  ■ Amber: TTFT p95 (ms)</text></svg>')
        svg_lat = "".join(elems2)
    else:
        svg_lat = '<div class="empty-note">No latency data.</div>'

    return svg_tp, svg_lat


from typing import Tuple  # noqa: E402


def render_speed_report_html(
    speed_doc: Dict[str, Any],
    *,
    comparison: Optional[Dict[str, Any]] = None,
) -> str:
    """Render standalone offline HTML Speed Report (`speed_report.html`)."""
    model = str(speed_doc.get("model") or "unknown-model")
    profile = str(speed_doc.get("profile") or "quick")
    mode = str(speed_doc.get("mode") or "my-machine")
    validity = str(speed_doc.get("validity_status") or "complete")
    hl = speed_doc.get("headline") or {}
    scenarios = list(speed_doc.get("scenarios") or [])
    chost = speed_doc.get("client_host") or {}
    ihost = speed_doc.get("inference_host") or {}
    plan_sum = speed_doc.get("plan_summary") or {}
    unsup = list(plan_sum.get("unsupported_scenarios") or [])

    # Honest status banners for edge states
    banners: List[str] = []
    if validity == "provisional_partial":
        banners.append('<div class="banner banner-warn"><strong>Provisional Partial Run:</strong> Wall budget expired before all scenarios finished; metrics reflect completed scenarios only.</div>')
    if unsup:
        banners.append(f'<div class="banner banner-warn"><strong>Unsupported Scenarios ({len(unsup)}):</strong> Marked unsupported under <code>{html_lib.escape(mode)}</code> without silent downgrade.</div>')
    if not scenarios:
        banners.append('<div class="banner banner-bad"><strong>No Completed Scenarios:</strong> Server was offline or no requests succeeded.</div>')
    if ihost.get("location") == "remote":
        banners.append('<div class="banner banner-info"><strong>Remote Inference Host:</strong> Client laptop hardware is NOT attributed to the remote server.</div>')
    elif not chost.get("cpu") and not chost.get("gpu") and not chost.get("chip"):
        banners.append('<div class="banner banner-info"><strong>Unknown Hardware Profile:</strong> Host sensors unavailable; missing values displayed as N/A.</div>')

    # Decode label: strictly distinguish exact vs proxy!
    dec_exact = hl.get("per_request_decode_tps_p50")
    dec_proxy = hl.get("per_request_decode_tps_proxy_p50")
    dec_val = _fmt(dec_exact, 1, " tok/s") if dec_exact is not None else (_fmt(dec_proxy, 1, " tok/s (proxy)") if dec_proxy is not None else "N/A")
    dec_src = "exact per-token (N-1)/(t_last-t_first)" if dec_exact is not None else ("chunk-batched/E2E proxy" if dec_proxy is not None else "unavailable")

    svg_tp, svg_lat = _svg_concurrency_charts(scenarios)

    # Compact scenario data for interactive SLA finder + scenario table
    sc_rows_html = []
    sc_js_data = []
    for s in scenarios:
        sc = s.get("scenario") or {}
        tt = s.get("ttft_ms") or {}
        de = s.get("decode_tps_exact") or {}
        dp = s.get("decode_tps_proxy") or {}
        wt = s.get("window_throughput") or {}
        res_m = s.get("resources") or {}
        dec_p50 = de.get("p50") if de.get("p50") is not None else dp.get("p50")
        dec_tag = "exact" if de.get("p50") is not None else ("proxy" if dp.get("p50") is not None else "N/A")
        sid = str(sc.get("scenario_id") or "")
        n_raw = tt.get("n") if tt.get("n") is not None else s.get("n_valid")
        sc_js_data.append({
            "id": sid,
            "c": int(sc.get("concurrency") or 1),
            "in_tok": int(sc.get("input_tokens_target") or 0),
            "out_tok": int(sc.get("output_tokens_target") or 0),
            "n_samples": int(n_raw) if isinstance(n_raw, (int, float)) else 1,
            "ttft_p50": tt.get("p50"),
            "ttft_p95": tt.get("p95"),
            "decode_p50": dec_p50,
            "total_tps": wt.get("total_output_tps"),
            "goodput": wt.get("goodput_rpm"),
            "err_pct": wt.get("error_rate_pct", 0.0),
        })
        in_tok_s = str(sc["input_tokens_target"]) if sc.get("input_tokens_target") is not None else "—"
        out_tok_s = str(sc["output_tokens_target"]) if sc.get("output_tokens_target") is not None else "—"
        n_disp = tt.get("n") if tt.get("n") is not None else s.get("n_valid", "—")
        sc_rows_html.append(
            f'<tr data-sid="{html_lib.escape(sid)}">'
            f'<td><code>{html_lib.escape(sid)}</code></td>'
            f'<td>{in_tok_s} / {out_tok_s}</td>'
            f'<td>c={sc.get("concurrency", 1)}</td>'
            f'<td>{html_lib.escape(str(sc.get("cache_policy", "—")))}</td>'
            f'<td>{n_disp}</td>'
            f'<td><strong>{_fmt(tt.get("p50"), 1, " ms")}</strong> / {_fmt(tt.get("p95"), 1, " ms")}</td>'
            f'<td><strong>{_fmt(dec_p50, 1)}</strong> <span class="na-pill">{dec_tag}</span></td>'
            f'<td>{_fmt(wt.get("total_output_tps"), 1)}</td>'
            f'<td>{_fmt(wt.get("goodput_rpm"), 1)}</td>'
            f'<td>{_fmt(res_m.get("peak_footprint_gb"), 2, " GB")}</td>'
            f'<td>{wt.get("error_rate_pct", 0.0)}%</td></tr>'
        )

    # Optional Comparison block
    cmp_html = ""
    if comparison:
        changes = ", ".join(comparison.get("what_changed") or ["none"])
        concl = "".join(f"<li>{html_lib.escape(str(x))}</li>" for x in (comparison.get("permitted_conclusions") or []))
        cmp_html = f"""
        <section id="sec-compare">
          <h2 data-en="Head-to-Head Speed Comparison (B / A)" data-el="Σύγκριση Ταχύτητας (B / A)">Head-to-Head Speed Comparison (B / A)</h2>
          <div class="verdict-card">
            <div><strong>Compatible:</strong> <code>{comparison.get('compatible')}</code> · <strong>Matched scenarios:</strong> {comparison.get('matched_scenarios', 0)}</div>
            <div><strong>What changed:</strong> {html_lib.escape(changes)}</div>
            <div><strong>Median Decode Speedup (B/A):</strong> {_fmt(comparison.get('median_decode_speedup_b_over_a'), 2, '×')} · <strong>Median Throughput Speedup (B/A):</strong> {_fmt(comparison.get('median_throughput_speedup_b_over_a'), 2, '×')}</div>
            <ul>{concl}</ul>
          </div>
        </section>
        """

    repro_cmd = f"bench-tc speed --model {model} --profile {profile} --mode {mode} --seed {speed_doc.get('seed', 42)}"
    chip_name = str(chost.get("chip") or chost.get("gpu") or chost.get("cpu") or "Unknown")
    u_gb = chost.get("unified_memory_gb") or chost.get("ram_gb")
    sys_gb = chost.get("system_ram_gb")
    vram_gb = chost.get("discrete_vram_gb")
    if chost.get("memory_architecture") == "unified" or (u_gb is not None and sys_gb is None):
        mem_desc = f"Unified {u_gb} GB" if u_gb is not None else "Memory N/A"
    elif sys_gb is not None or vram_gb is not None:
        mem_desc = f"RAM {sys_gb if sys_gb is not None else 'N/A'} GB / VRAM {vram_gb if vram_gb is not None else 'N/A'} GB"
    else:
        mem_desc = "Memory N/A"
    hw_desc = f"{chip_name} · {mem_desc}"
    backend_name = str(ihost.get("engine") or ihost.get("backend") or "local")
    quant_str = str(speed_doc.get("quantization") or ihost.get("quantization") or "").strip()
    quant_part = f" · quant={quant_str}" if quant_str else ""
    peak_tput = hl.get("peak_total_throughput_tps") if hl.get("peak_total_throughput_tps") is not None else hl.get("total_output_tps_max")
    goodput_val = hl.get("goodput_rpm_median") if hl.get("goodput_rpm_median") is not None else hl.get("goodput_rpm_max")
    peak_mem_val = hl.get("peak_memory_gb") if hl.get("peak_memory_gb") is not None else hl.get("peak_footprint_gb")
    sc_json = json.dumps(sc_js_data, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="el">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>bench-tc Speed — {html_lib.escape(model)}</title>
<style>
:root {{ --bg:#fcfcf8; --surface:#f4f3ec; --card:#fff; --ink:#142734; --muted:#4a5d6a; --accent:#00634f; --navy:#112e3e; --warn:#b45309; --bad:#a43a24; --rule:#d6d8d2; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif; line-height:1.55; font-size:15px; }}
.wrap {{ max-width:1160px; margin:0 auto; padding:24px 18px 56px; }}
header {{ border-bottom:2px solid var(--navy); padding-bottom:14px; margin-bottom:20px; display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px; align-items:flex-end; }}
.eyebrow {{ font-family:ui-monospace,monospace; font-size:12px; color:var(--accent); font-weight:700; text-transform:uppercase; }}
h1 {{ margin:4px 0 4px; font-size:clamp(22px,3vw,32px); color:var(--navy); }}
h2 {{ margin:26px 0 10px; font-size:19px; color:var(--navy); border-bottom:1px solid var(--rule); padding-bottom:5px; }}
.mono {{ font-family:ui-monospace,monospace; font-size:12.5px; color:var(--muted); }}
.lang-toggle {{ display:inline-flex; border:1px solid var(--rule); border-radius:6px; overflow:hidden; }}
.lang-toggle button {{ border:none; background:var(--card); color:var(--muted); padding:5px 11px; font-size:12px; font-weight:700; cursor:pointer; }}
.lang-toggle button.active {{ background:var(--navy); color:#fcfcf8; }}
.banner {{ padding:10px 14px; border-radius:8px; margin-bottom:12px; font-size:13.5px; border:1px solid var(--rule); }}
.banner-warn {{ background:#fef3c7; border-color:#f59e0b; color:#78350f; }}
.banner-bad {{ background:#fee2e2; border-color:#ef4444; color:#7f1d1d; }}
.banner-info {{ background:var(--surface); color:var(--navy); }}
.kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:16px 0 22px; }}
.kpi {{ background:var(--card); border:1px solid var(--rule); border-top:3px solid var(--accent); border-radius:10px; padding:14px; }}
.kpi-lbl {{ font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:0.03em; }}
.kpi-val {{ font-size:26px; font-weight:800; color:var(--navy); margin:4px 0; font-variant-numeric:tabular-nums; }}
.kpi-def {{ font-size:11.5px; color:var(--muted); }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:16px; margin:16px 0; }}
.card {{ background:var(--card); border:1px solid var(--rule); border-radius:10px; padding:14px; }}
.sla-bar {{ display:flex; flex-wrap:wrap; gap:14px; align-items:center; background:var(--surface); border:1px solid var(--rule); border-radius:10px; padding:12px 14px; margin:14px 0; }}
.sla-bar label {{ font-size:13px; font-weight:600; display:flex; align-items:center; gap:6px; }}
.sla-bar input {{ width:86px; padding:4px 7px; border:1px solid var(--rule); border-radius:6px; background:var(--card); color:var(--ink); font-family:ui-monospace,monospace; }}
.table-scroll {{ width:100%; overflow-x:auto; border:1px solid var(--rule); border-radius:10px; background:var(--card); }}
table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--rule); text-align:right; white-space:nowrap; }}
th:first-child,td:first-child {{ text-align:left; }}
th {{ background:var(--surface); color:var(--navy); }}
tr.sla-pass td:first-child {{ border-left:4px solid var(--accent); }}
tr.sla-fail {{ opacity:0.5; }}
.na-pill {{ display:inline-block; padding:1px 6px; border-radius:4px; background:var(--surface); color:var(--muted); font-family:ui-monospace,monospace; font-size:11px; }}
.repro-box {{ background:var(--navy); color:#f6f3eb; padding:13px 16px; border-radius:10px; font-family:ui-monospace,monospace; font-size:12.5px; display:flex; justify-content:space-between; align-items:center; gap:12px; overflow-x:auto; }}
.copy-btn {{ background:#00634f; color:#fff; border:none; padding:6px 12px; border-radius:6px; font-size:12px; font-weight:700; cursor:pointer; }}
.verdict-card {{ background:var(--card); border:1px solid var(--rule); border-left:4px solid var(--accent); border-radius:10px; padding:14px 16px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; }} }}
@media print {{ .lang-toggle, .copy-btn, .sla-bar {{ display:none !important; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow" data-el="BENCH-TC ΤΟΠΙΚΗ ΤΑΧΥΤΗΤΑ" data-en="BENCH-TC LOCAL SPEED BENCHMARK">BENCH-TC ΤΟΠΙΚΗ ΤΑΧΥΤΗΤΑ</div>
      <h1 data-el="Πόσο γρήγορο είναι εδώ το μοντέλο μου;" data-en="How fast is my model here?">Πόσο γρήγορο είναι εδώ το μοντέλο μου;</h1>
      <div class="mono"><code>{html_lib.escape(model)}</code>{html_lib.escape(quant_part)} · backend={html_lib.escape(backend_name)} · profile={html_lib.escape(profile)} · mode={html_lib.escape(mode)} · {html_lib.escape(hw_desc)} · <span class="na-pill">{html_lib.escape(validity)}</span></div>
    </div>
    <div class="lang-toggle" role="group" aria-label="Language switch">
      <button type="button" id="bEl" class="active" onclick="setLang('el')">EL</button>
      <button type="button" id="bEn" onclick="setLang('en')">EN</button>
    </div>
  </header>

  {"".join(banners)}

  <section aria-label="Headline speed metrics">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-lbl">TTFT p50</div>
        <div class="kpi-val">{_fmt(hl.get('ttft_p50_ms'), 1, ' ms')}</div>
        <div class="kpi-def">Time to first real token · client monotonic · c=1 scenarios (n={hl.get('scenarios_completed', len(scenarios))})</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl" data-el="Decode ανά αίτημα (p50)" data-en="Per-Request Decode (p50)">Decode ανά αίτημα (p50)</div>
        <div class="kpi-val">{html_lib.escape(dec_val)}</div>
        <div class="kpi-def">Source: {html_lib.escape(dec_src)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl" data-el="Συνολικό Throughput (Peak)" data-en="Peak Total Throughput">Συνολικό Throughput (Peak)</div>
        <div class="kpi-val">{_fmt(peak_tput, 1, ' tok/s')}</div>
        <div class="kpi-def">Measured over common wall window (never sum of single speeds)</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl">Goodput (Median)</div>
        <div class="kpi-val">{_fmt(goodput_val, 1, ' req/m')}</div>
        <div class="kpi-def">Valid completions per minute · Peak memory: {_fmt(peak_mem_val, 2, ' GB')}</div>
      </div>
    </div>
  </section>

  <section aria-label="Concurrency charts">
    <div class="charts">
      <div class="card">{svg_tp}</div>
      <div class="card">{svg_lat}</div>
    </div>
  </section>

  <section aria-label="Interactive SLA finder">
    <h2 data-el="Εύρεση SLA Καθυστέρησης & Αναλυτικά Σενάρια" data-en="Interactive Latency SLA Finder & Scenarios">Εύρεση SLA Καθυστέρησης &amp; Αναλυτικά Σενάρια</h2>
    <div class="sla-bar">
      <label><span data-el="Μέγιστο TTFT p50 (ms):" data-en="Max TTFT p50 (ms):">Μέγιστο TTFT p50 (ms):</span> <input id="slaTtft" type="number" value="500" min="10" step="50" oninput="applySla()"></label>
      <label><span data-el="Ελάχιστο Decode (tok/s):" data-en="Min Decode (tok/s):">Ελάχιστο Decode (tok/s):</span> <input id="slaDec" type="number" value="20" min="1" step="5" oninput="applySla()"></label>
      <span id="slaSummary" class="mono"></span>
    </div>
    <div id="slaBest" class="verdict-card" style="margin-bottom:14px;font-size:13.5px"></div>
    <div class="table-scroll">
      <table>
        <thead><tr>
          <th data-el="Σενάριο" data-en="Scenario">Σενάριο</th>
          <th>In/Out tok</th>
          <th data-el="Παράλληλα" data-en="Conc">Παράλληλα</th>
          <th>Cache</th><th>n</th><th>TTFT p50 / p95</th><th>Decode p50</th><th>Window tok/s</th><th>Goodput req/m</th>
          <th data-el="Μνήμη Peak" data-en="Peak Mem">Μνήμη Peak</th>
          <th data-el="Σφάλματα%" data-en="Err%">Σφάλματα%</th>
        </tr></thead>
        <tbody>{"".join(sc_rows_html)}</tbody>
      </table>
    </div>
  </section>

  {cmp_html}

  <section aria-label="Reproduction">
    <h2 data-el="Αναπαραγωγή" data-en="Reproduce Locally">Αναπαραγωγή</h2>
    <div class="repro-box">
      <code id="cmdBox">{html_lib.escape(repro_cmd)}</code>
      <button type="button" class="copy-btn" onclick="navigator.clipboard && navigator.clipboard.writeText(document.getElementById('cmdBox').textContent)">Copy</button>
    </div>
  </section>
</div>
<script>
const SPEED_SCENARIOS = {sc_json};
function setLang(l) {{
  document.documentElement.lang = l;
  document.getElementById("bEl").classList.toggle("active", l === "el");
  document.getElementById("bEn").classList.toggle("active", l === "en");
  document.querySelectorAll("[data-el][data-en]").forEach(el => {{ el.textContent = el.getAttribute("data-" + l); }});
  applySla();
}}
function applySla() {{
  const maxTtft = parseFloat(document.getElementById("slaTtft").value) || 1e9;
  const minDec = parseFloat(document.getElementById("slaDec").value) || 0;
  let pass = 0;
  let best = null;
  SPEED_SCENARIOS.forEach(s => {{
    const ok = (s.ttft_p50 !== null && s.ttft_p50 <= maxTtft) && (s.decode_p50 !== null && s.decode_p50 >= minDec) && (s.err_pct === 0);
    if (ok) {{
      pass++;
      const score = (s.total_tps !== null ? s.total_tps : s.decode_p50) || 0;
      const bestScore = best ? ((best.total_tps !== null ? best.total_tps : best.decode_p50) || 0) : -1;
      if (score > bestScore) best = s;
    }}
    const tr = document.querySelector('tr[data-sid="' + s.id + '"]');
    if (tr) {{ tr.classList.toggle("sla-pass", ok); tr.classList.toggle("sla-fail", !ok); }}
  }});
  document.getElementById("slaSummary").textContent = pass + " / " + SPEED_SCENARIOS.length + " scenarios meet SLA";
  const bestEl = document.getElementById("slaBest");
  if (bestEl) {{
    const isEl = document.documentElement.lang === "el";
    if (best) {{
      const warnN = (best.n_samples < 3) ? (isEl ? " (μικρό δείγμα n=" + best.n_samples + ")" : " (low sample n=" + best.n_samples + ")") : "";
      bestEl.innerHTML = (isEl ? "<strong>Ταχύτερη διαμόρφωση εντός SLA:</strong> " : "<strong>Fastest SLA-compliant config:</strong> ")
        + "<code>" + best.id + "</code> (c=" + best.c + ") — "
        + "TTFT p50 <strong>" + best.ttft_p50.toFixed(1) + " ms</strong> · Decode <strong>" + best.decode_p50.toFixed(1) + " tok/s</strong>"
        + (best.total_tps !== null ? " · Window <strong>" + best.total_tps.toFixed(1) + " tok/s</strong>" : "")
        + warnN;
    }} else {{
      bestEl.textContent = isEl ? "Καμία διαμόρφωση δεν πληροί τα τρέχοντα όρια SLA." : "No scenario meets the current SLA thresholds.";
    }}
  }}
}}
applySla();
</script>
</body>
</html>
"""
