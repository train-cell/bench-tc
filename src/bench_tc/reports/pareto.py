"""
Self-contained SVG Pareto Frontier Charts (Quality vs Cost, Quality vs Speed)
and Pairwise Statistical Significance Tables for HTML & Markdown reports.
"""
from __future__ import annotations

import html as html_lib
from typing import Any, Dict, List, Tuple


def compute_pareto_frontier(
    points: List[Tuple[str, float, float]],
    lower_x_better: bool = True,
) -> List[Tuple[str, float, float]]:
    """
    Given [(label, x, y)] where higher y is always better:
    return the non-dominated Pareto frontier sorted by x ascending.
    """
    if not points:
        return []
    if lower_x_better:
        ordered = sorted(points, key=lambda p: (p[1], -p[2]))
        frontier: List[Tuple[str, float, float]] = []
        best_y = -1e18
        for pt in ordered:
            if pt[2] > best_y:
                frontier.append(pt)
                best_y = pt[2]
        return frontier
    # Higher x is ALSO better (e.g., Decode tok/s)
    ordered = sorted(points, key=lambda p: (-p[1], -p[2]))
    frontier = []
    best_y = -1e18
    for pt in ordered:
        if pt[2] > best_y:
            frontier.append(pt)
            best_y = pt[2]
    return sorted(frontier, key=lambda p: p[1])


def svg_pareto_chart(
    points: List[Tuple[str, float, float]],
    *,
    title: str,
    x_label: str,
    y_label: str = "Composite Score (0–100)",
    lower_x_better: bool = True,
    width: int = 540,
    height: int = 310,
) -> str:
    """Render a crisp dark-theme self-contained SVG Pareto scatter plot."""
    if not points:
        return ""
    pad_l, pad_r, pad_t, pad_b = 58, 28, 38, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    x_min, x_max = min(xs), max(xs)
    if abs(x_max - x_min) < 1e-9:
        x_min = max(0.0, x_min - 1.0)
        x_max = x_max + 1.0
    else:
        margin_x = (x_max - x_min) * 0.12
        x_min = max(0.0, x_min - margin_x)
        x_max = x_max + margin_x
    y_min = max(0.0, min(ys) - 8.0)
    y_max = min(100.0, max(ys) + 6.0)
    if y_max - y_min < 10.0:
        y_min, y_max = 0.0, 100.0

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / max(x_max - x_min, 1e-9) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - (y - y_min) / max(y_max - y_min, 1e-9) * plot_h

    frontier = compute_pareto_frontier(points, lower_x_better=lower_x_better)
    front_names = {p[0] for p in frontier}

    grid = []
    for k in range(5):
        yv = y_min + (y_max - y_min) * k / 4.0
        yy = sy(yv)
        grid.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        grid.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{yv:.0f}</text>')
    for k in range(5):
        xv = x_min + (x_max - x_min) * k / 4.0
        xx = sx(xv)
        grid.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{height - pad_b}" stroke="#334155" stroke-dasharray="3,3"/>')
        lbl = f"${xv:.2f}" if "$" in x_label else f"{xv:.0f}"
        grid.append(f'<text x="{xx:.1f}" y="{height - pad_b + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">{lbl}</text>')

    poly_svg = ""
    if len(frontier) >= 2:
        fpts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for _, x, y in frontier)
        poly_svg = f'<polyline points="{fpts}" fill="none" stroke="#facc15" stroke-width="2" stroke-dasharray="5,3"/>'

    dots = []
    for name, x, y in points:
        cx, cy = sx(x), sy(y)
        is_f = name in front_names
        fill = "#facc15" if is_f else "#38bdf8"
        r = 5.5 if is_f else 4.2
        short = name if len(name) <= 22 else name[:19] + "…"
        tx = cx + 8 if cx < width - 130 else cx - 8
        anchor = "start" if cx < width - 130 else "end"
        dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="#0f172a" stroke-width="1.2"/>')
        dots.append(f'<text x="{tx:.1f}" y="{cy + 3:.1f}" text-anchor="{anchor}" fill="#e2e8f0" font-size="10">{html_lib.escape(short)}</text>')

    return (
        f'<div class="radar-card">'
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{width}" height="{height}" rx="8" fill="#0f172a"/>'
        f'<text x="{width / 2:.1f}" y="22" text-anchor="middle" fill="#38bdf8" font-size="13" font-weight="bold">{html_lib.escape(title)}</text>'
        f'{"".join(grid)}'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#64748b"/>'
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#64748b"/>'
        f'{poly_svg}{"".join(dots)}'
        f'<text x="{width / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#cbd5e1" font-size="11">{html_lib.escape(x_label)}</text>'
        f'<text x="14" y="{height / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" transform="rotate(-90 14 {height / 2:.1f})">{html_lib.escape(y_label)}</text>'
        f'</svg></div>'
    )


def render_significance_md(pairs: List[Dict[str, Any]]) -> List[str]:
    if not pairs:
        return []
    lines = [
        "",
        "## 5. Pairwise Statistical Significance (Exact McNemar & Paired Bootstrap 95% CI)",
        "",
        "| Model A | Model B | Shared Tasks | Δ (pp) | 95% CI (pp) | A-only / B-only | McNemar p | Verdict |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for p in pairs:
        ci = p.get("ci_95_pp") or [0.0, 0.0]
        lines.append(
            f"| `{p['model_a']}` | `{p['model_b']}` | {p['n_common']} | {p['delta_pp']:+.2f} | "
            f"[{ci[0]:+.2f}, {ci[1]:+.2f}] | {p['a_only']} / {p['b_only']} | {p['mcnemar_p']:.4f} | {p['verdict']} |"
        )
    return lines


def render_significance_html(pairs: List[Dict[str, Any]]) -> str:
    if not pairs:
        return ""
    rows = []
    for p in pairs:
        ci = p.get("ci_95_pp") or [0.0, 0.0]
        badge = '<span style="color:#4ade80;font-weight:bold">SIGNIFICANT</span>' if p.get("significant_05") else '<span style="color:#94a3b8">tie</span>'
        rows.append(
            f"<tr><td><code>{html_lib.escape(p['model_a'])}</code></td>"
            f"<td><code>{html_lib.escape(p['model_b'])}</code></td>"
            f"<td>{p['n_common']}</td><td>{p['delta_pp']:+.2f}</td>"
            f"<td>[{ci[0]:+.2f}, {ci[1]:+.2f}]</td><td>{p['a_only']} / {p['b_only']}</td>"
            f"<td>{p['mcnemar_p']:.4f}</td><td>{badge}</td></tr>"
        )
    return (
        "<h2>Pairwise Statistical Significance (McNemar Exact)</h2>"
        "<table><thead><tr><th>Model A</th><th>Model B</th><th>Shared</th><th>Δ (pp)</th>"
        "<th>Paired 95% CI</th><th>A-only / B-only</th><th>p-value</th><th>Result</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
