#!/usr/bin/env python3
"""
Generate reproducible visual showcase SVG assets for README.md under docs/assets/:
  1. docs/assets/tui-preview.svg — Sea-blue BENCH-TC interactive TUI preview
  2. docs/assets/radar-pareto-preview.svg — Combined 16-pillar radar + Pareto frontier showcase
"""
from __future__ import annotations

import html
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)


def render_tui_svg() -> None:
    logo_lines = [
        ("#1d4ed8", "██████╗ ███████╗███╗   ██╗ ██████╗██╗  ██║   ████████╗ ██████╗"),
        ("#2563eb", "██╔══██╗██╔════╝████╗  ██║██╔════╝██║  ██║   ╚══██╔══╝██╔════╝"),
        ("#0284c7", "██████╔╝█████╗  ██╔██╗ ██║██║     ███████║█████╗██║   ██║     "),
        ("#06b6d4", "██╔══██╗██╔══╝  ██║╚██╗██║██║     ██╔══██║╚════╝██║   ██║     "),
        ("#67e8f9", "██████╔╝███████╗██║ ╚████║╚██████╗██║  ██║      ██║   ╚██████╗"),
        ("#f8fafc", "╚═════╝ ╚══════╝╚═╝  ╚═══╝╚═════╝╚═╝  ╚═╝      ╚═╝    ╚═════╝"),
    ]
    rows = []
    y = 56
    for col, txt in logo_lines:
        rows.append(f'<text x="32" y="{y}" fill="{col}" font-size="14" font-weight="bold" xml:space="preserve">{html.escape(txt)}</text>')
        y += 18
    rows.append(f'<text x="32" y="{y + 6}" fill="#5eead4" font-size="11.5" letter-spacing="1.2">B E N C H - T C   ·   F R O N T I E R   L L M   B E N C H M A R K</text>')

    box_y = y + 20
    rows.append(f'<rect x="30" y="{box_y}" width="780" height="114" rx="8" fill="#0f172a" stroke="#22d3ee" stroke-width="1.3"/>')
    meta = [
        ("#94a3b8", "bench-tc · deterministic · contamination-resistant · local & frontier"),
        ("#38bdf8", "version   bench-tc v5.0.0  (MIT · Python 3.11+ · Apple Silicon + Linux/CUDA + APIs)"),
        ("#38bdf8", "backends  oMLX :8000 · Splash :8001 · Ollama · vLLM · OpenAI · Anthropic · Gemini"),
        ("#38bdf8", "suite     267 tasks · 16 pillars · 18 deterministic graders · McNemar CI + Pareto"),
    ]
    my = box_y + 24
    for col, txt in meta:
        rows.append(f'<text x="48" y="{my}" fill="{col}" font-size="12.5" xml:space="preserve">{html.escape(txt)}</text>')
        my += 23

    # Mini bar preview inside terminal
    bar_y = box_y + 140
    rows.append(f'<text x="32" y="{bar_y}" fill="#22d3ee" font-size="13" font-weight="bold">bench-tc ❯ graph</text>')
    bars = [
        ("composite", 83.22, "#facc15"),
        ("intelligence", 89.28, "#38bdf8"),
        ("agentic", 93.97, "#4ade80"),
        ("coding", 88.46, "#60a5fa"),
        ("multimodal", 45.45, "#e879f9"),
    ]
    by = bar_y + 26
    for lbl, val, col in bars:
        w = int(val * 4.4)
        rows.append(f'<text x="48" y="{by}" fill="#94a3b8" font-size="12">{lbl}</text>')
        rows.append(f'<rect x="155" y="{by - 11}" width="440" height="12" rx="3" fill="#1e293b"/>')
        rows.append(f'<rect x="155" y="{by - 11}" width="{w}" height="12" rx="3" fill="{col}"/>')
        rows.append(f'<text x="610" y="{by}" fill="#e2e8f0" font-size="12" font-weight="bold">{val:.2f}</text>')
        by += 22

    svg = f"""<svg width="840" height="{by + 16}" viewBox="0 0 840 {by + 16}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <style>text {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}</style>
  </defs>
  <rect width="840" height="{by + 16}" rx="12" fill="#0b1220" stroke="#1e293b" stroke-width="1.5"/>
  <circle cx="24" cy="20" r="5.5" fill="#ef4444"/>
  <circle cx="42" cy="20" r="5.5" fill="#f59e0b"/>
  <circle cx="60" cy="20" r="5.5" fill="#22c55e"/>
  <text x="420" y="24" text-anchor="middle" fill="#64748b" font-size="11">bench-tc — interactive terminal UI</text>
  {"".join(rows)}
</svg>
"""
    (OUT / "tui-preview.svg").write_text(svg, encoding="utf-8")


def render_pareto_radar_svg() -> None:
    import math
    from bench_tc.reports.pareto import svg_pareto_chart

    # Real speed/quality points from local Apple Silicon models
    speed_pts = [
        ("Local 35B MoE (6-bit)", 74.0, 83.2),
        ("Local 35B Stock (6-bit)", 68.0, 83.1),
        ("Local 27B (6-bit)", 34.0, 80.8),
        ("Local Mini (4-8bit)", 118.0, 82.9),
        ("Local 27B-Base", 38.0, 76.9),
    ]
    pareto_inner = svg_pareto_chart(
        speed_pts,
        title="Pareto Frontier: Composite vs Decode Speed",
        x_label="Median Decode Speed (tok/s, higher is better)",
        lower_x_better=False,
        width=480,
        height=310,
    )
    # Extract inner <svg> content
    start = pareto_inner.find("<svg")
    end = pareto_inner.rfind("</svg>") + 6
    pareto_svg = pareto_inner[start:end]

    # 16-pillar radar preview
    pillars = [f"P{i:02d}" for i in range(1, 17)]
    scores = [88, 92, 86, 75, 95, 90, 89, 85, 91, 94, 96, 92, 90, 95, 45, 93]
    cx, cy, r = 175, 165, 110
    rings = "".join(
        f'<circle cx="{cx}" cy="{cy}" r="{r * pct / 100:.1f}" fill="none" stroke="#334155" stroke-dasharray="3,3"/>'
        for pct in (25, 50, 75, 100)
    )
    axes, pts = [], []
    for i, (pid, sc) in enumerate(zip(pillars, scores)):
        ang = -math.pi / 2 + 2 * math.pi * i / 16
        axes.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + r * math.cos(ang):.1f}" y2="{cy + r * math.sin(ang):.1f}" stroke="#334155"/>')
        axes.append(f'<text x="{cx + (r + 18) * math.cos(ang):.1f}" y="{cy + (r + 18) * math.sin(ang) + 4:.1f}" fill="#94a3b8" font-size="9.5" text-anchor="middle">{pid}</text>')
        pts.append(f"{cx + r * sc / 100 * math.cos(ang):.1f},{cy + r * sc / 100 * math.sin(ang):.1f}")
    poly = f'<polygon points="{" ".join(pts)}" fill="rgba(56,189,248,0.28)" stroke="#38bdf8" stroke-width="2"/>'

    combined = f"""<svg width="880" height="340" viewBox="0 0 880 340" xmlns="http://www.w3.org/2000/svg">
  <defs><style>text {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; }}</style></defs>
  <rect width="880" height="340" rx="12" fill="#0b1220" stroke="#1e293b" stroke-width="1.5"/>
  <g transform="translate(15,15)">
    <rect width="350" height="310" rx="8" fill="#0f172a"/>
    <text x="175" y="22" text-anchor="middle" fill="#38bdf8" font-size="13" font-weight="bold">16-Pillar Capability Radar</text>
    {rings}{"".join(axes)}{poly}
  </g>
  <g transform="translate(382,15)">{pareto_svg}</g>
</svg>
"""
    (OUT / "radar-pareto-preview.svg").write_text(combined, encoding="utf-8")


if __name__ == "__main__":
    render_tui_svg()
    render_pareto_radar_svg()
    print(f"Wrote {OUT / 'tui-preview.svg'} and {OUT / 'radar-pareto-preview.svg'}")
