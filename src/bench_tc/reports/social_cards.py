"""
Social Media Graph & Card Studio (`bench-tc export-social` / `export-card`, ID-19 & ID-01).

Generates publication-grade, retina PNG + SVG cards tailored for X (Twitter),
LinkedIn, Reddit, Substack, and GitHub model cards using headless Matplotlib Agg
(zero headless browser dependency; works identically on macOS & Linux CI).

Aspects:
  - 16x9     : 1600 x 900  (X / Twitter & LinkedIn widescreen)
  - square   : 1200 x 1200 (Instagram / GitHub square)
  - carousel : 1080 x 1350 (X / LinkedIn 4:5 carousel slides)

Themes: dark | light | obsidian
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bench_tc.core import engine as w1
from bench_tc.core.stats import paired_comparison
from bench_tc.reports.pareto import compute_pareto_frontier

ASPECT_PX: Dict[str, Tuple[int, int]] = {
    "16x9": (1600, 900),
    "square": (1200, 1200),
    "carousel": (1080, 1350),
}

THEMES: Dict[str, Dict[str, Any]] = {
    "dark": {
        "bg": "#0b1220",
        "panel": "#111a2e",
        "grid": "#1e293b",
        "border": "#334155",
        "fg": "#f1f5f9",
        "muted": "#94a3b8",
        "palette": ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#fb7185"],
        "accent": "#38bdf8",
        "good": "#22c55e",
        "warn": "#f59e0b",
        "bad": "#ef4444",
    },
    "obsidian": {
        "bg": "#09090b",
        "panel": "#131318",
        "grid": "#27272a",
        "border": "#3f3f46",
        "fg": "#fafafa",
        "muted": "#a1a1aa",
        "palette": ["#10b981", "#38bdf8", "#c084fc", "#f59e0b", "#f43f5e", "#22d3ee"],
        "accent": "#10b981",
        "good": "#10b981",
        "warn": "#eab308",
        "bad": "#f43f5e",
    },
    "light": {
        "bg": "#f8fafc",
        "panel": "#ffffff",
        "grid": "#e2e8f0",
        "border": "#cbd5e1",
        "fg": "#0f172a",
        "muted": "#475569",
        "palette": ["#0284c7", "#7c3aed", "#059669", "#d97706", "#db2777", "#dc2626"],
        "accent": "#0284c7",
        "good": "#16a34a",
        "warn": "#d97706",
        "bad": "#dc2626",
    },
}

PILLARS_16 = [f"p{i:02d}" for i in range(1, 17)]
PILLAR_SHORT = {
    "p01": "P01 Code", "p02": "P02 Math", "p03": "P03 STEM", "p04": "P04 IF",
    "p05": "P05 Tools", "p06": "P06 Ctx", "p07": "P07 Logic", "p08": "P08 Greek",
    "p09": "P09 Term", "p10": "P10 MCP", "p11": "P11 Search", "p12": "P12 Work",
    "p13": "P13 Sec", "p14": "P14 Plan", "p15": "P15 MM", "p16": "P16 Mem",
}


def _load_results_doc(path: pathlib.Path) -> Dict[str, Any]:
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "results.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _short_name(name: str, maxlen: int = 28) -> str:
    return name if len(name) <= maxlen else (name[: maxlen - 1] + "…")


def _tel_cost(tel: Dict[str, Any]) -> float:
    raw = tel.get("total_cost_usd") if tel.get("total_cost_usd") is not None else tel.get("estimated_cost_usd")
    return float(raw or 0.0)


def _footer_text(doc: Dict[str, Any], models: List[Dict[str, Any]]) -> str:
    hw = doc.get("hardware") or {}
    chip = hw.get("chip") or ""
    ram = f" {int(round(float(hw['ram_gb'])))}GB" if hw.get("ram_gb") else ""
    seed_lbl = str(doc.get("seed_label") or doc.get("seed") or "42").split()[0]
    ver = doc.get("version") or w1.BENCH_TC_VERSION
    meta0 = (models[0].get("metadata") or {}) if models else {}
    hw_str = meta0.get("hardware_label") or f"{chip}{ram}".strip() or "Local/Cloud"
    return f"bench-tc v{ver}  ·  Seed: {seed_lbl}  ·  {hw_str}  ·  github.com/train-cell/bench-tc"


def _new_fig(aspect: str, th: Dict[str, Any]) -> Tuple[Any, int]:
    w_px, h_px = ASPECT_PX.get(aspect, (1600, 900))
    dpi = 100
    fig = plt.figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=th["bg"])
    return fig, dpi


def _save_fig(fig: Any, out_base: pathlib.Path, formats: Sequence[str], dpi: int, bg: str) -> List[pathlib.Path]:
    written: List[pathlib.Path] = []
    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        dest = out_base.with_suffix(f".{ext}")
        fig.savefig(dest, format=ext, dpi=dpi, facecolor=bg)
        written.append(dest)
    plt.close(fig)
    return written


def _add_chrome(fig: Any, title: str, subtitle: str, footer: str, th: Dict[str, Any], aspect: str = "16x9") -> None:
    title_fs = {"16x9": 19.0, "square": 15.5, "carousel": 14.2}.get(aspect, 18.0)
    max_t = {"16x9": 58, "square": 50, "carousel": 48}.get(aspect, 54)
    max_s = {"16x9": 96, "square": 80, "carousel": 78}.get(aspect, 88)
    fig.text(0.04, 0.948, _short_name(title, max_t), color=th["fg"], fontsize=title_fs, fontweight="bold", family="DejaVu Sans", va="top")
    fig.text(0.04, 0.904, _short_name(subtitle, max_s), color=th["muted"], fontsize=10.5 if aspect != "carousel" else 9.8, family="DejaVu Sans", va="top")
    fig.text(0.04, 0.024, footer, color=th["muted"], fontsize=9.2 if aspect != "carousel" else 8.4, family="DejaVu Sans Mono", va="bottom")
    fig.text(0.96, 0.948, "BENCH-TC", color=th["accent"], fontsize=10.5, fontweight="bold", family="DejaVu Sans Mono", ha="right", va="top")


def _render_overview_radar(doc: Dict[str, Any], models: List[Dict[str, Any]], out_base: pathlib.Path, th: Dict[str, Any], aspect: str, formats: Sequence[str]) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    top = models[0]
    idx = (top.get("summary") or {}).get("indices") or {}
    tel = (top.get("summary") or {}).get("telemetry") or {}
    meta = top.get("metadata") or {}
    quant_str = str(meta.get("quantization") or "").strip()
    sub_parts = [f"Top: {top['model']}", str(meta.get("engine") or top.get("backend") or "local")]
    if quant_str and quant_str.lower() != "unknown":
        sub_parts.append(quant_str)
    sub_parts.append(f"{len(models)} {'model' if len(models) == 1 else 'models'}")
    sub = "  ·  ".join(sub_parts)
    _add_chrome(fig, "16-Pillar Frontier Evaluation & Executive Overview", sub, _footer_text(doc, models), th, aspect=aspect)

    # Radar axis on left (clean breathing room below subtitle + 2-column horizontal legend)
    ax_r = fig.add_axes([0.07, 0.11, 0.44, 0.60], polar=True, facecolor=th["panel"])
    angles = np.linspace(0, 2 * math.pi, len(PILLARS_16), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    ax_r.set_theta_offset(math.pi / 2)
    ax_r.set_theta_direction(-1)
    ax_r.set_ylim(0, 100)
    ax_r.set_xticks(angles)
    ax_r.set_xticklabels([PILLAR_SHORT[p] for p in PILLARS_16], color=th["muted"], fontsize=8.5)
    ax_r.tick_params(axis="x", pad=11)
    ax_r.set_yticks([25, 50, 75, 100])
    ax_r.set_yticklabels(["25", "50", "75", "100"], color=th["muted"], fontsize=7.5)
    ax_r.grid(color=th["grid"], linewidth=0.8)
    ax_r.spines["polar"].set_color(th["border"])

    for i, mr in enumerate(models[:4]):
        ps = (mr.get("summary") or {}).get("pillar_scores") or {}
        vals = [float(ps.get(p) or 0.0) for p in PILLARS_16]
        vals_closed = vals + [vals[0]]
        col = th["palette"][i % len(th["palette"])]
        ax_r.plot(angles_closed, vals_closed, color=col, linewidth=2.4, label=_short_name(mr["model"], 22))
        ax_r.fill(angles_closed, vals_closed, color=col, alpha=0.14 if i == 0 else 0.07)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.50, 1.24), ncol=2, frameon=False, labelcolor=th["fg"], fontsize=8.8, columnspacing=1.2)

    # Executive KPI panel on right
    ax_k = fig.add_axes([0.59, 0.12, 0.37, 0.72], facecolor=th["panel"])
    ax_k.set_xlim(0, 1)
    ax_k.set_ylim(0, 1)
    ax_k.axis("off")
    ax_k.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=th["panel"], edgecolor=th["border"], linewidth=1.2))

    kpis = [
        ("COMPOSITE", idx.get("composite"), th["palette"][0]),
        ("INTELLIGENCE", idx.get("intelligence"), th["palette"][1]),
        ("AGENTIC", idx.get("agentic"), th["palette"][2]),
        ("CODING", idx.get("coding"), th["palette"][3]),
        ("MULTIMODAL", idx.get("multimodal"), th["palette"][4]),
    ]
    ax_k.text(0.06, 0.93, _short_name(top["model"], 24 if aspect == "carousel" else 30), color=th["fg"], fontsize=12.0 if aspect == "carousel" else 13.5, fontweight="bold", va="top")
    ttft_s = f"{float(tel['ttft_p50_s']):.2f}s" if isinstance(tel.get("ttft_p50_s"), (int, float)) else "—"
    tps_s = f"{float(tel['decode_tps_p50']):.1f} t/s" if isinstance(tel.get("decode_tps_p50"), (int, float)) else "—"
    vram_s = f"{float(tel.get('peak_vram_gb') or 0):.1f}GB"
    cost_v = _tel_cost(tel)
    ax_k.text(0.06, 0.865, f"TTFT {ttft_s} · {tps_s} · VRAM {vram_s} · ${cost_v:.3f}", color=th["muted"], fontsize=7.8 if aspect == "carousel" else 8.8, va="top")

    for j, (lbl, val, col) in enumerate(kpis):
        y = 0.73 - j * 0.145
        v_num = float(val) if isinstance(val, (int, float)) else 0.0
        v_txt = f"{v_num:.1f}" if isinstance(val, (int, float)) else "N/A"
        ax_k.text(0.06, y + 0.045, lbl, color=th["muted"], fontsize=9, fontweight="bold")
        ax_k.text(0.94, y + 0.045, v_txt, color=th["fg"], fontsize=12.5, fontweight="bold", ha="right")
        ax_k.add_patch(plt.Rectangle((0.06, y), 0.88, 0.028, facecolor=th["grid"], edgecolor="none"))
        ax_k.add_patch(plt.Rectangle((0.06, y), 0.88 * min(1.0, v_num / 100.0), 0.028, facecolor=col, edgecolor="none"))

    return _save_fig(fig, out_base, formats, dpi, th["bg"])


def _render_leaderboard(doc: Dict[str, Any], models: List[Dict[str, Any]], out_base: pathlib.Path, th: Dict[str, Any], aspect: str, formats: Sequence[str]) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    _add_chrome(fig, "Ranked Composite Leaderboard", "Composite Index (0–100) · Decode Speed · Total Run Cost", _footer_text(doc, models), th, aspect=aspect)
    ax = fig.add_axes([0.28, 0.14, 0.67, 0.70], facecolor=th["panel"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(th["border"])
    ax.spines["bottom"].set_color(th["border"])
    ax.grid(axis="x", color=th["grid"], linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)

    ranked = sorted(models, key=lambda m: float((m.get("summary") or {}).get("indices", {}).get("composite") or 0.0))
    names = [_short_name(m["model"], 24 if aspect == "carousel" else 28) for m in ranked]
    scores = [float((m.get("summary") or {}).get("indices", {}).get("composite") or 0.0) for m in ranked]
    colors = [th["palette"][(len(ranked) - 1 - i) % len(th["palette"])] for i in range(len(ranked))]

    bars = ax.barh(range(len(ranked)), scores, color=colors, height=0.58)
    ax.set_yticks(range(len(ranked)))
    y_fs = max(8.0, min(11.0, 95.0 / max(len(ranked), 1)))
    ax.set_yticklabels(names, color=th["fg"], fontsize=y_fs, fontweight="bold")
    ax.set_xlim(0, 144)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", colors=th["muted"])
    ax.set_xlabel("Composite Index (0–100)", color=th["muted"], fontsize=10)

    tag_fs = max(7.8, min(9.5, 86.0 / max(len(ranked), 1)))
    for b, mr, sc in zip(bars, ranked, scores):
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        tps = tel.get("decode_tps_p50")
        tps_str = f"{float(tps):.1f} t/s" if isinstance(tps, (int, float)) and tps > 0 else "—"
        cost = _tel_cost(tel)
        tag = f" {sc:.1f}  ({tps_str} · ${cost:.3f})"
        ax.text(sc + 1.4, b.get_y() + b.get_height() / 2, tag, color=th["fg"], fontsize=tag_fs, va="center", fontweight="bold")

    return _save_fig(fig, out_base, formats, dpi, th["bg"])


def _render_pareto(doc: Dict[str, Any], models: List[Dict[str, Any]], out_base: pathlib.Path, th: Dict[str, Any], aspect: str, formats: Sequence[str]) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    _add_chrome(fig, "Pareto Frontier: Quality vs Cost & Decode Speed", "Dominant frontier highlighted · Upper-left (Cost) and Upper-right (Speed) win", _footer_text(doc, models), th, aspect=aspect)

    if aspect == "carousel":
        ax1 = fig.add_axes([0.11, 0.53, 0.84, 0.30], facecolor=th["panel"])
        ax2 = fig.add_axes([0.11, 0.11, 0.84, 0.30], facecolor=th["panel"])
    else:
        ax1 = fig.add_axes([0.07, 0.15, 0.40, 0.68], facecolor=th["panel"])
        ax2 = fig.add_axes([0.55, 0.15, 0.40, 0.68], facecolor=th["panel"])

    pts_cost = []
    pts_spd = []
    for i, mr in enumerate(models):
        comp = float((mr.get("summary") or {}).get("indices", {}).get("composite") or 0.0)
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        cost = _tel_cost(tel)
        tps = float(tel.get("decode_tps_p50") or 0.0)
        pts_cost.append({"label": _short_name(mr["model"], 18), "x": cost, "y": comp, "color": th["palette"][i % len(th["palette"])]})
        pts_spd.append({"label": _short_name(mr["model"], 18), "x": tps, "y": comp, "color": th["palette"][i % len(th["palette"])]})

    for ax, pts, xlabel, title, lower_better in [
        (ax1, pts_cost, "Estimated Run Cost ($ USD, lower is better)", "Quality vs Cost", True),
        (ax2, pts_spd, "Decode Speed p50 (tok/s, higher is better)", "Quality vs Decode Speed", False),
    ]:
        ax.set_title(title, color=th["fg"], fontsize=12.5, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color=th["muted"], fontsize=9.2)
        ax.set_ylabel("Composite Index (0–100)", color=th["muted"], fontsize=9.2)
        ax.grid(color=th["grid"], linestyle="--", linewidth=0.8)
        ax.tick_params(colors=th["muted"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(th["border"])
        ax.set_ylim(0, 108)

        front = compute_pareto_frontier([(p["label"], p["x"], p["y"]) for p in pts], lower_x_better=lower_better)
        if len(front) >= 2:
            ax.plot([p[1] for p in front], [p[2] for p in front], color=th["accent"], linestyle="--", linewidth=1.8, alpha=0.85, label="Pareto Frontier")

        xs = [float(p["x"]) for p in pts] or [0.0]
        x_lo, x_hi = min(xs), max(xs)
        span = x_hi - x_lo
        if span <= 1e-6:
            ax.set_xlim(x_lo - 0.01, x_lo + 0.09)
            x_left, x_right = x_lo - 0.01, x_lo + 0.09
        else:
            x_left, x_right = x_lo - 0.08 * span, x_hi + 0.36 * span
            ax.set_xlim(x_left, x_right)
        x_span = max(x_right - x_left, 1e-6)

        # True 2D bounding-box anti-collision layout: tracks (x0_frac, x1_frac, ty) for every label!
        placed_boxes: List[Tuple[float, float, float]] = []
        ordered = sorted(pts, key=lambda p: (-float(p["y"]), float(p["x"])))
        min_dy = 7.2 if aspect == "carousel" else 6.2
        char_w = 0.0155 if aspect != "carousel" else 0.0115
        for p in ordered:
            ax.scatter([p["x"]], [p["y"]], color=p["color"], s=115, zorder=5, edgecolors=th["fg"], linewidths=1.2)
            px, py = float(p["x"]), float(p["y"])
            txt = f"{p['label']} ({py:.1f})"
            w_frac = min(0.58, len(txt) * char_w + 0.03)
            px_frac = (px - x_left) / x_span
            near_right = (px_frac + 0.03 + w_frac) > 0.98
            if near_right:
                tx = px - 0.025 * x_span
                x0_f, x1_f = max(0.0, px_frac - 0.025 - w_frac), px_frac - 0.025
            else:
                tx = px + 0.025 * x_span
                x0_f, x1_f = px_frac + 0.025, min(1.0, px_frac + 0.025 + w_frac)
            ty = py
            # Search nearest non-overlapping vertical offset around py: 0, -d, +d, -2d, +2d, ...
            offsets = [0.0]
            for k_step in range(1, 16):
                offsets.extend([-k_step * min_dy, k_step * min_dy])
            for dy in offsets:
                cand_y = max(4.0, min(104.0, py + dy))
                if not any((x0_f < ox1 and ox0 < x1_f and abs(cand_y - oy) < min_dy) for ox0, ox1, oy in placed_boxes):
                    ty = cand_y
                    break
            placed_boxes.append((x0_f, x1_f, ty))
            shifted = abs(ty - py) > 1.5
            ax.annotate(
                txt,
                xy=(px, py),
                xytext=(tx, ty),
                ha="right" if near_right else "left",
                va="center",
                color=th["fg"],
                fontsize=8.2,
                fontweight="bold",
                arrowprops=({"arrowstyle": "-", "color": th["muted"], "lw": 0.8, "alpha": 0.75} if shifted else None),
            )

    return _save_fig(fig, out_base, formats, dpi, th["bg"])


def _render_heatmap(doc: Dict[str, Any], models: List[Dict[str, Any]], out_base: pathlib.Path, th: Dict[str, Any], aspect: str, formats: Sequence[str]) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    _add_chrome(fig, "16-Pillar Capability Heatmap", "Models × Pillars deterministic accuracy (0–100)", _footer_text(doc, models), th, aspect=aspect)
    ax = fig.add_axes([0.22, 0.18, 0.73, 0.65], facecolor=th["panel"])

    mat = np.zeros((len(models), len(PILLARS_16)))
    for r, mr in enumerate(models):
        ps = (mr.get("summary") or {}).get("pillar_scores") or {}
        for c, pid in enumerate(PILLARS_16):
            mat[r, c] = float(ps.get(pid) or 0.0)

    ax.imshow(mat, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(PILLARS_16)))
    ax.set_xticklabels([p.upper() for p in PILLARS_16], color=th["fg"], fontsize=9.0 if aspect != "carousel" else 7.8, fontweight="bold")
    ax.set_yticks(range(len(models)))
    y_fs = max(7.5, min(10.0, 95.0 / max(len(models), 1)))
    ax.set_yticklabels([_short_name(m["model"], 22) for m in models], color=th["fg"], fontsize=y_fs, fontweight="bold")
    for r in range(len(models)):
        for c in range(len(PILLARS_16)):
            v = mat[r, c]
            txt_col = "#0b1220" if v >= 62 else "#f8fafc"
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", color=txt_col, fontsize=8.4 if aspect != "carousel" else 7.4, fontweight="bold")
    for sp in ax.spines.values():
        sp.set_color(th["border"])

    return _save_fig(fig, out_base, formats, dpi, th["bg"])


def render_versus_battle_card(
    doc: Dict[str, Any],
    model_a: Dict[str, Any],
    model_b: Dict[str, Any],
    out_base: pathlib.Path,
    *,
    theme: str = "dark",
    aspect: str = "16x9",
    formats: Sequence[str] = ("png", "svg"),
) -> List[pathlib.Path]:
    """Render 1600x900 Head-to-Head Battle Card PNG/SVG with Exact McNemar verdict (ID-23)."""
    th = THEMES.get(theme, THEMES["dark"])
    fig, dpi = _new_fig(aspect, th)
    cmp = paired_comparison(model_a["model"], model_a.get("tasks") or [], model_b["model"], model_b.get("tasks") or [])
    sa = float((model_a.get("summary") or {}).get("indices", {}).get("composite") or 0.0)
    sb = float((model_b.get("summary") or {}).get("indices", {}).get("composite") or 0.0)
    winner = model_a["model"] if sa >= sb else model_b["model"]
    sig_s = f"Exact McNemar p={cmp['mcnemar_p']:.4f} · {'STATISTICALLY SIGNIFICANT' if cmp['significant_05'] else 'NOT SIGNIFICANT'}"
    t_lim = 18 if aspect == "16x9" else 13
    _add_chrome(fig, f"HEAD-TO-HEAD: {_short_name(model_a['model'], t_lim)} vs {_short_name(model_b['model'], t_lim)}", sig_s, _footer_text(doc, [model_a, model_b]), th, aspect=aspect)

    # Top score faceoff cards
    score_fs = 32 if aspect == "16x9" else 24
    name_fs = 13.0 if aspect == "16x9" else 10.2
    name_lim = 26 if aspect == "16x9" else 21
    for x0, mr, sc, col in [
        (0.05, model_a, sa, th["palette"][0]),
        (0.55, model_b, sb, th["palette"][1]),
    ]:
        axc = fig.add_axes([x0, 0.58, 0.40, 0.27], facecolor=th["panel"])
        axc.set_xlim(0, 1); axc.set_ylim(0, 1); axc.axis("off")
        is_win = mr["model"] == winner
        axc.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=th["panel"], edgecolor=col if is_win else th["border"], linewidth=2.5 if is_win else 1.2))
        badge = "WINNER" if is_win else "RUNNER-UP"
        axc.text(0.06, 0.86, badge, color=col, fontsize=9.8, fontweight="bold")
        axc.text(0.06, 0.68, _short_name(mr["model"], name_lim), color=th["fg"], fontsize=name_fs, fontweight="bold")
        axc.text(0.94, 0.42, f"{sc:.1f}", color=col, fontsize=score_fs, fontweight="bold", ha="right", va="center")
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        tps_s = f"{float(tel['decode_tps_p50']):.1f}" if isinstance(tel.get("decode_tps_p50"), (int, float)) else "—"
        ttft_s = f"{float(tel['ttft_p50_s']):.2f}s" if isinstance(tel.get("ttft_p50_s"), (int, float)) else "—"
        axc.text(0.06, 0.14, f"Speed: {tps_s} t/s · TTFT: {ttft_s} · Cost: ${_tel_cost(tel):.3f}", color=th["muted"], fontsize=8.4 if aspect == "carousel" else 9.0)

    fig.text(0.50, 0.715, "VS", color=th["fg"], fontsize=20, fontweight="bold", ha="center", va="center")

    # Bottom grouped pillar comparison bars
    axb = fig.add_axes([0.05, 0.12, 0.90, 0.41], facecolor=th["panel"])
    ps_a = (model_a.get("summary") or {}).get("pillar_scores") or {}
    ps_b = (model_b.get("summary") or {}).get("pillar_scores") or {}
    x = np.arange(len(PILLARS_16))
    w = 0.36
    va = [float(ps_a.get(p) or 0.0) for p in PILLARS_16]
    vb = [float(ps_b.get(p) or 0.0) for p in PILLARS_16]
    axb.bar(x - w / 2, va, width=w, color=th["palette"][0], label=_short_name(model_a["model"], 22))
    axb.bar(x + w / 2, vb, width=w, color=th["palette"][1], label=_short_name(model_b["model"], 22))
    axb.set_xticks(x)
    axb.set_xticklabels([p.upper() for p in PILLARS_16], color=th["fg"], fontsize=8.8, fontweight="bold")
    axb.set_ylim(0, 112)
    axb.tick_params(axis="y", colors=th["muted"])
    axb.grid(axis="y", color=th["grid"], linestyle="--", linewidth=0.7)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    axb.spines["left"].set_color(th["border"])
    axb.spines["bottom"].set_color(th["border"])
    axb.legend(loc="upper right", frameon=False, labelcolor=th["fg"], fontsize=9.5, ncol=2)

    return _save_fig(fig, out_base, formats, dpi, th["bg"])


def export_social_pack(
    run_path: pathlib.Path,
    out_dir: Optional[pathlib.Path] = None,
    *,
    theme: str = "dark",
    formats: Sequence[str] = ("png", "svg"),
    aspect: str = "16x9",
    model_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Export full Social Media Graph & Card Pack (PNG + SVG) from a saved run."""
    doc = _load_results_doc(run_path)
    models = list(doc.get("models") or [])
    if model_filter:
        models = [m for m in models if model_filter.lower() in str(m.get("model", "")).lower()]
    if not models:
        raise ValueError(f"No models available to export in {run_path}")
    models.sort(key=lambda m: -float((m.get("summary") or {}).get("indices", {}).get("composite") or 0.0))

    dest = pathlib.Path(out_dir) if out_dir else ((pathlib.Path(run_path) if pathlib.Path(run_path).is_dir() else pathlib.Path(run_path).parent) / "social")
    dest.mkdir(parents=True, exist_ok=True)
    th = THEMES.get(theme, THEMES["dark"])

    files: List[pathlib.Path] = []
    files += _render_overview_radar(doc, models, dest / "card_1_overview_radar", th, aspect, formats)
    files += _render_leaderboard(doc, models, dest / "card_2_leaderboard", th, aspect, formats)
    files += _render_pareto(doc, models, dest / "card_3_pareto", th, aspect, formats)
    files += _render_heatmap(doc, models, dest / "card_4_pillar_heatmap", th, aspect, formats)
    if len(models) >= 2:
        files += render_versus_battle_card(doc, models[0], models[1], dest / "card_5_versus_battle", theme=theme, aspect=aspect, formats=formats)

    return {"out_dir": str(dest), "theme": theme, "aspect": aspect, "files": [str(f) for f in files]}


def cmd_export_social(
    run_path: pathlib.Path,
    out_dir: Optional[pathlib.Path] = None,
    *,
    theme: str = "dark",
    formats: Sequence[str] = ("png", "svg"),
    aspect: str = "16x9",
    model_filter: Optional[str] = None,
) -> int:
    res = export_social_pack(run_path, out_dir, theme=theme, formats=formats, aspect=aspect, model_filter=model_filter)
    print(f"[SOCIAL] Exported {len(res['files'])} cards ({res['theme']} · {res['aspect']}) -> {res['out_dir']}")
    return 0
