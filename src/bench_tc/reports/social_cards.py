"""
Social Media Graph & Card Studio v2 (`bench-tc export-social` / `export-card`, Section D).

Signature editorial dark social palette (`#101f2a` slate, `#f6f3eb` alabaster,
`#becad1` muted ink, `#83edca` signal mint, `#ffd083` signal amber, `#405463` rules)
with ascending 3-bar `bench-tc` logo mark, distinct aspect layouts (1080x1350,
1600x900, 1200x1200), quant-preserving unique model aliases, honest paired CI verdicts
(zero fake WINNER on ties/uncertain runs), distinct N/A cells, local $0 -> memory/latency
substitution, 3-slide editorial story pack, Speed single & H2H cards, `.alt.txt` sidecars,
and post-render Matplotlib `get_window_extent()` bounds/overlap verification.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

from bench_tc.core import engine as w1
from bench_tc.core.comparison import compare_models
from bench_tc.core.schema import Comparison, VerdictCode
from bench_tc.reports.pareto import compute_pareto_frontier

ASPECT_PX: Dict[str, Tuple[int, int]] = {
    "16x9": (1600, 900),
    "square": (1200, 1200),
    "carousel": (1080, 1350),
}

THEMES: Dict[str, Dict[str, Any]] = {
    "dark": {
        "bg": "#101f2a",
        "panel": "#162937",
        "panel_alt": "#1a3040",
        "grid": "#243949",
        "border": "#405463",
        "fg": "#f6f3eb",
        "muted": "#becad1",
        "palette": ["#83edca", "#ffd083", "#64b5f6", "#f48fb1", "#b39ddb", "#ffab91"],
        "accent": "#83edca",
        "good": "#83edca",
        "warn": "#ffd083",
        "bad": "#f28b82",
        "na_fill": "#1e3342",
    },
    "obsidian": {
        "bg": "#0b141c",
        "panel": "#12202b",
        "panel_alt": "#172734",
        "grid": "#223340",
        "border": "#405463",
        "fg": "#f6f3eb",
        "muted": "#becad1",
        "palette": ["#83edca", "#ffd083", "#38bdf8", "#c084fc", "#fb7185", "#22d3ee"],
        "accent": "#83edca",
        "good": "#83edca",
        "warn": "#ffd083",
        "bad": "#f43f5e",
        "na_fill": "#1a2a36",
    },
    "light": {
        "bg": "#fcfcf8",
        "panel": "#ffffff",
        "panel_alt": "#f4f3ec",
        "grid": "#e4e6e0",
        "border": "#c9cfc8",
        "fg": "#142734",
        "muted": "#4a5d6a",
        "palette": ["#00634f", "#112e3e", "#b45309", "#1d4ed8", "#7c3aed", "#a43a24"],
        "accent": "#00634f",
        "good": "#00634f",
        "warn": "#b45309",
        "bad": "#a43a24",
        "na_fill": "#eceee9",
    },
}

PILLARS_16 = [f"p{i:02d}" for i in range(1, 17)]
PILLAR_SHORT = {
    "p01": "P01 Code", "p02": "P02 Math", "p03": "P03 STEM", "p04": "P04 IF",
    "p05": "P05 Tools", "p06": "P06 Ctx", "p07": "P07 Logic", "p08": "P08 Greek",
    "p09": "P09 Term", "p10": "P10 MCP", "p11": "P11 Search", "p12": "P12 Work",
    "p13": "P13 Sec", "p14": "P14 Plan", "p15": "P15 MM", "p16": "P16 Mem",
}

_QUANT_TOKEN_RE = re.compile(
    r"(o?q\d[a-z0-9_]*|q\d_[a-z0-9_]+|fp\d+|bf16|int\d+|\d+bit|v\d+(?:\.\d+)?|mtp|instruct|thinking|preview|\d{4,8})",
    re.IGNORECASE,
)


def _load_results_doc(path: pathlib.Path) -> Dict[str, Any]:
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "results.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _short_name(name: str, maxlen: int = 28) -> str:
    return name if len(name) <= maxlen else (name[: maxlen - 1] + "…")


def unique_short_names(names: Sequence[str], maxlen: int = 24) -> Dict[str, str]:
    """
    Generate readable, GUARANTEED-unique short aliases that preserve distinguishing
    quantization / version / revision suffixes (e.g., oQ6e vs oQ8e, v1.4 vs v2.0).
    """
    out: Dict[str, str] = {}
    raw_list = list(names)
    for n in raw_list:
        if len(n) <= maxlen:
            out[n] = n
        else:
            # Prefer preserving meaningful quant/version tokens from the tail
            parts = re.split(r"[-_/@ ]+", n)
            tail_tokens = [tok for tok in parts[1:] if _QUANT_TOKEN_RE.fullmatch(tok)]
            if tail_tokens:
                suffix = "-" + "-".join(tail_tokens[-2:])
                if len(suffix) < maxlen - 5:
                    head_len = maxlen - len(suffix) - 1
                    out[n] = f"{n[:head_len]}…{suffix}"
                else:
                    out[n] = f"{n[: max(4, maxlen - 8)]}…{n[-7:]}"
            else:
                out[n] = f"{n[: max(4, maxlen - 7)]}…{n[-6:]}"

    # Disambiguate any remaining collisions strictly by distinguishing differing substrings
    seen: Dict[str, List[str]] = {}
    for n in raw_list:
        seen.setdefault(out[n], []).append(n)
    for alias, group in seen.items():
        if len(group) <= 1:
            continue
        # Find longest common prefix & suffix to isolate the differentiating token
        lcp = 0
        min_l = min(len(x) for x in group)
        while lcp < min_l and len({x[lcp] for x in group}) == 1:
            lcp += 1
        for idx, orig in enumerate(group):
            diff_seg = orig[lcp:].strip("-_/@ ")
            diff_tok = re.split(r"[-_/@ ]+", diff_seg)[0] if diff_seg else str(idx + 1)
            suffix = f"·{diff_tok[:8]}"
            head_len = max(4, maxlen - len(suffix) - 1)
            cand = f"{orig[:head_len]}…{suffix}"
            # Final uniqueness guarantee
            if cand in out.values() and out[orig] != cand:
                cand = f"{orig[: max(3, maxlen - 4)]}#{idx + 1}"
            out[orig] = cand
    return out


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
    return f"bench-tc v{ver}  ·  Seed {seed_lbl}  ·  {hw_str}  ·  deterministic eval"


def _new_fig(aspect: str, th: Dict[str, Any]) -> Tuple[Any, int]:
    w_px, h_px = ASPECT_PX.get(aspect, (1600, 900))
    dpi = 100
    fig = plt.figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=th["bg"])
    return fig, dpi


def verify_figure_layout(fig: Any, *, margin_px: float = 2.0, min_overlap_px2: float = 18.0) -> Dict[str, Any]:
    """
    Draw Matplotlib canvas and verify via exact `get_window_extent(renderer)`:
      1. Every visible text label lies inside figure canvas bounds `[0, W] x [0, H]`.
      2. No two visible non-empty text labels overlap significantly.
    Returns structured diagnostics (never raises unless caller asserts on violations).
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.get_size_inches() * fig.dpi
    out_of_bounds: List[Dict[str, Any]] = []
    overlaps: List[Dict[str, Any]] = []

    boxes: List[Tuple[str, float, float, float, float]] = []
    texts: List[Any] = list(fig.texts)
    for ax in fig.axes:
        texts.extend(ax.texts)
        if ax.axison:
            xlo, xhi = sorted(ax.get_xlim())
            ylo, yhi = sorted(ax.get_ylim())
            for tk, lbl in zip(ax.get_xticks(), ax.get_xticklabels()):
                if lbl.get_visible() and lbl.get_text().strip() and (xlo - 1e-9 <= float(tk) <= xhi + 1e-9):
                    texts.append(lbl)
            for tk, lbl in zip(ax.get_yticks(), ax.get_yticklabels()):
                if lbl.get_visible() and lbl.get_text().strip() and (ylo - 1e-9 <= float(tk) <= yhi + 1e-9):
                    texts.append(lbl)
        if ax.title and ax.title.get_visible() and ax.title.get_text().strip():
            texts.append(ax.title)

    from matplotlib.text import Text

    for t in texts:
        if not t.get_visible():
            continue
        txt = (t.get_text() or "").strip()
        if not txt:
            continue
        try:
            # Measure strictly the text glyph box (not Annotation leader-line arrow extents!)
            bb = Text.get_window_extent(t, renderer=renderer)
        except Exception:
            continue
        if bb.width <= 0.5 or bb.height <= 0.5:
            continue
        x0, y0, x1, y1 = float(bb.x0), float(bb.y0), float(bb.x1), float(bb.y1)
        if x0 < -margin_px or y0 < -margin_px or x1 > w_px + margin_px or y1 > h_px + margin_px:
            out_of_bounds.append({"text": txt[:40], "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "canvas": [round(float(w_px), 1), round(float(h_px), 1)]})
        boxes.append((txt[:40], x0, y0, x1, y1))

    for i in range(len(boxes)):
        t1, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, bx0, by0, bx1, by1 = boxes[j]
            ix = min(ax1, bx1) - max(ax0, bx0)
            iy = min(ay1, by1) - max(ay0, by0)
            if ix > 2.0 and iy > 2.0 and (ix * iy) >= min_overlap_px2:
                overlaps.append({"a": t1, "b": t2, "area_px2": round(ix * iy, 1)})

    return {
        "ok": (len(out_of_bounds) == 0 and len(overlaps) == 0),
        "checked_labels": len(boxes),
        "out_of_bounds": out_of_bounds,
        "overlaps": overlaps,
    }


def _save_fig(
    fig: Any,
    out_base: pathlib.Path,
    formats: Sequence[str],
    dpi: int,
    bg: str,
    *,
    alt_text: Optional[str] = None,
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    if layout_reports is not None:
        layout_reports[out_base.name] = verify_figure_layout(fig)
    written: List[pathlib.Path] = []
    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        dest = out_base.with_suffix(f".{ext}")
        fig.savefig(dest, format=ext, dpi=dpi, facecolor=bg)
        written.append(dest)
    if alt_text:
        out_base.with_suffix(".alt.txt").write_text(alt_text.strip() + "\n", encoding="utf-8")
    plt.close(fig)
    return written


def _draw_logo_mark(fig: Any, th: Dict[str, Any], aspect: str) -> None:
    """Render the ascending 3-bar `bench-tc` editorial signature mark in the top-right corner."""
    # Dedicated mini axis in top-right so aspect ratio never distorts the 3 bars
    if aspect == "16x9":
        ax_logo = fig.add_axes([0.845, 0.905, 0.115, 0.055], facecolor="none")
    elif aspect == "square":
        ax_logo = fig.add_axes([0.805, 0.915, 0.155, 0.048], facecolor="none")
    else:  # carousel 1080x1350
        ax_logo = fig.add_axes([0.785, 0.922, 0.175, 0.042], facecolor="none")
    ax_logo.set_xlim(0, 10)
    ax_logo.set_ylim(0, 3)
    ax_logo.axis("off")
    # Three ascending bars
    ax_logo.add_patch(Rectangle((0.2, 0.55), 0.55, 0.75, facecolor=th["muted"], edgecolor="none"))
    ax_logo.add_patch(Rectangle((1.0, 0.55), 0.55, 1.35, facecolor=th["warn"], edgecolor="none"))
    ax_logo.add_patch(Rectangle((1.8, 0.55), 0.55, 1.95, facecolor=th["accent"], edgecolor="none"))
    ax_logo.text(2.85, 1.48, "bench-tc", color=th["fg"], fontsize=11.0 if aspect != "carousel" else 10.2, fontweight="bold", family="DejaVu Sans", va="center", ha="left")


def _add_chrome(fig: Any, title: str, subtitle: str, footer: str, th: Dict[str, Any], aspect: str = "16x9", eyebrow: str = "") -> None:
    title_fs = {"16x9": 18.5, "square": 15.0, "carousel": 14.0}.get(aspect, 17.5)
    sub_fs = {"16x9": 10.4, "square": 9.6, "carousel": 9.2}.get(aspect, 10.0)
    max_t = {"16x9": 50, "square": 42, "carousel": 38}.get(aspect, 48)
    max_s = {"16x9": 92, "square": 76, "carousel": 68}.get(aspect, 84)

    top_y = 0.954 if aspect != "carousel" else 0.960
    sub_y = 0.902 if aspect == "16x9" else (0.910 if aspect == "square" else 0.922)
    rule_y = 0.870 if aspect == "16x9" else (0.884 if aspect == "square" else 0.898)

    if eyebrow:
        fig.text(0.04, top_y + 0.014, eyebrow.upper(), color=th["accent"], fontsize=8.0, fontweight="bold", family="DejaVu Sans Mono", va="top")
        top_y -= 0.018
        sub_y -= 0.014

    fig.text(0.04, top_y, _short_name(title, max_t), color=th["fg"], fontsize=title_fs, fontweight="bold", family="DejaVu Sans", va="top")
    fig.text(0.04, sub_y, _short_name(subtitle, max_s), color=th["muted"], fontsize=sub_fs, family="DejaVu Sans", va="top")
    fig.text(0.04, 0.022, _short_name(footer, 98 if aspect == "16x9" else 76), color=th["muted"], fontsize=8.8 if aspect != "carousel" else 8.0, family="DejaVu Sans Mono", va="bottom")

    # Subtle structural divider rules
    line_top = plt.Line2D([0.04, 0.96], [rule_y, rule_y], transform=fig.transFigure, color=th["border"], linewidth=0.9, alpha=0.8)
    line_bot = plt.Line2D([0.04, 0.96], [0.052, 0.052], transform=fig.transFigure, color=th["border"], linewidth=0.8, alpha=0.65)
    fig.add_artist(line_top)
    fig.add_artist(line_bot)
    _draw_logo_mark(fig, th, aspect)


def _render_overview_radar(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    aliases = unique_short_names([str(m["model"]) for m in models], maxlen=20 if aspect == "carousel" else 24)
    top = models[0]
    idx = (top.get("summary") or {}).get("indices") or {}
    tel = (top.get("summary") or {}).get("telemetry") or {}
    cov = (top.get("summary") or {}).get("coverage") or {}
    meta = top.get("metadata") or {}
    quant_str = str(meta.get("quantization") or "").strip()
    sub_parts = [f"Lead: {aliases[top['model']]}", str(meta.get("engine") or top.get("backend") or "local")]
    if quant_str and quant_str.lower() != "unknown":
        sub_parts.append(quant_str)
    sub_parts.append(f"{len(models)} {'model' if len(models) == 1 else 'models'}")
    sub_parts.append(f"{cov.get('pillars_scored_16', 16)}/16 pillars")
    _add_chrome(fig, "16-Pillar Frontier Evaluation Overview", "  ·  ".join(sub_parts), _footer_text(doc, models), th, aspect=aspect)

    # Distinct aspect geometries: 4:5 portrait stacks radar above KPIs; 16:9 & square use balanced split
    if aspect == "carousel":
        ax_r = fig.add_axes([0.15, 0.43, 0.70, 0.37], polar=True, facecolor=th["panel"])
        ax_k = fig.add_axes([0.06, 0.08, 0.88, 0.30], facecolor=th["panel"])
    elif aspect == "square":
        ax_r = fig.add_axes([0.07, 0.14, 0.45, 0.56], polar=True, facecolor=th["panel"])
        ax_k = fig.add_axes([0.58, 0.12, 0.38, 0.68], facecolor=th["panel"])
    else:  # 16x9
        ax_r = fig.add_axes([0.07, 0.11, 0.43, 0.58], polar=True, facecolor=th["panel"])
        ax_k = fig.add_axes([0.58, 0.11, 0.38, 0.71], facecolor=th["panel"])

    angles = np.linspace(0, 2 * math.pi, len(PILLARS_16), endpoint=False).tolist()
    angles_closed = angles + [angles[0]]
    ax_r.set_theta_offset(math.pi / 2)
    ax_r.set_theta_direction(-1)
    ax_r.set_ylim(0, 100)
    ax_r.set_xticks(angles)
    ax_r.set_xticklabels([p.upper() for p in PILLARS_16], color=th["muted"], fontsize=8.0 if aspect != "carousel" else 8.4, fontweight="bold")
    ax_r.tick_params(axis="x", pad=8)
    ax_r.set_yticks([25, 50, 75, 100])
    ax_r.set_yticklabels(["", "50", "", "100"], color=th["muted"], fontsize=7.0)
    ax_r.grid(color=th["grid"], linewidth=0.8)
    ax_r.spines["polar"].set_color(th["border"])

    for i, mr in enumerate(models[:4]):
        ps = (mr.get("summary") or {}).get("pillar_scores") or {}
        vals = [float(ps.get(p) or 0.0) for p in PILLARS_16]
        vals_closed = vals + [vals[0]]
        col = th["palette"][i % len(th["palette"])]
        ax_r.plot(angles_closed, vals_closed, color=col, linewidth=2.3, label=aliases[mr["model"]])
        ax_r.fill(angles_closed, vals_closed, color=col, alpha=0.14 if i == 0 else 0.06)
    ax_r.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 1.24 if aspect != "carousel" else 1.22),
        ncol=2,
        frameon=False,
        labelcolor=th["fg"],
        fontsize=8.2,
        columnspacing=1.0,
    )

    ax_k.set_xlim(0, 1)
    ax_k.set_ylim(0, 1)
    ax_k.axis("off")
    ax_k.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.01,rounding_size=0.025", facecolor=th["panel"], edgecolor=th["border"], linewidth=1.2))

    kpis = [
        ("COMPOSITE", idx.get("composite"), th["palette"][0]),
        ("INTELLIGENCE", idx.get("intelligence"), th["palette"][1]),
        ("AGENTIC", idx.get("agentic"), th["palette"][2]),
        ("CODING", idx.get("coding"), th["palette"][3]),
        ("MULTIMODAL", idx.get("multimodal"), th["palette"][4]),
    ]
    ttft_s = f"{float(tel['ttft_p50_s']):.2f}s" if isinstance(tel.get("ttft_p50_s"), (int, float)) else "—"
    tps_s = f"{float(tel['decode_tps_p50']):.1f} t/s" if isinstance(tel.get("decode_tps_p50"), (int, float)) else "—"
    vram_s = f"{float(tel.get('peak_vram_gb') or 0):.1f}GB"
    cost_v = _tel_cost(tel)
    cost_tag = f"${cost_v:.3f}" if cost_v > 0 else "local $0"
    ax_k.text(0.05, 0.93, aliases[top["model"]], color=th["fg"], fontsize=12.5 if aspect != "carousel" else 11.5, fontweight="bold", va="top")
    ax_k.text(0.05, 0.83 if aspect != "carousel" else 0.78, f"TTFT {ttft_s} · {tps_s} · Mem {vram_s} · {cost_tag}", color=th["muted"], fontsize=8.4, va="top")

    if aspect == "carousel":
        # Compact 5-column horizontal KPI tiles inside bottom panel
        for j, (lbl, val, col) in enumerate(kpis):
            x0 = 0.04 + j * 0.19
            v_num = float(val) if isinstance(val, (int, float)) else None
            v_txt = f"{v_num:.1f}" if v_num is not None else "N/A"
            ax_k.add_patch(Rectangle((x0, 0.14), 0.17, 0.50, facecolor=th["panel_alt"], edgecolor=th["border"], linewidth=0.8))
            ax_k.text(x0 + 0.085, 0.55, lbl[:7], color=th["muted"], fontsize=7.5, fontweight="bold", ha="center", va="center")
            ax_k.text(x0 + 0.085, 0.34, v_txt, color=col if v_num is not None else th["muted"], fontsize=12.0, fontweight="bold", ha="center", va="center")
    else:
        for j, (lbl, val, col) in enumerate(kpis):
            y = 0.70 - j * 0.14
            v_num = float(val) if isinstance(val, (int, float)) else None
            v_txt = f"{v_num:.1f}" if v_num is not None else "N/A"
            ax_k.text(0.05, y + 0.045, lbl, color=th["muted"], fontsize=8.8, fontweight="bold")
            ax_k.text(0.95, y + 0.045, v_txt, color=th["fg"] if v_num is not None else th["muted"], fontsize=11.5, fontweight="bold", ha="right")
            ax_k.add_patch(Rectangle((0.05, y), 0.90, 0.026, facecolor=th["grid"], edgecolor="none"))
            if v_num is not None:
                ax_k.add_patch(Rectangle((0.05, y), 0.90 * min(1.0, max(0.0, v_num) / 100.0), 0.026, facecolor=col, edgecolor="none"))

    alt = (
        f"16-Pillar Overview Radar for {top['model']} (Composite {idx.get('composite', 'N/A')}, "
        f"Intelligence {idx.get('intelligence', 'N/A')}, Agentic {idx.get('agentic', 'N/A')}, "
        f"Coding {idx.get('coding', 'N/A')}, Multimodal {idx.get('multimodal', 'N/A')})."
    )
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


def _render_leaderboard_page(
    doc: Dict[str, Any],
    all_models: List[Dict[str, Any]],
    page_models: List[Dict[str, Any]],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    *,
    page_idx: int = 1,
    total_pages: int = 1,
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    aliases = unique_short_names([str(m["model"]) for m in all_models], maxlen=20 if aspect == "carousel" else 26)
    any_cost = any(_tel_cost((m.get("summary") or {}).get("telemetry") or {}) > 0 for m in all_models)
    metric_sub = "Composite (0–100) · Decode Speed · Est. Cost" if any_cost else "Composite (0–100) · Decode Speed · Peak Memory (Local $0)"
    if total_pages > 1:
        metric_sub += f"  ·  Page {page_idx}/{total_pages} ({len(all_models)} models)"
    _add_chrome(fig, "Ranked Composite Leaderboard", metric_sub, _footer_text(doc, all_models), th, aspect=aspect)

    left_margin = 0.27 if aspect != "carousel" else 0.30
    ax = fig.add_axes([left_margin, 0.13, 0.94 - left_margin, 0.69], facecolor=th["panel"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(th["border"])
    ax.spines["bottom"].set_color(th["border"])
    ax.grid(axis="x", color=th["grid"], linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)

    # Bottom-to-top display order so rank #1 is at the top
    ordered = list(reversed(page_models))
    names = [aliases[m["model"]] for m in ordered]
    scores = [float((m.get("summary") or {}).get("indices", {}).get("composite") or 0.0) for m in ordered]
    raw_comps = [(m.get("summary") or {}).get("indices", {}).get("composite") for m in ordered]
    colors = [th["palette"][(len(ordered) - 1 - i) % len(th["palette"])] for i in range(len(ordered))]

    bars = ax.barh(range(len(ordered)), scores, color=colors, height=0.52)
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(names, color=th["fg"], fontsize=9.8 if aspect != "carousel" else 8.8, fontweight="bold")
    ax.set_xlim(0, 152)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", colors=th["muted"])
    ax.set_xlabel("Composite Index (0–100 · N/A shown distinctly)", color=th["muted"], fontsize=9.5)

    for b, mr, sc, raw_c in zip(bars, ordered, scores, raw_comps):
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        tps = tel.get("decode_tps_p50")
        tps_str = f"{float(tps):.1f} t/s" if isinstance(tps, (int, float)) and tps > 0 else "—"
        cost = _tel_cost(tel)
        vram = float(tel.get("peak_vram_gb") or 0.0)
        sc_txt = f"{sc:.1f}" if isinstance(raw_c, (int, float)) else "N/A"
        tail = f"${cost:.3f}" if (any_cost or cost > 0) else (f"{vram:.1f}GB" if vram > 0 else "local")
        tag = f" {sc_txt}  ({tps_str} · {tail})"
        ax.text(sc + 1.8, b.get_y() + b.get_height() / 2, tag, color=th["fg"], fontsize=8.8 if aspect != "carousel" else 8.0, va="center", fontweight="bold")

    alt_lines = [f"Ranked Composite Leaderboard (Page {page_idx}/{total_pages}):"]
    for i, mr in enumerate(page_models, 1):
        c = (mr.get("summary") or {}).get("indices", {}).get("composite")
        alt_lines.append(f"  {i}. {mr['model']}: Composite {c if c is not None else 'N/A'}")
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text="\n".join(alt_lines), layout_reports=layout_reports)


def _render_leaderboard(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    layout_reports: Optional[Dict[str, Any]] = None,
    paginated_out: Optional[List[pathlib.Path]] = None,
) -> List[pathlib.Path]:
    page_size = 5
    pages = [models[i : i + page_size] for i in range(0, len(models), page_size)] or [models]
    primary = _render_leaderboard_page(
        doc, models, pages[0], out_base, th, aspect, formats,
        page_idx=1, total_pages=len(pages), layout_reports=layout_reports,
    )
    if paginated_out is not None and len(pages) > 1:
        for p_idx, chunk in enumerate(pages[1:], start=2):
            p_base = out_base.parent / f"{out_base.name}_page{p_idx}"
            paginated_out.extend(
                _render_leaderboard_page(
                    doc, models, chunk, p_base, th, aspect, formats,
                    page_idx=p_idx, total_pages=len(pages), layout_reports=layout_reports,
                )
            )
    return primary


def _render_pareto(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    aliases = unique_short_names([str(m["model"]) for m in models], maxlen=16)

    any_cost = any(_tel_cost((m.get("summary") or {}).get("telemetry") or {}) > 0 for m in models)
    any_vram = any(float(((m.get("summary") or {}).get("telemetry") or {}).get("peak_vram_gb") or 0.0) > 0 for m in models)
    any_ttft = any(isinstance(((m.get("summary") or {}).get("telemetry") or {}).get("ttft_p50_s"), (int, float)) for m in models)

    if any_cost:
        left_title = "Quality vs Run Cost"
        left_xlabel = "Estimated Run Cost ($ USD, lower better)"
        left_key = "cost"
        sub = "Dominant frontier highlighted · Upper-left (Cost) and Upper-right (Speed) win"
    elif any_vram:
        left_title = "Quality vs Peak Memory (Local $0)"
        left_xlabel = "Peak Footprint (GB, lower better)"
        left_key = "vram"
        sub = "All models $0 local · Showing Memory Footprint & Decode Speed frontiers"
    elif any_ttft:
        left_title = "Quality vs TTFT Latency (Local $0)"
        left_xlabel = "TTFT p50 (seconds, lower better)"
        left_key = "ttft"
        sub = "All models $0 local · Showing TTFT Latency & Decode Speed frontiers"
    else:
        left_title = "Quality vs Cost"
        left_xlabel = "Estimated Run Cost ($ USD)"
        left_key = "cost"
        sub = "Efficiency comparison across evaluated models"

    _add_chrome(fig, "Efficiency Pareto Frontier", sub, _footer_text(doc, models), th, aspect=aspect)

    if aspect == "carousel":
        ax1 = fig.add_axes([0.12, 0.50, 0.82, 0.31], facecolor=th["panel"])
        ax2 = fig.add_axes([0.12, 0.10, 0.82, 0.31], facecolor=th["panel"])
    else:
        ax1 = fig.add_axes([0.07, 0.14, 0.40, 0.65], facecolor=th["panel"])
        ax2 = fig.add_axes([0.55, 0.14, 0.40, 0.65], facecolor=th["panel"])

    # Display up to 8 top models clearly to keep scatter legible with zero collisions
    shown = models[:8]
    pts_left: List[Dict[str, Any]] = []
    pts_spd: List[Dict[str, Any]] = []
    for i, mr in enumerate(shown):
        comp_raw = (mr.get("summary") or {}).get("indices", {}).get("composite")
        if comp_raw is None:
            continue
        comp = float(comp_raw)
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        if left_key == "cost":
            lx = _tel_cost(tel)
        elif left_key == "vram":
            lx = float(tel.get("peak_vram_gb") or 0.0)
        else:
            lx = float(tel.get("ttft_p50_s") or 0.0)
        tps = float(tel.get("decode_tps_p50") or 0.0)
        pts_left.append({"label": aliases[mr["model"]], "x": lx, "y": comp, "color": th["palette"][i % len(th["palette"])]})
        pts_spd.append({"label": aliases[mr["model"]], "x": tps, "y": comp, "color": th["palette"][i % len(th["palette"])]})

    for ax, pts, xlabel, title, lower_better in [
        (ax1, pts_left, left_xlabel, left_title, True),
        (ax2, pts_spd, "Decode Speed p50 (tok/s, higher better)", "Quality vs Decode Speed", False),
    ]:
        ax.set_title(title, color=th["fg"], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color=th["muted"], fontsize=9.0)
        ax.set_ylabel("Composite (0–100)", color=th["muted"], fontsize=9.0)
        ax.grid(color=th["grid"], linestyle="--", linewidth=0.8)
        ax.tick_params(colors=th["muted"], labelsize=8.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(th["border"])
        ax.set_ylim(-2, 112)
        if not pts:
            ax.text(0.5, 0.5, "No scored composite data", color=th["muted"], ha="center", va="center", transform=ax.transAxes)
            continue

        front = compute_pareto_frontier([(p["label"], p["x"], p["y"]) for p in pts], lower_x_better=lower_better)
        if len(front) >= 2:
            ax.plot([p[1] for p in front], [p[2] for p in front], color=th["accent"], linestyle="--", linewidth=1.8, alpha=0.88)

        xs = [float(p["x"]) for p in pts]
        x_lo, x_hi = min(xs), max(xs)
        span = x_hi - x_lo
        if span <= 1e-6:
            x_left, x_right = x_lo - 0.1, x_lo + 1.0
        else:
            x_left, x_right = x_lo - 0.10 * span, x_hi + 0.42 * span
        ax.set_xlim(x_left, x_right)
        x_span = max(x_right - x_left, 1e-6)

        placed_boxes: List[Tuple[float, float, float]] = []
        ordered = sorted(pts, key=lambda p: (-float(p["y"]), float(p["x"])))
        min_dy = 9.5 if aspect == "carousel" else 8.2
        char_w = 0.017 if aspect != "carousel" else 0.013
        for p in ordered:
            ax.scatter([p["x"]], [p["y"]], color=p["color"], s=105, zorder=5, edgecolors=th["fg"], linewidths=1.1)
            px, py = float(p["x"]), float(p["y"])
            txt = f"{p['label']} ({py:.1f})"
            w_frac = min(0.56, len(txt) * char_w + 0.04)
            px_frac = (px - x_left) / x_span
            near_right = (px_frac + 0.03 + w_frac) > 0.96
            if near_right:
                tx = px - 0.03 * x_span
                x0_f, x1_f = max(0.02, px_frac - 0.03 - w_frac), px_frac - 0.03
            else:
                tx = px + 0.03 * x_span
                x0_f, x1_f = px_frac + 0.03, min(0.98, px_frac + 0.03 + w_frac)
            ty = max(6.0, min(104.0, py))
            offsets = [0.0]
            for k_step in range(1, 18):
                offsets.extend([-k_step * min_dy, k_step * min_dy])
            for dy in offsets:
                cand_y = max(6.0, min(104.0, py + dy))
                if not any((x0_f < ox1 and ox0 < x1_f and abs(cand_y - oy) < min_dy) for ox0, ox1, oy in placed_boxes):
                    ty = cand_y
                    break
            placed_boxes.append((x0_f, x1_f, ty))
            shifted = abs(ty - py) > 2.0
            ax.annotate(
                txt,
                xy=(px, py),
                xytext=(tx, ty),
                ha="right" if near_right else "left",
                va="center",
                color=th["fg"],
                fontsize=7.8,
                fontweight="bold",
                arrowprops=({"arrowstyle": "-", "color": th["muted"], "lw": 0.8, "alpha": 0.7} if shifted else None),
            )

    alt = f"Efficiency Pareto Frontier: {left_title} and Quality vs Decode Speed across {len(shown)} models."
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


def _render_heatmap(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    fig, dpi = _new_fig(aspect, th)
    shown = models[:8]
    aliases = unique_short_names([str(m["model"]) for m in shown], maxlen=18 if aspect == "carousel" else 22)
    sub = f"Deterministic accuracy (0–100) · N/A cells separated from 0 · Showing {len(shown)}/{len(models)} models"
    _add_chrome(fig, "16-Pillar Capability Matrix", sub, _footer_text(doc, models), th, aspect=aspect)

    left_m = 0.24 if aspect != "carousel" else 0.27
    ax = fig.add_axes([left_m, 0.16, 0.96 - left_m, 0.65], facecolor=th["panel"])

    mat = np.full((len(shown), len(PILLARS_16)), np.nan)
    for r, mr in enumerate(shown):
        ps = (mr.get("summary") or {}).get("pillar_scores") or {}
        for c, pid in enumerate(PILLARS_16):
            val = ps.get(pid)
            if isinstance(val, (int, float)):
                mat[r, c] = float(val)

    cmap = plt.get_cmap("YlGnBu").with_extremes(bad=th["na_fill"])
    masked = np.ma.masked_invalid(mat)
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(range(len(PILLARS_16)))
    ax.set_xticklabels([p.upper() for p in PILLARS_16], color=th["fg"], fontsize=8.2 if aspect != "carousel" else 7.0, fontweight="bold")
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([aliases[m["model"]] for m in shown], color=th["fg"], fontsize=8.6 if aspect != "carousel" else 7.6, fontweight="bold")

    cell_fs = 7.6 if aspect != "carousel" else 6.4
    for r in range(len(shown)):
        for c in range(len(PILLARS_16)):
            v = mat[r, c]
            if np.isnan(v):
                ax.text(c, r, "N/A", ha="center", va="center", color=th["muted"], fontsize=cell_fs - 0.6, fontweight="bold")
            else:
                txt_col = "#101f2a" if v < 52 else "#f6f3eb"
                ax.text(c, r, f"{v:.0f}", ha="center", va="center", color=txt_col, fontsize=cell_fs, fontweight="bold")
    for sp in ax.spines.values():
        sp.set_color(th["border"])

    alt = f"16-Pillar Capability Matrix comparing {len(shown)} models with distinct N/A cells."
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


def render_versus_battle_card(
    doc: Dict[str, Any],
    model_a: Dict[str, Any],
    model_b: Dict[str, Any],
    out_base: pathlib.Path,
    *,
    theme: str = "dark",
    aspect: str = "16x9",
    formats: Sequence[str] = ("png", "svg"),
    lang: str = "en",
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    """
    Render Head-to-Head Battle Card using `compare_models()` paired cluster bootstrap + McNemar.
    NEVER prints a fake 'WINNER' badge when 95% CI crosses zero or |Δ| < 1.0!
    """
    th = THEMES.get(theme, THEMES["dark"])
    fig, dpi = _new_fig(aspect, th)
    aliases = unique_short_names([str(model_a["model"]), str(model_b["model"])], maxlen=24 if aspect == "16x9" else 18)
    na = aliases[model_a["model"]]
    nb = aliases[model_b["model"]]

    cmp: Comparison = compare_models(model_a, model_b, resamples=4000, seed=42)
    sa = (model_a.get("summary") or {}).get("indices", {}).get("composite")
    sb = (model_b.get("summary") or {}).get("indices", {}).get("composite")
    sa_txt = f"{float(sa):.1f}" if isinstance(sa, (int, float)) else "N/A"
    sb_txt = f"{float(sb):.1f}" if isinstance(sb, (int, float)) else "N/A"

    delta_txt = f"{cmp.delta:+.2f} pp" if cmp.delta is not None else "N/A"
    ci_txt = f"[{cmp.ci_95[0]:+.2f}, {cmp.ci_95[1]:+.2f}]" if cmp.ci_95 is not None else "N/A"
    mc_p = cmp.mcnemar.get("p_value")
    mc_txt = f"McNemar p={mc_p:.4f}" if isinstance(mc_p, (int, float)) else "McNemar N/A"
    sub = f"Δ (B−A) = {delta_txt} · 95% CI {ci_txt} · {mc_txt} · {cmp.verdict_en}"
    _add_chrome(fig, f"Head-to-Head: {na} vs {nb}", sub, _footer_text(doc, [model_a, model_b]), th, aspect=aspect)

    # Top faceoff cards with HONEST badges
    if cmp.verdict_code == VerdictCode.A_SUPERIOR:
        badge_a, col_a = "CLEAR WIN", th["good"]
        badge_b, col_b = "BASELINE", th["muted"]
    elif cmp.verdict_code == VerdictCode.B_SUPERIOR:
        badge_a, col_a = "BASELINE", th["muted"]
        badge_b, col_b = "CLEAR WIN", th["good"]
    elif cmp.verdict_code == VerdictCode.INCOMPATIBLE:
        badge_a, col_a = "INCOMPATIBLE", th["bad"]
        badge_b, col_b = "INCOMPATIBLE", th["bad"]
    else:
        badge_a, col_a = "UNCERTAIN / TIE", th["warn"]
        badge_b, col_b = "UNCERTAIN / TIE", th["warn"]

    score_fs = 28 if aspect == "16x9" else 22
    name_fs = 12.0 if aspect == "16x9" else 10.0
    card_y = 0.56 if aspect != "carousel" else 0.62
    card_h = 0.26 if aspect != "carousel" else 0.22

    for x0, mr, alias_n, sc_txt, badge, bcol, bar_col in [
        (0.04, model_a, na, sa_txt, badge_a, col_a, th["palette"][0]),
        (0.54, model_b, nb, sb_txt, badge_b, col_b, th["palette"][1]),
    ]:
        axc = fig.add_axes([x0, card_y, 0.42, card_h], facecolor=th["panel"])
        axc.set_xlim(0, 1)
        axc.set_ylim(0, 1)
        axc.axis("off")
        is_clear = badge == "CLEAR WIN"
        axc.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor=th["panel"], edgecolor=bcol if is_clear else th["border"], linewidth=2.2 if is_clear else 1.2))
        axc.text(0.05, 0.86, badge, color=bcol, fontsize=9.0, fontweight="bold", family="DejaVu Sans Mono")
        axc.text(0.05, 0.64, alias_n, color=th["fg"], fontsize=name_fs, fontweight="bold")
        axc.text(0.95, 0.48, sc_txt, color=bar_col, fontsize=score_fs, fontweight="bold", ha="right", va="center")
        tel = (mr.get("summary") or {}).get("telemetry") or {}
        tps_s = f"{float(tel['decode_tps_p50']):.1f} t/s" if isinstance(tel.get("decode_tps_p50"), (int, float)) else "—"
        ttft_s = f"{float(tel['ttft_p50_s']):.2f}s" if isinstance(tel.get("ttft_p50_s"), (int, float)) else "—"
        cost = _tel_cost(tel)
        cost_s = f"${cost:.3f}" if cost > 0 else "local"
        axc.text(0.05, 0.14, f"{tps_s} · TTFT {ttft_s} · {cost_s}", color=th["muted"], fontsize=8.2)

    fig.text(0.50, card_y + card_h / 2, "VS", color=th["fg"], fontsize=15, fontweight="bold", ha="center", va="center")

    # Bottom grouped pillar comparison bars
    axb = fig.add_axes([0.06, 0.11, 0.89, 0.40 if aspect != "carousel" else 0.45], facecolor=th["panel"])
    ps_a = (model_a.get("summary") or {}).get("pillar_scores") or {}
    ps_b = (model_b.get("summary") or {}).get("pillar_scores") or {}
    x = np.arange(len(PILLARS_16))
    w = 0.36
    va = [float(ps_a.get(p) or 0.0) for p in PILLARS_16]
    vb = [float(ps_b.get(p) or 0.0) for p in PILLARS_16]
    axb.bar(x - w / 2, va, width=w, color=th["palette"][0], label=na)
    axb.bar(x + w / 2, vb, width=w, color=th["palette"][1], label=nb)
    axb.set_xticks(x)
    axb.set_xticklabels([p.upper() for p in PILLARS_16], color=th["fg"], fontsize=8.0 if aspect != "carousel" else 6.8, fontweight="bold")
    axb.set_ylim(0, 115)
    axb.tick_params(axis="y", colors=th["muted"], labelsize=8.5)
    axb.grid(axis="y", color=th["grid"], linestyle="--", linewidth=0.7)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    axb.spines["left"].set_color(th["border"])
    axb.spines["bottom"].set_color(th["border"])
    axb.legend(loc="upper right", frameon=False, labelcolor=th["fg"], fontsize=8.8, ncol=2)

    alt = (
        f"Head-to-Head Battle Card: {model_a['model']} ({sa_txt}) vs {model_b['model']} ({sb_txt}). "
        f"Verdict: {cmp.verdict_en}. Delta (B-A)={delta_txt}, 95% CI {ci_txt}."
    )
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


# =============================================================================
# FULL-BLEED EDITORIAL PIXEL HELPERS (ICONIC AUDIT DESIGN SYSTEM)
# =============================================================================


def _el_num(val: float, dec: int = 2, *, lang: str = "en", signed: bool = False) -> str:
    fmt = f"{val:+.{dec}f}" if signed else f"{val:.{dec}f}"
    fmt = fmt.replace("-", "\u2212")
    if lang == "el":
        fmt = fmt.replace(".", ",")
    return fmt


def _extract_seeds_and_fingerprint(doc: Dict[str, Any], models: Sequence[Dict[str, Any]]) -> Tuple[str, str, int]:
    """Extract real seed list (e.g. '42 · 142 · 242'), deterministic 12-char hash, and seed count."""
    seed_set = set()
    hasher = hashlib.sha256()
    for mr in models:
        mname = str(mr.get("model") or "")
        for t in (mr.get("tasks") or []):
            tid = str(t.get("task_id") or "")
            m_s = re.search(r"_s(\d+)$", tid)
            if m_s:
                seed_set.add(int(m_s.group(1)))
            hasher.update(f"{mname}|{tid}|{t.get('pass_at_1')}\n".encode("utf-8"))
    if seed_set:
        ordered_seeds = sorted(seed_set)
        seed_str = " · ".join(str(s) for s in ordered_seeds[:5])
        if len(ordered_seeds) > 5:
            seed_str += f" (+{len(ordered_seeds) - 5})"
        n_seeds = len(ordered_seeds)
    else:
        raw_seed = str(doc.get("seed_label") or doc.get("seed") or "42").split()[0]
        seed_str = raw_seed
        n_seeds = 1

    man_hash = str(doc.get("manifest_hash") or "").strip()
    sha12 = man_hash[:12] if len(man_hash) >= 8 else hasher.hexdigest()[:12]
    return seed_str, sha12, n_seeds


def _split_pair_family(name_a: str, name_b: str, *, max_short: int = 18) -> Tuple[str, str, str]:
    """
    When comparing two variants of the same family (e.g. Qwen4-35B-Unbound-v1.4-oQ6e vs
    Qwen4-35B-Unbound-v2.0-oQ6e), lift the shared family + quant into a clean top-right
    eyebrow (`QWEN4 UNBOUND / OQ6E`) and return crisp distinguishing column labels (`v1.4`, `v2.0`).
    Otherwise return a neutral header and `unique_short_names`.
    """
    toks_a = [t for t in re.split(r"[-_/@ ]+", name_a) if t]
    toks_b = [t for t in re.split(r"[-_/@ ]+", name_b) if t]

    pre = 0
    while pre < min(len(toks_a), len(toks_b)) and toks_a[pre].lower() == toks_b[pre].lower():
        pre += 1
    suf = 0
    rem_a = toks_a[pre:]
    rem_b = toks_b[pre:]
    while suf < min(len(rem_a), len(rem_b)) and rem_a[len(rem_a) - 1 - suf].lower() == rem_b[len(rem_b) - 1 - suf].lower():
        suf += 1

    diff_a = rem_a[: len(rem_a) - suf] if suf else rem_a
    diff_b = rem_b[: len(rem_b) - suf] if suf else rem_b

    if pre >= 2 and (diff_a or diff_b):
        fam_toks = [t for t in toks_a[:pre] if not re.fullmatch(r"(instruct|chat|base|mlx|gguf)", t, re.IGNORECASE)]
        fam = " ".join(fam_toks[:3]).upper()
        shared_tail = toks_a[len(toks_a) - suf :] if suf else []
        quant_toks = [t for t in shared_tail if _QUANT_TOKEN_RE.fullmatch(t)]
        if quant_toks:
            eyebrow = f"{fam}   /   {' '.join(quant_toks[:2]).upper()}"
        else:
            eyebrow = fam
        la = _short_name(" ".join(diff_a) if diff_a else "base", max_short)
        lb = _short_name(" ".join(diff_b) if diff_b else "base", max_short)
        if la != lb:
            return eyebrow[:40], la, lb

    aliases = unique_short_names([name_a, name_b], maxlen=max_short)
    return "HEAD-TO-HEAD   /   PAIRED EVAL", aliases[name_a], aliases[name_b]


def _pick_ci_ticks(lo: float, hi: float, delta: float) -> Tuple[List[float], float]:
    """Choose clean symmetric ticks around 0 covering [lo, hi] and delta with generous breathing room."""
    ext = max(abs(lo), abs(hi), abs(delta), 1.5)
    # Candidate tick step sizes
    for step in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0):
        half_n = int(math.ceil(ext / step))
        if half_n <= 4:
            half_n = max(2, half_n)
            ticks = [round(k * step, 2) for k in range(-half_n, half_n + 1)]
            max_abs = max(abs(ticks[0]), abs(ticks[-1])) * 1.16
            return ticks, max_abs
    step = round(ext / 3.0, 1) or 10.0
    ticks = [round(k * step, 1) for k in range(-3, 4)]
    return ticks, max(abs(ticks[0]), abs(ticks[-1])) * 1.16


def _px_canvas(aspect: str, th: Dict[str, Any]) -> Tuple[Any, Any, int, int, int]:
    """Create a full-bleed pixel-coordinate canvas matching the iconic audit card geometry."""
    w_px, h_px = ASPECT_PX.get(aspect, (1080, 1350))
    dpi = 100
    fig = plt.figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=th["bg"])
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), facecolor=th["bg"])
    ax.set_xlim(0, w_px)
    ax.set_ylim(h_px, 0)
    ax.axis("off")
    return fig, ax, w_px, h_px, dpi


def _px_fit_text(
    fig: Any,
    ax: Any,
    x: float,
    y: float,
    s: str,
    max_w_px: float,
    fontsize: float,
    *,
    color: str,
    weight: str = "normal",
    ha: str = "left",
    family: str = "DejaVu Sans",
    min_fontsize: float = 9.0,
) -> Any:
    """Draw text and mathematically guarantee its exact rendered glyph width <= `max_w_px`."""
    t = ax.text(x, y, s, ha=ha, va="center", family=family, color=color, weight=weight, fontsize=fontsize)
    fig.canvas.draw()
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    if bb.width > max_w_px and bb.width > 1.0:
        ratio = max_w_px / float(bb.width)
        new_fs = max(min_fontsize, fontsize * ratio * 0.96)
        t.set_fontsize(new_fs)
    return t


def _px_draw_header(
    ax: Any,
    w_px: int,
    h_px: int,
    th: Dict[str, Any],
    eyebrow: str,
    *,
    pad_x: int = 64,
    header_y: int = 76,
    rule_y: int = 127,
    scale: float = 1.0,
) -> None:
    """Draw the iconic 3-bar ascending mint mark, bold `bench-tc`, top-right mono eyebrow & 2px rule."""
    # Three ascending accent bars (16, 27, 40 scaled)
    bar_w = max(7, int(round(10 * scale)))
    bar_gap = max(11, int(round(15 * scale)))
    base_y = header_y + int(round(19 * scale))
    for i, bh in enumerate((16, 27, 40)):
        sh = int(round(bh * scale))
        ax.add_patch(Rectangle((pad_x + i * bar_gap, base_y - sh), bar_w, sh, fc=th["accent"], lw=0))
    ax.text(
        pad_x + 3 * bar_gap + int(round(16 * scale)),
        header_y,
        "bench-tc",
        ha="left",
        va="center",
        family="DejaVu Sans",
        color=th["fg"],
        weight="bold",
        fontsize=36 * 0.72 * scale,
    )
    ax.text(
        w_px - pad_x,
        header_y,
        _short_name(eyebrow, 44),
        ha="right",
        va="center",
        family="DejaVu Sans Mono",
        color=th["muted"],
        fontsize=24 * 0.72 * scale,
    )
    ax.add_patch(Rectangle((pad_x, rule_y), w_px - 2 * pad_x, 2, fc=th["border"], lw=0))


def _px_draw_footer(
    ax: Any,
    w_px: int,
    h_px: int,
    th: Dict[str, Any],
    left_txt: str,
    right_txt: str,
    *,
    pad_x: int = 64,
    rule_y: int = 1231,
    foot_y: int = 1286,
    scale: float = 1.0,
) -> None:
    ax.add_patch(Rectangle((pad_x, rule_y), w_px - 2 * pad_x, 2, fc=th["border"], lw=0))
    avail = w_px - 2 * pad_x
    _px_fit_text(ax.figure, ax, pad_x, foot_y, _short_name(left_txt, 46), avail * 0.50, 22 * 0.72 * scale, color=th["muted"], ha="left", family="DejaVu Sans Mono")
    _px_fit_text(ax.figure, ax, w_px - pad_x, foot_y, _short_name(right_txt, 46), avail * 0.44, 22 * 0.72 * scale, color=th["muted"], ha="right", family="DejaVu Sans Mono")


# =============================================================================
# 3-SLIDE EDITORIAL STORY PACK (Decision / Pillar Changes / Verification)
# =============================================================================


def _render_decision_slide(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    cmp: Optional[Comparison],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    *,
    lang: str = "en",
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    """
    Iconic Audit-Quality Decision Card (Slide 1) — full-bleed pixel canvas, zero panel boxes,
    giant hero numbers, clean horizontal 95% CI bar, plain-language methodology & fingerprint.
    Supports `carousel` (1080x1350), `16x9` (1600x900), and `square` (1200x1200) in EL & EN.
    """
    el = lang == "el"

    def _tr(g: str, e: str) -> str:
        return g if el else e

    fig, ax, w_px, h_px, dpi = _px_canvas(aspect, th)
    ver = str(doc.get("version") or w1.BENCH_TC_VERSION)
    run_id = str(doc.get("run_id") or "run")
    run_short = run_id.split("-")[-1] if len(run_id) > 18 else run_id
    seed_str, sha12, n_seeds_ext = _extract_seeds_and_fingerprint(doc, models)

    # Color tokens matching iconic dark slate / crisp light editorial modes
    ink = th["fg"]
    muted = th["muted"]
    mint = th["accent"]
    gold = th["warn"]
    coral = th["bad"]
    rule = th["border"]
    ci_bar_col = "#f6f3eb" if th["bg"] != "#fcfcf8" else "#112e3e"

    # Layout proportions per aspect
    if aspect == "16x9":
        pad_x, sc = 64, 0.84
        hdr_y, hdr_rule = 54, 92
        foot_rule, foot_y = 824, 862
    elif aspect == "square":
        pad_x, sc = 64, 0.94
        hdr_y, hdr_rule = 66, 110
        foot_rule, foot_y = 1100, 1148
    else:  # carousel 1080x1350 (exact audit flagship proportions!)
        pad_x, sc = 64, 1.0
        hdr_y, hdr_rule = 76, 127
        foot_rule, foot_y = 1231, 1286

    # --- Case A: Paired 2+ model comparison (Flagship Decision Card) ---
    if cmp is not None and len(models) >= 2:
        # Compare baseline A (models[1]) vs candidate B (models[0], higher composite)
        ma, mb = models[1], models[0]
        eyebrow, short_a, short_b = _split_pair_family(str(ma["model"]), str(mb["model"]), max_short=22 if aspect == "16x9" else 18)
        _px_draw_header(ax, w_px, h_px, th, eyebrow, pad_x=pad_x, header_y=hdr_y, rule_y=hdr_rule, scale=sc)
        _px_draw_footer(ax, w_px, h_px, th, f"v{ver}   /   {seed_str}", f"{run_short}   /   {sha12}", pad_x=pad_x, rule_y=foot_rule, foot_y=foot_y, scale=sc)

        sa = (ma.get("summary") or {}).get("indices", {}).get("composite")
        sb = (mb.get("summary") or {}).get("indices", {}).get("composite")
        sa_s = _el_num(float(sa), 2, lang=lang) if isinstance(sa, (int, float)) else "N/A"
        sb_s = _el_num(float(sb), 2, lang=lang) if isinstance(sb, (int, float)) else "N/A"
        delta = float(cmp.delta) if cmp.delta is not None else 0.0
        lo, hi = (float(cmp.ci_95[0]), float(cmp.ci_95[1])) if (cmp.ci_95 and len(cmp.ci_95) == 2) else (0.0, 0.0)
        has_ci = cmp.delta is not None and cmp.ci_95 is not None and len(cmp.ci_95) == 2

        if cmp.verdict_code == VerdictCode.B_SUPERIOR:
            headline = _tr(f"Σαφής νίκη {short_b}", f"{short_b} leads clearly")
            dot_col = mint
            ci_note = _tr("Το 95% CI δεν περιέχει το μηδέν — σαφής διαφορά.", "The 95% confidence interval excludes zero.")
        elif cmp.verdict_code == VerdictCode.A_SUPERIOR:
            headline = _tr(f"Σαφής νίκη {short_a}", f"{short_a} leads clearly")
            dot_col = coral
            ci_note = _tr("Το 95% CI δεν περιέχει το μηδέν — σαφής διαφορά.", "The 95% confidence interval excludes zero.")
        elif cmp.verdict_code == VerdictCode.INCOMPATIBLE:
            headline = _tr("Ασύμβατες μετρήσεις", "Incompatible runs")
            dot_col = coral
            ci_note = _tr("Οι συνθήκες ή οι κοινές δοκιμασίες δεν επιτρέπουν σύγκριση.", "Shared tasks or protocol conditions are incompatible.")
        else:
            headline = _tr("Χωρίς σαφή νικητή", "No clear winner")
            dot_col = mint if delta >= 0 else gold
            if has_ci and lo <= 0.0 <= hi:
                ci_note = _tr("Το διάστημα εμπιστοσύνης 95% περιέχει το μηδέν.", "The 95% confidence interval includes zero.")
            else:
                ci_note = _tr("Η διαφορά παραμένει κάτω από το πρακτικό όριο δ = 1,0.", "Difference stays below the practical threshold δ = 1.0.")

        lead_name = short_b if delta >= 0 else short_a
        abs_d = abs(delta)
        if abs_d < 0.005:
            sub_txt = _tr(
                f"{short_b} και {short_a} ισοβαθμούν στο Composite.",
                f"{short_b} and {short_a} tie on the Composite score.",
            )
        else:
            sub_txt = _tr(
                f"Το {lead_name} προηγείται κατά {_el_num(abs_d, 2, lang=lang)} μονάδες στο Composite.",
                f"{lead_name} leads by {_el_num(abs_d, 2, lang=lang)} points on the Composite score.",
            )

        # Coverage & methodology text
        cov = cmp.coverage or {}
        base_n = int(cov.get("base_tasks") or 0)
        n_sds = int(cov.get("n_seeds") or n_seeds_ext or 1)
        w_rows = int(cov.get("weighted_rows") or (base_n * n_sds))
        p17_excl = int(cov.get("p17_excluded_rows") or cov.get("p17_excluded") or 0)
        pillars_n = len([k for k, v in (cmp.pillar_deltas or {}).items() if str(k).lower() != "p17" and v.get("delta") is not None]) or 16
        mc_p = (cmp.mcnemar or {}).get("p_value")

        if n_sds > 1:
            meth_1 = _tr(
                f"{base_n} δοκιμασίες   ×   {n_sds} seeds   =   {w_rows} ζεύγη",
                f"{base_n} tasks   ×   {n_sds} seeds   =   {w_rows} paired results",
            )
        else:
            meth_1 = _tr(
                f"{base_n} κοινές δοκιμασίες  ·  1 seed  ({w_rows} ζεύγη)",
                f"{base_n} shared tasks  ·  1 seed  ({w_rows} paired results)",
            )
        if p17_excl > 0:
            meth_2 = _tr(
                f"{pillars_n} πυλώνες  ·  {p17_excl} αποτελέσματα P17 εκτός Composite",
                f"{pillars_n} pillars  ·  {p17_excl} P17 results excluded from Composite",
            )
        elif isinstance(mc_p, (int, float)):
            meth_2 = _tr(
                f"{pillars_n} πυλώνες  ·  McNemar p = {_el_num(float(mc_p), 4, lang=lang)}",
                f"{pillars_n} pillars  ·  McNemar p = {_el_num(float(mc_p), 4, lang=lang)}",
            )
        else:
            meth_2 = _tr(f"{pillars_n} πυλώνες βαθμολογημένοι", f"{pillars_n} pillars scored")
        meth_3 = _tr(
            "Bootstrap ανά δοκιμασία, χωριστά σε κάθε πυλώνα",
            "Paired bootstrap by task, stratified by pillar",
        )

        # ---- Draw aspect-specific pixel geometry ----
        if aspect == "16x9":
            # Left column (x=64..740): Verdict + giant Mint vs Gold scores + methodology
            # Right column (x=820..1536): Clean horizontal CI plot
            _px_fit_text(fig, ax, pad_x, 162, headline, 690, 54 * 0.72, color=ink, weight="bold")
            _px_fit_text(fig, ax, pad_x, 224, sub_txt, 690, 25 * 0.72, color=muted)
            # Two giant scores side by side on left half
            for sx, sval, scol, sname in [(pad_x, sb_s, mint, short_b), (pad_x + 355, sa_s, gold, short_a)]:
                ax.add_patch(Rectangle((sx, 294), 40, 6, fc=scol, lw=0))
                _px_fit_text(fig, ax, sx + 54, 297, sname, 275, 28 * 0.72, color=ink, weight="bold")
                ax.text(sx - 4, 392, sval, ha="left", va="center", family="DejaVu Sans", color=scol, weight="bold", fontsize=96 * 0.72)

            ax.add_patch(Rectangle((pad_x, 480), 680, 2, fc=rule, lw=0))
            _px_fit_text(fig, ax, pad_x, 540, meth_1, 690, 26 * 0.72, color=ink, weight="bold")
            _px_fit_text(fig, ax, pad_x, 594, meth_2, 690, 22 * 0.72, color=muted)
            _px_fit_text(fig, ax, pad_x, 642, meth_3, 690, 22 * 0.72, color=muted)

            # Vertical rule separating columns
            ax.add_patch(Rectangle((790, 140), 2, 640, fc=rule, lw=0))

            # Right column CI plot (x=840..1536) — stacked header so diff label NEVER overlaps title!
            ci_l, ci_r = 840, w_px - pad_x
            ci_mid_x = (ci_l + ci_r) / 2.0
            ci_span_px = (ci_r - ci_l) / 2.0
            _px_fit_text(fig, ax, ci_l, 162, _tr("Διαφορά στο Composite", "Composite difference"), 680, 32 * 0.72, color=ink, weight="bold")
            _px_fit_text(fig, ax, ci_l, 206, f"{short_b} \u2212 {short_a}", 680, 22 * 0.72, color=muted, family="DejaVu Sans Mono")
            ci_y = 445
        else:
            # Portrait carousel (1080x1350) & Square (1200x1200) — exact audit vertical rhythm!
            y_scale = 1.0 if aspect == "carousel" else 0.885
            y_hl = int(round(202 * y_scale))
            y_sub = int(round(280 * y_scale))
            y_bar_m = int(round(361 * y_scale))
            y_num = int(round(474 * y_scale))
            y_r1 = int(round(570 * y_scale))
            y_ci_hdr = int(round(628 * y_scale))
            ci_y = int(round(778 * y_scale))
            y_ci_note = int(round(923 * y_scale))
            y_r2 = int(round(996 * y_scale))
            y_m1 = int(round(1059 * y_scale))
            y_m2 = int(round(1124 * y_scale))
            y_m3 = int(round(1173 * y_scale))
            col2_x = 576 if aspect == "carousel" else 632
            avail_w = w_px - 2 * pad_x

            _px_fit_text(fig, ax, pad_x - 2, y_hl, headline, avail_w, 70 * 0.72 * sc, color=ink, weight="bold")
            _px_fit_text(fig, ax, pad_x, y_sub, sub_txt, avail_w, 31 * 0.72 * sc, color=muted)

            for sx, sval, scol, sname in [(pad_x + 1, sb_s, mint, short_b), (col2_x, sa_s, gold, short_a)]:
                ax.add_patch(Rectangle((sx, y_bar_m), 44, 7, fc=scol, lw=0))
                _px_fit_text(fig, ax, sx + 62, y_bar_m + 3, sname, (avail_w / 2.0) - 84, 34 * 0.72 * sc, color=ink, weight="bold")
                ax.text(sx - 6, y_num, sval, ha="left", va="center", family="DejaVu Sans", color=scol, weight="bold", fontsize=116 * 0.72 * sc)

            ax.add_patch(Rectangle((pad_x, y_r1), avail_w, 2, fc=rule, lw=0))
            _px_fit_text(fig, ax, pad_x, y_ci_hdr, _tr("Διαφορά στο Composite", "Composite difference"), avail_w * 0.56, 35 * 0.72 * sc, color=ink, weight="bold")
            _px_fit_text(fig, ax, w_px - pad_x, y_ci_hdr + 2, f"{short_b} \u2212 {short_a}", avail_w * 0.40, 26 * 0.72 * sc, color=muted, ha="right", family="DejaVu Sans Mono")

            ci_l, ci_r = pad_x + 36, w_px - pad_x - 36
            ci_mid_x = w_px / 2.0
            ci_span_px = (ci_r - ci_l) / 2.0

            _px_fit_text(fig, ax, ci_mid_x, y_ci_note, ci_note, avail_w, 30 * 0.72 * sc, color=ink, weight="bold", ha="center")
            ax.add_patch(Rectangle((pad_x, y_r2), avail_w, 2, fc=rule, lw=0))
            _px_fit_text(fig, ax, pad_x, y_m1, meth_1, avail_w, 34 * 0.72 * sc, color=ink, weight="bold")
            _px_fit_text(fig, ax, pad_x, y_m2, meth_2, avail_w, 28 * 0.72 * sc, color=muted)
            _px_fit_text(fig, ax, pad_x, y_m3, meth_3, avail_w, 28 * 0.72 * sc, color=muted)

        # ---- Draw clean full-width CI axis (shared across all 3 aspects) ----
        if has_ci:
            ticks, max_abs = _pick_ci_ticks(lo, hi, delta)

            def _x_val(t: float) -> float:
                return ci_mid_x + (t / max_abs) * ci_span_px

            for tv in ticks:
                tx = _x_val(tv)
                is_zero = abs(tv) < 1e-9
                th_bar = int(round((92 if is_zero else 70) * sc))
                ax.add_patch(Rectangle((tx - 1, ci_y - th_bar / 2.0), 2, th_bar, fc=ci_bar_col if is_zero else rule, lw=0))
                t_lbl = str(int(tv)) if abs(tv - round(tv)) < 1e-6 else _el_num(tv, 1, lang=lang)
                t_lbl = t_lbl.replace("-", "\u2212")
                ax.text(tx, ci_y + int(round(72 * sc)), t_lbl, ha="center", va="center", family="DejaVu Sans Mono", color=muted, fontsize=25 * 0.72 * sc)

            ax.add_patch(Rectangle((ci_l, ci_y - 1.5), ci_r - ci_l, 3, fc=rule, lw=0))
            x_lo, x_hi, x_d = _x_val(lo), _x_val(hi), _x_val(delta)
            ax.add_patch(Rectangle((x_lo, ci_y - 6), max(2.0, x_hi - x_lo), 12, fc=ci_bar_col, lw=0))
            for xv in (x_lo, x_hi):
                ax.add_patch(Rectangle((xv - 3, ci_y - 19), 6, 38, fc=ci_bar_col, lw=0))
            ax.add_patch(Circle((x_d, ci_y), 19 * sc, fc=dot_col, ec=th["bg"], lw=3))

            # Anti-overlap placement for floating lo / delta / hi labels (always safely below CI header!)
            lbl_y_base = ci_y - int(round(68 * sc))
            lbl_y_hi = ci_y - int(round(108 * sc))
            min_sep = 115 * sc
            lo_str = _el_num(lo, 2, lang=lang, signed=True)
            hi_str = _el_num(hi, 2, lang=lang, signed=True)
            d_str = _el_num(delta, 2, lang=lang, signed=True)
            if abs(hi - lo) < 0.01:
                # Point-mass CI (lo == delta == hi): render a single crisp centered label (no duplicate stacking!)
                ax.text(x_d, lbl_y_base, d_str, ha="center", va="center", family="DejaVu Sans", color=dot_col, weight="bold", fontsize=34 * 0.72 * sc)
            else:
                y_lo = lbl_y_base
                y_hi = lbl_y_base
                y_d = lbl_y_base
                if abs(x_d - x_lo) < min_sep or abs(x_hi - x_d) < min_sep:
                    y_d = lbl_y_hi
                if abs(x_hi - x_lo) < min_sep:
                    ax.text(x_lo, lbl_y_base, f"[{lo_str}, {hi_str}]", ha="center", va="center", family="DejaVu Sans", color=ink, weight="bold", fontsize=28 * 0.72 * sc)
                    ax.text(x_d, lbl_y_hi, d_str, ha="center", va="center", family="DejaVu Sans", color=dot_col, weight="bold", fontsize=34 * 0.72 * sc)
                else:
                    ax.text(x_lo, y_lo, lo_str, ha="center", va="center", family="DejaVu Sans", color=ink, weight="bold", fontsize=32 * 0.72 * sc)
                    ax.text(x_hi, y_hi, hi_str, ha="center", va="center", family="DejaVu Sans", color=ink, weight="bold", fontsize=32 * 0.72 * sc)
                    ax.text(x_d, y_d, d_str, ha="center", va="center", family="DejaVu Sans", color=dot_col, weight="bold", fontsize=34 * 0.72 * sc)

            if aspect == "16x9":
                ax.text(ci_mid_x, ci_y + 150, ci_note, ha="center", va="center", family="DejaVu Sans", color=ink, weight="bold", fontsize=25 * 0.72)
        else:
            ax.text(ci_mid_x, ci_y, _tr("Μη διαθέσιμο 95% CI", "95% CI unavailable"), ha="center", va="center", family="DejaVu Sans", color=muted, fontsize=28 * 0.72 * sc)

        alt = _tr(
            f"{mb['model']} ({sb_s}) έναντι {ma['model']} ({sa_s}). Διαφορά {_el_num(delta, 2, lang='el', signed=True)}, 95% CI [{_el_num(lo, 2, lang='el', signed=True)}, {_el_num(hi, 2, lang='el', signed=True)}]. {headline}.",
            f"{mb['model']} ({sb_s}) vs {ma['model']} ({sa_s}). Delta {_el_num(delta, 2, lang='en', signed=True)}, 95% CI [{_el_num(lo, 2, lang='en', signed=True)}, {_el_num(hi, 2, lang='en', signed=True)}]. {headline}.",
        )
        return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)

    # --- Case B: Single-Model Profile (same iconic full-bleed pixel aesthetic!) ---
    m0 = models[0]
    ind0 = (m0.get("summary") or {}).get("indices") or {}
    cov0 = (m0.get("summary") or {}).get("coverage") or {}
    tel0 = (m0.get("summary") or {}).get("telemetry") or {}
    meta0 = m0.get("metadata") or {}
    comp0 = ind0.get("composite")
    comp_s = _el_num(float(comp0), 2, lang=lang) if isinstance(comp0, (int, float)) else "N/A"
    eng_s = str(meta0.get("engine") or m0.get("backend") or "LOCAL").upper()
    _px_draw_header(ax, w_px, h_px, th, f"{eng_s}   /   SINGLE MODEL", pad_x=pad_x, header_y=hdr_y, rule_y=hdr_rule, scale=sc)
    _px_draw_footer(ax, w_px, h_px, th, f"v{ver}   /   {seed_str}", f"{run_short}   /   {sha12}", pad_x=pad_x, rule_y=foot_rule, foot_y=foot_y, scale=sc)

    ax.text(pad_x, hdr_rule + int(round(72 * sc)), _short_name(str(m0["model"]), 32), ha="left", va="center", family="DejaVu Sans", color=ink, weight="bold", fontsize=46 * 0.72 * sc)
    ax.text(pad_x, hdr_rule + int(round(134 * sc)), _tr("Συνολικό προφίλ αξιολόγησης 16 πυλώνων", "16-pillar deterministic evaluation profile"), ha="left", va="center", family="DejaVu Sans", color=muted, fontsize=28 * 0.72 * sc)
    ax.add_patch(Rectangle((pad_x, hdr_rule + int(round(196 * sc))), 44, 7, fc=mint, lw=0))
    ax.text(pad_x + 62, hdr_rule + int(round(199 * sc)), "COMPOSITE", ha="left", va="center", family="DejaVu Sans Mono", color=muted, weight="bold", fontsize=26 * 0.72 * sc)
    ax.text(pad_x - 4, hdr_rule + int(round(305 * sc)), comp_s, ha="left", va="center", family="DejaVu Sans", color=mint, weight="bold", fontsize=118 * 0.72 * sc)

    sub_bars = [
        (_tr("Νοημοσύνη (P01–P08)", "Intelligence (P01–P08)"), ind0.get("intelligence"), mint),
        ("Agentic (P09–P14, P16)", ind0.get("agentic"), gold),
        (_tr("Κώδικας", "Coding"), ind0.get("coding"), th["palette"][2]),
        (_tr("Πολυτροπικά (P15)", "Multimodal (P15)"), ind0.get("multimodal"), th["palette"][3]),
    ]
    bar_start_y = hdr_rule + int(round(430 * sc)) if aspect != "16x9" else 285
    bar_x0 = pad_x if aspect != "16x9" else 760
    bar_w = (w_px - 2 * pad_x) if aspect != "16x9" else (w_px - pad_x - 760)
    row_step = int(round(105 * sc)) if aspect != "16x9" else 112
    for bi, (blbl, bval, bcol) in enumerate(sub_bars):
        by = bar_start_y + bi * row_step
        v_s = _el_num(float(bval), 2, lang=lang) if isinstance(bval, (int, float)) else "N/A"
        ax.text(bar_x0, by, blbl, ha="left", va="center", family="DejaVu Sans", color=ink, weight="bold", fontsize=26 * 0.72 * sc)
        ax.text(bar_x0 + bar_w, by, v_s, ha="right", va="center", family="DejaVu Sans Mono", color=bcol if v_s != "N/A" else muted, weight="bold", fontsize=28 * 0.72 * sc)
        ax.add_patch(Rectangle((bar_x0, by + int(round(28 * sc))), bar_w, 10, fc=th["grid"], lw=0))
        if isinstance(bval, (int, float)):
            ax.add_patch(Rectangle((bar_x0, by + int(round(28 * sc))), bar_w * min(1.0, max(0.0, float(bval)) / 100.0), 10, fc=bcol, lw=0))

    tps = tel0.get("decode_tps_p50")
    tps_s = f"{_el_num(float(tps), 1, lang=lang)} tok/s" if isinstance(tps, (int, float)) else "—"
    scored_n = (m0.get("summary") or {}).get("scored_tasks", 0)
    pil_n = cov0.get("pillars_scored_16", 0)
    ax.text(pad_x, foot_rule - int(round(62 * sc)), f"{scored_n} tasks  ·  {pil_n}/16 pillars  ·  Decode p50 {tps_s}", ha="left", va="center", family="DejaVu Sans", color=muted, fontsize=25 * 0.72 * sc)

    alt = f"Single-Model Profile: {m0['model']} Composite {comp_s}, {scored_n} tasks across {pil_n}/16 pillars."
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


def _render_changes_slide(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    cmp: Optional[Comparison],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    *,
    lang: str = "en",
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    """Slide 2 — Full-bleed editorial diverging pillar shifts (zero boxes, EL/EN, all 3 aspects)."""
    el = lang == "el"

    def _tr(g: str, e: str) -> str:
        return g if el else e

    fig, ax, w_px, h_px, dpi = _px_canvas(aspect, th)
    ver = str(doc.get("version") or w1.BENCH_TC_VERSION)
    run_id = str(doc.get("run_id") or "run")
    run_short = run_id.split("-")[-1] if len(run_id) > 18 else run_id
    seed_str, sha12, _ = _extract_seeds_and_fingerprint(doc, models)

    if aspect == "16x9":
        pad_x, sc = 64, 0.84
        hdr_y, hdr_rule = 54, 92
        foot_rule, foot_y = 824, 862
    elif aspect == "square":
        pad_x, sc = 64, 0.94
        hdr_y, hdr_rule = 66, 110
        foot_rule, foot_y = 1100, 1148
    else:
        pad_x, sc = 64, 1.0
        hdr_y, hdr_rule = 76, 127
        foot_rule, foot_y = 1231, 1286

    _px_draw_header(ax, w_px, h_px, th, _tr("ΔΙΑΦΑΝΕΙΑ 2 / 3   ·   ΠΥΛΩΝΕΣ", "SLIDE 2 / 3   ·   PILLAR SHIFTS"), pad_x=pad_x, header_y=hdr_y, rule_y=hdr_rule, scale=sc)
    _px_draw_footer(ax, w_px, h_px, th, f"v{ver}   /   {seed_str}", f"{run_short}   /   {sha12}", pad_x=pad_x, rule_y=foot_rule, foot_y=foot_y, scale=sc)

    if cmp is not None and cmp.pillar_deltas:
        _, short_a, short_b = _split_pair_family(str(models[1]["model"]), str(models[0]["model"]), max_short=16)
        title_s = _tr("Πού άλλαξαν περισσότερο τα σκορ", "Where scores shifted most")
        sub_s = _tr(
            f"Μεγαλύτερες μεταβολές ανά πυλώνα ({short_b} − {short_a}, μονάδες)",
            f"Largest paired per-pillar shifts ({short_b} \u2212 {short_a}, percentage points)",
        )
        items: List[Tuple[str, float]] = []
        for pid, info in cmp.pillar_deltas.items():
            dv = info.get("delta")
            if isinstance(dv, (int, float)):
                items.append((PILLAR_SHORT.get(pid, pid.upper()), float(dv)))
        items.sort(key=lambda kv: abs(kv[1]), reverse=True)
        items = items[: (7 if aspect == "16x9" else 8)]
        items.sort(key=lambda kv: kv[1], reverse=True)
        diverging = True
    else:
        title_s = _tr("Ισχυρότεροι πυλώνες", "Strongest capability pillars")
        sub_s = _tr(f"Ακρίβεια ανά πυλώνα (0–100) · {models[0]['model']}", f"Per-pillar deterministic accuracy (0–100) · {models[0]['model']}")
        ps0 = (models[0].get("summary") or {}).get("pillar_scores") or {}
        items = [(PILLAR_SHORT.get(pid, pid.upper()), float(ps0[pid])) for pid in PILLARS_16 if isinstance(ps0.get(pid), (int, float))]
        items.sort(key=lambda kv: kv[1], reverse=True)
        items = items[: (7 if aspect == "16x9" else 8)]
        diverging = False

    _px_fit_text(fig, ax, pad_x, hdr_rule + int(round(68 * sc)), title_s, w_px - 2 * pad_x, 50 * 0.72 * sc, color=th["fg"], weight="bold")
    _px_fit_text(fig, ax, pad_x, hdr_rule + int(round(126 * sc)), sub_s, w_px - 2 * pad_x, 25 * 0.72 * sc, color=th["muted"])
    ax.add_patch(Rectangle((pad_x, hdr_rule + int(round(166 * sc))), w_px - 2 * pad_x, 2, fc=th["border"], lw=0))

    top_plot = hdr_rule + int(round(205 * sc))
    bot_plot = foot_rule - int(round(44 * sc))
    if not items:
        ax.text(w_px / 2.0, (top_plot + bot_plot) / 2.0, _tr("Χωρίς κοινά δεδομένα πυλώνων", "No shared pillar scores"), ha="center", va="center", family="DejaVu Sans", color=th["muted"], fontsize=28 * 0.72 * sc)
    else:
        n_rows = len(items)
        step_y = (bot_plot - top_plot) / max(n_rows, 1)
        bar_h = min(38 * sc, step_y * 0.44)
        lbl_col_r = pad_x + int(round(230 * sc))
        plot_l = lbl_col_r + int(round(36 * sc))
        plot_r = w_px - pad_x - int(round(125 * sc))

        if diverging:
            zero_x = (plot_l + plot_r) / 2.0
            half_w = (plot_r - plot_l) / 2.0
            max_abs = max(6.0, max(abs(v) for _, v in items) * 1.18)
            ax.add_patch(Rectangle((zero_x - 1, top_plot - 10), 2, bot_plot - top_plot + 12, fc=th["border"], lw=0))
            for i_r, (plbl, pval) in enumerate(items):
                yc = top_plot + (i_r + 0.5) * step_y
                ax.text(pad_x, yc, plbl, ha="left", va="center", family="DejaVu Sans", color=th["fg"], weight="bold", fontsize=26 * 0.72 * sc)
                bw = (abs(pval) / max_abs) * half_w
                col = th["accent"] if pval >= 0 else th["bad"]
                if pval >= 0:
                    ax.add_patch(Rectangle((zero_x, yc - bar_h / 2.0), max(3.0, bw), bar_h, fc=col, lw=0))
                    ax.text(zero_x + max(3.0, bw) + 14 * sc, yc, _el_num(pval, 1, lang=lang, signed=True), ha="left", va="center", family="DejaVu Sans Mono", color=col, weight="bold", fontsize=25 * 0.72 * sc)
                else:
                    ax.add_patch(Rectangle((zero_x - max(3.0, bw), yc - bar_h / 2.0), max(3.0, bw), bar_h, fc=col, lw=0))
                    ax.text(zero_x - max(3.0, bw) - 14 * sc, yc, _el_num(pval, 1, lang=lang, signed=True), ha="right", va="center", family="DejaVu Sans Mono", color=col, weight="bold", fontsize=25 * 0.72 * sc)
        else:
            full_w = plot_r - plot_l
            for i_r, (plbl, pval) in enumerate(items):
                yc = top_plot + (i_r + 0.5) * step_y
                ax.text(pad_x, yc, plbl, ha="left", va="center", family="DejaVu Sans", color=th["fg"], weight="bold", fontsize=26 * 0.72 * sc)
                ax.add_patch(Rectangle((plot_l, yc - bar_h / 2.0), full_w, bar_h, fc=th["grid"], lw=0))
                bw = (min(100.0, max(0.0, pval)) / 100.0) * full_w
                ax.add_patch(Rectangle((plot_l, yc - bar_h / 2.0), max(3.0, bw), bar_h, fc=th["accent"], lw=0))
                ax.text(plot_r + 18 * sc, yc, _el_num(pval, 1, lang=lang), ha="left", va="center", family="DejaVu Sans Mono", color=th["accent"], weight="bold", fontsize=25 * 0.72 * sc)

    alt = "Slide 2 Pillar Changes: " + ", ".join(f"{k} {v:+.1f}" for k, v in items)
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


def _render_verification_slide(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    cmp: Optional[Comparison],
    out_base: pathlib.Path,
    th: Dict[str, Any],
    aspect: str,
    formats: Sequence[str],
    *,
    lang: str = "en",
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    """Slide 3 — Full-bleed editorial verification & reproducibility ledger (zero boxes, EL/EN)."""
    el = lang == "el"

    def _tr(g: str, e: str) -> str:
        return g if el else e

    fig, ax, w_px, h_px, dpi = _px_canvas(aspect, th)
    ver = str(doc.get("version") or w1.BENCH_TC_VERSION)
    run_id = str(doc.get("run_id") or "run")
    run_short = run_id.split("-")[-1] if len(run_id) > 18 else run_id
    seed_str, sha12, _ = _extract_seeds_and_fingerprint(doc, models)
    aliases = unique_short_names([str(m["model"]) for m in models], maxlen=20)

    if aspect == "16x9":
        pad_x, sc = 64, 0.84
        hdr_y, hdr_rule = 54, 92
        foot_rule, foot_y = 824, 862
    elif aspect == "square":
        pad_x, sc = 64, 0.94
        hdr_y, hdr_rule = 66, 110
        foot_rule, foot_y = 1100, 1148
    else:
        pad_x, sc = 64, 1.0
        hdr_y, hdr_rule = 76, 127
        foot_rule, foot_y = 1231, 1286

    _px_draw_header(ax, w_px, h_px, th, _tr("ΔΙΑΦΑΝΕΙΑ 3 / 3   ·   ΕΠΑΛΗΘΕΥΣΗ", "SLIDE 3 / 3   ·   VERIFICATION"), pad_x=pad_x, header_y=hdr_y, rule_y=hdr_rule, scale=sc)
    _px_draw_footer(ax, w_px, h_px, th, f"v{ver}   /   {seed_str}", f"{run_short}   /   {sha12}", pad_x=pad_x, rule_y=foot_rule, foot_y=foot_y, scale=sc)

    _px_fit_text(fig, ax, pad_x, hdr_rule + int(round(68 * sc)), _tr("Πρωτόκολλο & αναπαραγωγή", "Protocol & reproducibility"), w_px - 2 * pad_x, 50 * 0.72 * sc, color=th["fg"], weight="bold")
    _px_fit_text(fig, ax, pad_x, hdr_rule + int(round(126 * sc)), _tr("Χωρίς κρυφούς κριτές · Πλήρης καταγραφή seeds, σφαλμάτων & manifest", "Zero hidden heuristics · Exact seeds, errors & manifest fingerprint"), w_px - 2 * pad_x, 25 * 0.72 * sc, color=th["muted"])
    ax.add_patch(Rectangle((pad_x, hdr_rule + int(round(166 * sc))), w_px - 2 * pad_x, 2, fc=th["border"], lw=0))

    m0 = models[0]
    s0 = m0.get("summary") or {}
    cov0 = s0.get("coverage") or {}
    rows_meta = [
        (_tr("Έκδοση Πρωτοκόλλου", "Protocol Version"), f"v{doc.get('protocol_version') or ver}"),
        ("Seeds", seed_str),
        (_tr("Μοντέλα στο Run", "Models Evaluated"), str(len(models))),
        (_tr("Βαθμολογημένα / Πλάνο", "Scored / Planned"), f"{s0.get('scored_tasks', 0)} / {cov0.get('planned_tasks', len(m0.get('tasks') or []))}"),
        (_tr("Σφάλματα Υποδομής / Skipped", "Infra Errors / Skipped"), f"{s0.get('infra_error_tasks', 0)} / {s0.get('skipped_tasks', 0)}"),
        (_tr("Πυλώνες (Composite)", "Pillars Scored"), f"{cov0.get('pillars_scored_16', 0)} / 16"),
        (_tr("Αποτύπωμα Manifest", "Manifest Fingerprint"), sha12),
    ]

    top_r = hdr_rule + int(round(205 * sc))
    repro_y = foot_rule - int(round(108 * sc))
    step_y = (repro_y - top_r - int(round(36 * sc))) / max(len(rows_meta), 1)
    for ir, (rk, rv) in enumerate(rows_meta):
        yc = top_r + (ir + 0.5) * step_y
        ax.text(pad_x, yc, rk, ha="left", va="center", family="DejaVu Sans", color=th["muted"], weight="bold", fontsize=26 * 0.72 * sc)
        ax.text(w_px - pad_x, yc, rv, ha="right", va="center", family="DejaVu Sans Mono", color=th["fg"], weight="bold", fontsize=27 * 0.72 * sc)
        ax.add_patch(Rectangle((pad_x, yc + step_y * 0.48), w_px - 2 * pad_x, 1, fc=th["grid"], lw=0))

    repro = f"bench-tc run --models {','.join(aliases[m['model']] for m in models[:2])} --seed {str(doc.get('seed') or 42)}"
    ax.text(pad_x, repro_y + int(round(14 * sc)), _tr("ΑΝΑΠΑΡΑΓΩΓΗ CLI", "REPRODUCE VIA CLI"), ha="left", va="center", family="DejaVu Sans Mono", color=th["accent"], weight="bold", fontsize=21 * 0.72 * sc)
    ax.text(pad_x, repro_y + int(round(56 * sc)), _short_name(repro, 78 if aspect == "16x9" else 56), ha="left", va="center", family="DejaVu Sans Mono", color=th["fg"], fontsize=23 * 0.72 * sc)

    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=f"Slide 3 Verification: {repro}", layout_reports=layout_reports)


def render_editorial_story_pack(
    doc: Dict[str, Any],
    models: List[Dict[str, Any]],
    out_dir: pathlib.Path,
    *,
    theme: str = "dark",
    aspect: str = "carousel",
    formats: Sequence[str] = ("png", "svg"),
    lang: str = "en",
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    """Render the iconic 3-slide editorial story pack: Decision, Pillar Changes, and Verification."""
    th = THEMES.get(theme, THEMES["dark"])
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[pathlib.Path] = []
    cmp: Optional[Comparison] = compare_models(models[1], models[0], resamples=4000, seed=42) if len(models) >= 2 else None

    written += _render_decision_slide(doc, models, cmp, out_dir / "slide_1_decision", th, aspect, formats, lang=lang, layout_reports=layout_reports)
    written += _render_changes_slide(doc, models, cmp, out_dir / "slide_2_changes", th, aspect, formats, lang=lang, layout_reports=layout_reports)
    written += _render_verification_slide(doc, models, cmp, out_dir / "slide_3_verification", th, aspect, formats, lang=lang, layout_reports=layout_reports)
    return written


# =============================================================================
# LOCAL SPEED SUITE CARDS (Single-Model & Head-to-Head — Full-Bleed Editorial)
# =============================================================================


def _extract_speed_summary(speed_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize BOTH canonical `speed_suite.py` schema and compact `aggregates` test schema."""
    hl = speed_doc.get("headline") or {}
    agg = speed_doc.get("aggregates") or {}
    ihost = speed_doc.get("inference_host") or {}
    chost = speed_doc.get("client_host") or {}
    hw = speed_doc.get("hardware") or {}
    rt = speed_doc.get("runtime") or {}

    decode_p50 = hl.get("per_request_decode_tps_p50")
    if decode_p50 is None:
        decode_p50 = hl.get("per_request_decode_tps_proxy_p50")
    if decode_p50 is None:
        decode_p50 = agg.get("decode_tps_p50")

    ttft_p50 = hl.get("ttft_p50_ms") if hl.get("ttft_p50_ms") is not None else agg.get("ttft_p50_ms")
    tput_max = hl.get("peak_total_throughput_tps")
    if tput_max is None:
        tput_max = hl.get("total_output_tps_max") if hl.get("total_output_tps_max") is not None else agg.get("total_tps_max")
    goodput = hl.get("goodput_rpm_median")
    if goodput is None:
        goodput = hl.get("goodput_rpm_max") if hl.get("goodput_rpm_max") is not None else agg.get("goodput_pct")
    goodput_unit = " req/m" if (hl.get("goodput_rpm_median") is not None or hl.get("goodput_rpm_max") is not None) else "%"
    mem_gb = hl.get("peak_memory_gb") if hl.get("peak_memory_gb") is not None else hl.get("peak_footprint_gb")
    chip = str(chost.get("chip") or chost.get("gpu") or hw.get("chip") or "Local Host")
    engine = str(ihost.get("engine") or rt.get("engine") or "local")

    scens: List[Tuple[str, float]] = []
    for s in (speed_doc.get("scenarios") or []):
        if s.get("status") not in ("ok", "complete", None):
            continue
        sc_meta = s.get("scenario") or {}
        sid = str(sc_meta.get("scenario_id") or s.get("scenario_id") or s.get("id") or "")
        val = (
            (s.get("decode_tps_exact") or {}).get("p50")
            or (s.get("decode_tps_proxy") or {}).get("p50")
            or s.get("decode_tps_p50")
            or (s.get("window_throughput") or {}).get("total_output_tps")
            or s.get("total_tps")
        )
        if sid and isinstance(val, (int, float)):
            scens.append((sid, float(val)))

    return {
        "model": str(speed_doc.get("model") or "local-model"),
        "profile": str(speed_doc.get("profile") or "quick"),
        "mode": str(speed_doc.get("mode") or "my-machine"),
        "engine": engine,
        "chip": chip,
        "decode_p50": float(decode_p50) if isinstance(decode_p50, (int, float)) else None,
        "ttft_p50": float(ttft_p50) if isinstance(ttft_p50, (int, float)) else None,
        "tput_max": float(tput_max) if isinstance(tput_max, (int, float)) else None,
        "goodput": float(goodput) if isinstance(goodput, (int, float)) else None,
        "goodput_unit": goodput_unit,
        "mem_gb": float(mem_gb) if isinstance(mem_gb, (int, float)) else None,
        "scenarios": scens,
        "proto": str(speed_doc.get("protocol_version") or speed_doc.get("speed_suite_version") or "2.0.0"),
    }


def render_speed_single_card(
    speed_doc: Dict[str, Any],
    out_base: pathlib.Path,
    *,
    theme: str = "dark",
    aspect: str = "16x9",
    formats: Sequence[str] = ("png", "svg"),
    lang: str = "en",
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    """
    Iconic Full-Bleed Local Speed Single-Model Card (Section D):
    ONE giant hero decode speed number + clean compact conditions + 3 secondary metrics
    + crisp editorial horizontal scenario bars (zero panel boxes!).
    """
    el = lang == "el"

    def _tr(g: str, e: str) -> str:
        return g if el else e

    th = THEMES.get(theme, THEMES["dark"])
    fig, ax, w_px, h_px, dpi = _px_canvas(aspect, th)
    st = _extract_speed_summary(speed_doc)

    if aspect == "16x9":
        pad_x, sc = 64, 0.86
        hdr_y, hdr_rule = 54, 92
        foot_rule, foot_y = 824, 862
    elif aspect == "square":
        pad_x, sc = 64, 0.94
        hdr_y, hdr_rule = 66, 110
        foot_rule, foot_y = 1100, 1148
    else:
        pad_x, sc = 64, 1.0
        hdr_y, hdr_rule = 76, 127
        foot_rule, foot_y = 1231, 1286

    _px_draw_header(ax, w_px, h_px, th, f"{st['engine'].upper()}   /   {st['chip'].upper()}", pad_x=pad_x, header_y=hdr_y, rule_y=hdr_rule, scale=sc)
    _px_draw_footer(
        ax, w_px, h_px, th,
        f"speed v{st['proto']}   /   {st['profile']} · {st['mode']}",
        f"{len(st['scenarios'])} scenarios   /   local wall-clock",
        pad_x=pad_x, rule_y=foot_rule, foot_y=foot_y, scale=sc,
    )

    hero_val = f"{_el_num(st['decode_p50'], 1, lang=lang)}" if st["decode_p50"] is not None else "N/A"
    ttft_s = f"{_el_num(st['ttft_p50'], 0, lang=lang)} ms" if st["ttft_p50"] is not None else "N/A"
    tput_s = f"{_el_num(st['tput_max'], 1, lang=lang)} t/s" if st["tput_max"] is not None else "N/A"
    gp_s = f"{_el_num(st['goodput'], 0, lang=lang)}{st['goodput_unit']}" if st["goodput"] is not None else "N/A"
    sec_metrics = [
        ("TTFT p50", ttft_s, th["warn"]),
        (_tr("Peak Throughput", "Peak Throughput"), tput_s, th["palette"][2]),
        ("Goodput", gp_s, th["fg"]),
    ]

    if aspect == "16x9":
        # Left hero column (x=64..740)
        _px_fit_text(fig, ax, pad_x, 162, st["model"], 690, 44 * 0.72, color=th["fg"], weight="bold")
        _px_fit_text(fig, ax, pad_x, 214, _tr("Ταχύτητα ανά αίτημα (Decode p50)", "Per-request decode speed (p50)"), 690, 25 * 0.72, color=th["muted"])
        ax.add_patch(Rectangle((pad_x, 280), 44, 7, fc=th["accent"], lw=0))
        ax.text(pad_x + 60, 283, "DECODE P50  (TOK/S)", ha="left", va="center", family="DejaVu Sans Mono", color=th["muted"], weight="bold", fontsize=22 * 0.72)
        ax.text(pad_x - 6, 404, hero_val, ha="left", va="center", family="DejaVu Sans", color=th["accent"], weight="bold", fontsize=132 * 0.72)
        ax.text(pad_x, 496, "tok / s", ha="left", va="center", family="DejaVu Sans Mono", color=th["accent"], weight="bold", fontsize=30 * 0.72)
        ax.add_patch(Rectangle((pad_x, 548), 670, 2, fc=th["border"], lw=0))
        for si, (slbl, sval, scol) in enumerate(sec_metrics):
            sx = pad_x + si * 230
            _px_fit_text(fig, ax, sx, 608, slbl, 212, 22 * 0.72, color=th["muted"], weight="bold")
            _px_fit_text(fig, ax, sx, 668, sval, 212, 34 * 0.72, color=scol, weight="bold", family="DejaVu Sans Mono")

        ax.add_patch(Rectangle((790, 140), 2, 640, fc=th["border"], lw=0))
        _px_fit_text(fig, ax, 840, 162, _tr("Ταχύτητα ανά σενάριο (tok/s)", "Per-scenario speed (tok/s)"), 690, 30 * 0.72, color=th["fg"], weight="bold")
        bar_x0, bar_r, bar_top, bar_bot = 840, w_px - pad_x, 224, 768
    else:
        y_s = 1.0 if aspect == "carousel" else 0.89
        avail_w = w_px - 2 * pad_x
        _px_fit_text(fig, ax, pad_x, int(round(196 * y_s)), st["model"], avail_w, 50 * 0.72 * sc, color=th["fg"], weight="bold")
        _px_fit_text(fig, ax, pad_x, int(round(256 * y_s)), _tr("Ταχύτητα Decode p50 · Τοπική μέτρηση", "Per-request decode speed (p50) · Local measurement"), avail_w, 27 * 0.72 * sc, color=th["muted"])
        _px_fit_text(fig, ax, pad_x - 6, int(round(396 * y_s)), f"{hero_val} tok/s", avail_w, 104 * 0.72 * sc, color=th["accent"], weight="bold")
        ax.add_patch(Rectangle((pad_x, int(round(500 * y_s))), w_px - 2 * pad_x, 2, fc=th["border"], lw=0))
        for si, (slbl, sval, scol) in enumerate(sec_metrics):
            sx = pad_x + si * int((w_px - 2 * pad_x) / 3)
            ax.text(sx, int(round(556 * y_s)), slbl, ha="left", va="center", family="DejaVu Sans", color=th["muted"], weight="bold", fontsize=24 * 0.72 * sc)
            ax.text(sx, int(round(616 * y_s)), sval, ha="left", va="center", family="DejaVu Sans Mono", color=scol, weight="bold", fontsize=36 * 0.72 * sc)
        ax.add_patch(Rectangle((pad_x, int(round(676 * y_s))), w_px - 2 * pad_x, 2, fc=th["border"], lw=0))
        ax.text(pad_x, int(round(730 * y_s)), _tr("Αναλυτικά σενάρια (tok/s)", "Per-scenario speed (tok/s)"), ha="left", va="center", family="DejaVu Sans", color=th["fg"], weight="bold", fontsize=30 * 0.72 * sc)
        bar_x0, bar_r, bar_top, bar_bot = pad_x, w_px - pad_x, int(round(778 * y_s)), foot_rule - 34

    scens = st["scenarios"][:6]
    if scens:
        max_v = max(v for _, v in scens) * 1.15 or 1.0
        step_y = (bar_bot - bar_top) / max(len(scens), 1)
        bh = min(24 * sc, step_y * 0.34)
        for idx_s, (sid, sval) in enumerate(scens):
            yc = bar_top + (idx_s + 0.42) * step_y
            ax.text(bar_x0, yc - 14 * sc, _short_name(sid, 26), ha="left", va="center", family="DejaVu Sans Mono", color=th["fg"], fontsize=21 * 0.72 * sc)
            ax.text(bar_r, yc - 14 * sc, _el_num(sval, 1, lang=lang), ha="right", va="center", family="DejaVu Sans Mono", color=th["accent"], weight="bold", fontsize=22 * 0.72 * sc)
            full_w = bar_r - bar_x0
            ax.add_patch(Rectangle((bar_x0, yc + 6 * sc), full_w, bh, fc=th["grid"], lw=0))
            ax.add_patch(Rectangle((bar_x0, yc + 6 * sc), max(4.0, (sval / max_v) * full_w), bh, fc=th["accent"], lw=0))
    else:
        ax.text((bar_x0 + bar_r) / 2.0, (bar_top + bar_bot) / 2.0, _tr("Χωρίς ολοκληρωμένα σενάρια", "No completed speed scenarios"), ha="center", va="center", family="DejaVu Sans", color=th["muted"], fontsize=24 * 0.72 * sc)

    alt = f"Local Speed Profile for {st['model']}: Decode p50 {hero_val} tok/s, TTFT p50 {ttft_s}, Peak Throughput {tput_s}, Goodput {gp_s}."
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


def render_speed_versus_card(
    speed_a: Dict[str, Any],
    speed_b: Dict[str, Any],
    out_base: pathlib.Path,
    *,
    theme: str = "dark",
    aspect: str = "16x9",
    formats: Sequence[str] = ("png", "svg"),
    lang: str = "en",
    layout_reports: Optional[Dict[str, Any]] = None,
) -> List[pathlib.Path]:
    """
    Iconic Full-Bleed Local Speed Head-to-Head Card (Section D).
    Strictly refuses any headline speedup when hardware, protocol, or scenarios do not match!
    """
    el = lang == "el"

    def _tr(g: str, e: str) -> str:
        return g if el else e

    th = THEMES.get(theme, THEMES["dark"])
    fig, ax, w_px, h_px, dpi = _px_canvas(aspect, th)
    sa = _extract_speed_summary(speed_a)
    sb = _extract_speed_summary(speed_b)
    eyebrow, na, nb = _split_pair_family(sa["model"], sb["model"], max_short=20)

    # Strict compatibility verification
    reasons: List[str] = []
    if sa["proto"] != sb["proto"]:
        reasons.append("protocol_version mismatch")
    if sa["chip"] != "Local Host" and sb["chip"] != "Local Host" and sa["chip"] != sb["chip"]:
        reasons.append(f"hardware mismatch ({sa['chip']} vs {sb['chip']})")
    ids_a = {sid for sid, _ in sa["scenarios"]}
    ids_b = {sid for sid, _ in sb["scenarios"]}
    shared_ids = sorted(ids_a & ids_b)
    if not shared_ids:
        reasons.append("0 shared completed scenarios")
    compatible = len(reasons) == 0

    if aspect == "16x9":
        pad_x, sc = 64, 0.86
        hdr_y, hdr_rule = 54, 92
        foot_rule, foot_y = 824, 862
    elif aspect == "square":
        pad_x, sc = 64, 0.94
        hdr_y, hdr_rule = 66, 110
        foot_rule, foot_y = 1100, 1148
    else:
        pad_x, sc = 64, 1.0
        hdr_y, hdr_rule = 76, 127
        foot_rule, foot_y = 1231, 1286

    _px_draw_header(ax, w_px, h_px, th, f"LOCAL SPEED H2H   /   {eyebrow.split('/')[0].strip()[:20]}", pad_x=pad_x, header_y=hdr_y, rule_y=hdr_rule, scale=sc)
    _px_draw_footer(ax, w_px, h_px, th, "bench-tc compare --metric speed", f"{len(shared_ids)} matched scenarios   /   {sa['chip']}", pad_x=pad_x, rule_y=foot_rule, foot_y=foot_y, scale=sc)

    if not compatible:
        mid_y = (hdr_rule + foot_rule) / 2.0
        ax.add_patch(Rectangle((pad_x, mid_y - 110 * sc), 12, 220 * sc, fc=th["bad"], lw=0))
        ax.text(pad_x + 36, mid_y - 58 * sc, "INCOMPATIBLE SPEED RUNS", ha="left", va="center", family="DejaVu Sans Mono", color=th["bad"], weight="bold", fontsize=44 * 0.72 * sc)
        ax.text(pad_x + 36, mid_y + 12 * sc, _short_name("Headline speedup withheld: " + "; ".join(reasons), 76), ha="left", va="center", family="DejaVu Sans", color=th["fg"], weight="bold", fontsize=28 * 0.72 * sc)
        ax.text(pad_x + 36, mid_y + 68 * sc, _tr("Εκτέλεσε και τα δύο μοντέλα στο ίδιο hardware και πρωτόκολλο.", "Re-run both models on identical hardware, protocol, and scenarios."), ha="left", va="center", family="DejaVu Sans", color=th["muted"], fontsize=24 * 0.72 * sc)
        alt = f"Incompatible speed runs ({sa['model']} vs {sb['model']}): {'; '.join(reasons)}. No headline speedup reported."
        return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)

    da = sa["decode_p50"] or 0.0
    db = sb["decode_p50"] or 0.0
    ratio = (db / da) if (da > 0 and db > 0) else 1.0
    if ratio >= 1.02:
        verdict = _tr(f"{nb}: {_el_num(ratio, 2, lang='el')}× ταχύτερο", f"{nb} is {_el_num(ratio, 2, lang='en')}× faster")
    elif ratio <= 0.98:
        verdict = _tr(f"{na}: {_el_num(1.0 / ratio, 2, lang='el')}× ταχύτερο", f"{na} is {_el_num(1.0 / ratio, 2, lang='en')}× faster")
    else:
        verdict = _tr("Ισοδύναμη ταχύτητα decode", "Matched decode speed")

    ax.text(pad_x, hdr_rule + int(round(68 * sc)), _short_name(verdict, 34), ha="left", va="center", family="DejaVu Sans", color=th["fg"], weight="bold", fontsize=54 * 0.72 * sc)
    ax.text(pad_x, hdr_rule + int(round(126 * sc)), _tr(f"{len(shared_ids)} κοινά σενάρια στο ίδιο μηχάνημα ({sa['chip']})", f"{len(shared_ids)} matched scenarios on {sa['chip']}"), ha="left", va="center", family="DejaVu Sans", color=th["muted"], fontsize=25 * 0.72 * sc)

    # Equal-weight giant decode hero numbers
    num_y = hdr_rule + int(round(274 * sc))
    col2_x = int(w_px * 0.50) if aspect != "16x9" else 420
    for sx, nm, dv, col in [(pad_x, nb, db, th["accent"]), (col2_x, na, da, th["warn"])]:
        ax.add_patch(Rectangle((sx, hdr_rule + int(round(182 * sc))), 42, 7, fc=col, lw=0))
        ax.text(sx + 56, hdr_rule + int(round(185 * sc)), _short_name(nm, 18), ha="left", va="center", family="DejaVu Sans", color=th["fg"], weight="bold", fontsize=30 * 0.72 * sc)
        ax.text(sx - 4, num_y, f"{_el_num(dv, 1, lang=lang)}", ha="left", va="center", family="DejaVu Sans", color=col, weight="bold", fontsize=100 * 0.72 * sc)
        ax.text(sx, num_y + int(round(66 * sc)), "tok/s decode p50", ha="left", va="center", family="DejaVu Sans Mono", color=th["muted"], fontsize=20 * 0.72 * sc)

    metrics = [
        ("Decode p50 (tok/s)", da, db),
        ("Peak Tput (tok/s)", sa["tput_max"] or 0.0, sb["tput_max"] or 0.0),
        (f"Goodput ({sa['goodput_unit'].strip()})", sa["goodput"] or 0.0, sb["goodput"] or 0.0),
    ]
    if aspect == "16x9":
        ax.add_patch(Rectangle((790, 260), 2, 520, fc=th["border"], lw=0))
        bx0, br, btop, bbot = 840, w_px - pad_x, 280, 760
    else:
        ax.add_patch(Rectangle((pad_x, num_y + int(round(112 * sc))), w_px - 2 * pad_x, 2, fc=th["border"], lw=0))
        bx0, br, btop, bbot = pad_x, w_px - pad_x, num_y + int(round(150 * sc)), foot_rule - 34

    step_y = (bbot - btop) / max(len(metrics), 1)
    for mi, (mlbl, va_m, vb_m) in enumerate(metrics):
        ym = btop + mi * step_y
        mmax = max(va_m, vb_m, 1.0) * 1.15
        fw = br - bx0 - 110 * sc
        ax.text(bx0, ym + 16 * sc, mlbl, ha="left", va="center", family="DejaVu Sans", color=th["fg"], weight="bold", fontsize=24 * 0.72 * sc)
        bh = 16 * sc
        ax.add_patch(Rectangle((bx0, ym + 42 * sc), max(4.0, (vb_m / mmax) * fw), bh, fc=th["accent"], lw=0))
        ax.text(bx0 + max(4.0, (vb_m / mmax) * fw) + 12 * sc, ym + 42 * sc + bh / 2.0, _el_num(vb_m, 1, lang=lang), ha="left", va="center", family="DejaVu Sans Mono", color=th["accent"], weight="bold", fontsize=21 * 0.72 * sc)
        ax.add_patch(Rectangle((bx0, ym + 66 * sc), max(4.0, (va_m / mmax) * fw), bh, fc=th["warn"], lw=0))
        ax.text(bx0 + max(4.0, (va_m / mmax) * fw) + 12 * sc, ym + 66 * sc + bh / 2.0, _el_num(va_m, 1, lang=lang), ha="left", va="center", family="DejaVu Sans Mono", color=th["warn"], weight="bold", fontsize=21 * 0.72 * sc)

    alt = f"Speed Head-to-Head: {sb['model']} ({db:.1f} tok/s) vs {sa['model']} ({da:.1f} tok/s) across {len(shared_ids)} shared scenarios."
    return _save_fig(fig, out_base, formats, dpi, th["bg"], alt_text=alt, layout_reports=layout_reports)


def export_social_pack(
    run_path: pathlib.Path,
    out_dir: Optional[pathlib.Path] = None,
    *,
    theme: str = "dark",
    formats: Sequence[str] = ("png", "svg"),
    aspect: str = "16x9",
    model_filter: Optional[str] = None,
    include_editorial_slides: bool = True,
    lang: str = "en",
) -> Dict[str, Any]:
    """Export full Social Media Graph & Card Pack v2 (classic 5 cards + 3 iconic editorial slides + alt text)."""
    doc = _load_results_doc(run_path)
    models = list(doc.get("models") or [])
    if model_filter:
        models = [m for m in models if model_filter.lower() in str(m.get("model", "")).lower()]
    if not models:
        raise ValueError(f"No models available to export in {run_path}")
    models.sort(key=lambda m: -float((m.get("summary") or {}).get("indices", {}).get("composite") or -1.0))

    dest = pathlib.Path(out_dir) if out_dir else ((pathlib.Path(run_path) if pathlib.Path(run_path).is_dir() else pathlib.Path(run_path).parent) / "social")
    dest.mkdir(parents=True, exist_ok=True)
    th = THEMES.get(theme, THEMES["dark"])

    layout_reports: Dict[str, Any] = {}
    paginated_files: List[pathlib.Path] = []
    files: List[pathlib.Path] = []
    files += _render_overview_radar(doc, models, dest / "card_1_overview_radar", th, aspect, formats, layout_reports=layout_reports)
    files += _render_leaderboard(doc, models, dest / "card_2_leaderboard", th, aspect, formats, layout_reports=layout_reports, paginated_out=paginated_files)
    files += _render_pareto(doc, models, dest / "card_3_pareto", th, aspect, formats, layout_reports=layout_reports)
    files += _render_heatmap(doc, models, dest / "card_4_pillar_heatmap", th, aspect, formats, layout_reports=layout_reports)
    if len(models) >= 2:
        # Compare baseline (#2 = A) vs lead (#1 = B) so Δ = B - A matches report.html & slide_1_decision!
        files += render_versus_battle_card(doc, models[1], models[0], dest / "card_5_versus_battle", theme=theme, aspect=aspect, formats=formats, lang=lang, layout_reports=layout_reports)

    editorial_slides: List[pathlib.Path] = []
    if include_editorial_slides:
        editorial_slides = render_editorial_story_pack(doc, models, dest / "slides", theme=theme, aspect=aspect, formats=formats, lang=lang, layout_reports=layout_reports)

    alt_files = sorted(str(p) for p in dest.rglob("*.alt.txt"))
    return {
        "out_dir": str(dest),
        "theme": theme,
        "aspect": aspect,
        "lang": lang,
        "files": [str(f) for f in files],
        "paginated_files": [str(f) for f in paginated_files],
        "editorial_slides": [str(f) for f in editorial_slides],
        "alt_files": alt_files,
        "layout_verification": layout_reports,
    }


def cmd_export_social(
    run_path: pathlib.Path,
    out_dir: Optional[pathlib.Path] = None,
    *,
    theme: str = "dark",
    formats: Sequence[str] = ("png", "svg"),
    aspect: str = "16x9",
    model_filter: Optional[str] = None,
    lang: str = "en",
) -> int:
    res = export_social_pack(run_path, out_dir, theme=theme, formats=formats, aspect=aspect, model_filter=model_filter, lang=lang)
    print(f"[SOCIAL] Exported {len(res['files'])} cards + {len(res['editorial_slides'])} editorial slides ({res['theme']} · {res['aspect']} · {res['lang']}) -> {res['out_dir']}")
    return 0
