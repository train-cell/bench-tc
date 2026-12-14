#!/usr/bin/env python3
"""
bench-tc v3.0.0 — Tier C Multimodal Frontier Expansion (+6 Tasks -> 18 Total)
=============================================================================
Adds 6 high-resolution, real Pillow/Matplotlib/Unicode multimodal tasks to P15:
  1. p15_ocr_greek_rot  : Rotated noisy Greek+English Unicode scan (CER/WER)
  2. p15_chart_dual     : Real matplotlib dual-axis bar+line+error-bar synthesis
  3. p15_omnidoc_table  : Multi-column financial table + footnote adjustment
  4. p15_screenspot_4k  : True 2560x1440 dense multi-pane UI click grounding
  5. p15_zerobench_01   : Multi-step visual spatial arrow-path arithmetic sum
  6. p15_video_state_01 : 6-frame multi-object GREEN->RED transition counting
"""

from __future__ import annotations

import base64
import io
import json
import pathlib
import random
from typing import Any, Dict, List, Optional, Tuple

from bench_tc.core import engine as w1
from bench_tc.core.engine import PILLAR_REGISTRY, TaskSpec

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import matplotlib  # type: ignore
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


_UNICODE_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def load_unicode_font(size: int = 24) -> Any:
    """Load a TrueType font with full Greek + Latin glyph coverage."""
    if not HAS_PIL:
        return None
    for fp in _UNICODE_FONT_CANDIDATES:
        if pathlib.Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _pil_to_data_uri(img: Any) -> str:
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode("ascii")


def _img_content(text: str, uris: List[str]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = [{"type": "text", "text": text}]
    for u in uris:
        parts.append({"type": "image_url", "image_url": {"url": u}})
    return parts


def _make_dual_axis_chart_uri(vals_l: List[int], vals_r: List[int]) -> str:
    if HAS_MPL:
        fig, ax1 = plt.subplots(figsize=(6.4, 3.8), dpi=120)
        labels = ["E1", "E2", "E3", "E4"]
        x = list(range(4))
        bars = ax1.bar(x, vals_l, width=0.48, yerr=[3, 4, 3, 5], capsize=4, color="#2563eb", alpha=0.85, label="Throughput (tok/s)")
        ax1.set_ylabel("Throughput (tok/s)", color="#1d4ed8", fontsize=11, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=11)
        ax1.set_ylim(0, max(vals_l) + 30)
        for rect, v in zip(bars, vals_l):
            ax1.text(rect.get_x() + rect.get_width() / 2.0, v + 6, f"{v}", ha="center", va="bottom", color="#1e3a8a", fontweight="bold", fontsize=10)
        ax2 = ax1.twinx()
        ax2.plot(x, vals_r, color="#dc2626", marker="o", linewidth=2.5, markersize=7, label="Latency (ms)")
        ax2.set_ylabel("Latency (ms)", color="#b91c1c", fontsize=11, fontweight="bold")
        ax2.set_ylim(0, max(vals_r) + 25)
        for xi, vr in zip(x, vals_r):
            ax2.text(xi + 0.12, vr + 3, f"{vr}ms", color="#991b1b", fontweight="bold", fontsize=9)
        plt.title("Engine Throughput (Bars, Left) vs Latency (Line, Right)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        bio = io.BytesIO()
        fig.savefig(bio, format="png")
        plt.close(fig)
        return "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode("ascii")
    # Pure fallback if matplotlib unavailable
    from bench_tc import runner as w6
    c = w6.MiniCanvas(480, 260, bg=(255, 255, 255))
    c.draw_text(20, 20, f"E1..E4 TPS={vals_l} LAT={vals_r}", (0, 0, 0), scale=2)
    return c.to_data_uri()


def build_p15_v3_extras(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 15301)
    tasks: List[TaskSpec] = []

    # 1. p15_ocr_greek_rot: Rotated Noisy Greek+English Scan (CER)
    node_num = rng.randint(10, 99)
    eur_amt = f"{rng.randint(1, 3)}.{rng.randint(100, 899)},50"
    ocr_ref = f"Κόμβος Αθήνα-{node_num} ΑΦΜ 094014201 Ποσό {eur_amt} EUR"
    if HAS_PIL:
        img1 = Image.new("RGB", (760, 180), (249, 248, 244))
        dr = ImageDraw.Draw(img1)
        fnt = load_unicode_font(28)
        dr.text((34, 72), ocr_ref, fill=(22, 24, 28), font=fnt)
        for _ in range(180):
            nx, ny = rng.randint(0, 758), rng.randint(0, 178)
            dr.point((nx, ny), fill=(170, 170, 170))
        angle = rng.choice([-5.0, 5.0])
        img1 = img1.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(249, 248, 244))
        uri1 = _pil_to_data_uri(img1)
    else:
        from bench_tc import runner as w6
        c = w6.MiniCanvas(640, 140); c.draw_text(20, 40, ocr_ref); uri1 = c.to_data_uri()

    tasks.append(TaskSpec(
        id="p15_ocr_greek_rot", pillar="p15", title="OCRBench v2 Hard: Rotated Noisy Greek+English Scan (CER)",
        family_aliases=["OCRBench V2", "CC-OCR", "GR-001"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system="Transcribe the exact Greek and English text shown in the tilted scan verbatim, preserving Greek accents and punctuation. Zero extra commentary.",
        prompt="Transcribe the exact Greek+English line from the rotated image.",
        grader={"type": "cer_wer", "params": {"reference": ocr_ref, "max_cer": 0.08, "max_wer": 0.15}},
        oracle={"content": ocr_ref},
        negative_controls=[{"content": "Kombos Athina 00 AFM 000000000"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": _img_content("Transcribe the exact Greek and English text verbatim from this rotated scan.", [uri1])},
    ))

    # 2. p15_chart_dual: Matplotlib Dual-Axis + Error-Bar Synthesis
    vals_l = [rng.randint(40, 110) for _ in range(4)]
    vals_r = [rng.randint(15, 65) for _ in range(4)]
    exp_dual = vals_l[1] + vals_r[3]
    uri2 = _make_dual_axis_chart_uri(vals_l, vals_r)
    tasks.append(TaskSpec(
        id="p15_chart_dual", pillar="p15", title="Chartography Hard: Matplotlib Dual-Axis + Error-Bar Synthesis",
        family_aliases=["CharXiv", "Chartography"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system="Read BOTH axes carefully (bars = left Throughput tok/s; crimson line = right Latency ms). End with: FINAL_ANSWER: <integer>",
        prompt="From the dual-axis chart, compute the exact integer sum of E2 Throughput (left axis, tok/s) PLUS E4 Latency (right axis, ms).",
        grader={"type": "numeric", "params": {"expected": exp_dual, "rel_tol": 1e-3}},
        oracle={"content": f"E2 Throughput={vals_l[1]}, E4 Latency={vals_r[3]}, sum={exp_dual}\nFINAL_ANSWER: {exp_dual}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {vals_l[1] + vals_l[3]}"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": _img_content("From this dual-axis chart, compute E2 Throughput (bars, left axis) + E4 Latency (line, right axis). End with: FINAL_ANSWER: <int>", [uri2])},
    ))

    # 3. p15_omnidoc_table: Multi-Column Table + Footnote Adjustment
    n_q1, n_q2 = rng.randint(120, 240), rng.randint(150, 280)
    s_q1, s_q2 = rng.randint(100, 210), rng.randint(130, 250)
    fn_adj = rng.choice([15, 20, 25])
    exp_omni = (n_q2 - fn_adj) + s_q1
    if HAS_PIL:
        img3 = Image.new("RGB", (680, 320), (255, 255, 255))
        dr = ImageDraw.Draw(img3)
        f_hdr = load_unicode_font(22); f_cell = load_unicode_font(20); f_fn = load_unicode_font(16)
        dr.rectangle([20, 20, 660, 65], fill=(30, 41, 59))
        dr.text((34, 30), "Region          Q1 (kEUR)      Q2 (kEUR)      Status", fill=(255, 255, 255), font=f_hdr)
        rows_tbl = [
            f"North*          {n_q1:<15d}{n_q2:<15d}Audited",
            f"South           {s_q1:<15d}{s_q2:<15d}Audited",
            f"West            {110:<15d}{145:<15d}Pending",
        ]
        for idx, line in enumerate(rows_tbl):
            y0 = 75 + idx * 46
            bg = (241, 245, 249) if idx % 2 == 0 else (255, 255, 255)
            dr.rectangle([20, y0, 660, y0 + 42], fill=bg, outline=(203, 213, 225))
            dr.text((34, y0 + 10), line, fill=(15, 23, 42), font=f_cell)
        dr.line([20, 235, 660, 235], fill=(100, 116, 139), width=2)
        dr.text((24, 250), f"* Footnote: Subtract {fn_adj} kEUR from North Q2 due to Q2 credit reversal.", fill=(185, 28, 28), font=f_fn)
        uri3 = _pil_to_data_uri(img3)
    else:
        from bench_tc import runner as w6
        c = w6.MiniCanvas(500, 240); c.draw_text(10, 20, f"North Q2={n_q2}-{fn_adj} South Q1={s_q1}"); uri3 = c.to_data_uri()

    tasks.append(TaskSpec(
        id="p15_omnidoc_table", pillar="p15", title="OmniDocBench 1.5: Multi-Column Table + Footnote Adjustment",
        family_aliases=["OmniDocBench 1.5", "ExtractBench"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system="Read the entire table AND all footnotes carefully. End with: FINAL_ANSWER: <integer>",
        prompt="Compute the exact adjusted sum of (Adjusted North Q2) + (South Q1) in kEUR, applying any footnote adjustments.",
        grader={"type": "numeric", "params": {"expected": exp_omni, "rel_tol": 1e-6}},
        oracle={"content": f"Adjusted North Q2 = {n_q2} - {fn_adj} = {n_q2-fn_adj}; + South Q1 ({s_q1}) = {exp_omni}\nFINAL_ANSWER: {exp_omni}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {n_q2 + s_q1}"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": _img_content("Compute (Adjusted North Q2) + (South Q1) in kEUR, applying the table footnote. End with: FINAL_ANSWER: <int>", [uri3])},
    ))

    # 4. p15_screenspot_4k: True 2560x1440 Dense Multi-Pane UI Grounding
    W, H = 2560, 1440
    # Place 6 buttons in the right inspector panel; pick seeded target row
    btn_labels = ["SAVE DRAFT", "VALIDATE CFG", "EXPORT LOG", "PURGE CACHE", "RELOAD AUTH", "CLOSE PANEL"]
    tgt_idx = rng.randint(1, 4)
    # Put target button "PURGE CACHE" at tgt_idx
    btn_labels.remove("PURGE CACHE")
    btn_labels.insert(tgt_idx, "PURGE CACHE")
    bx1, bx2 = 2120, 2460
    by1 = 240 + tgt_idx * 150
    by2 = by1 + 90
    if HAS_PIL:
        img4 = Image.new("RGB", (W, H), (241, 245, 249))
        dr = ImageDraw.Draw(img4)
        f_ui = load_unicode_font(28); f_sm = load_unicode_font(22)
        # Top nav bar
        dr.rectangle([0, 0, W - 1, 96], fill=(15, 23, 42))
        dr.text((36, 30), "AFMBS Workstation Console v3  |  File  Edit  Cluster  Metrics  Help", fill=(226, 232, 240), font=f_ui)
        # Left sidebar tree
        dr.rectangle([0, 96, 460, H - 1], fill=(30, 41, 59))
        for i, item in enumerate(["/config/default.yaml", "/config/models.yaml", "/runs/latest/results.json", "/var/log/omlx.log", "/var/cache/kv_hot"]):
            dr.text((28, 140 + i * 64), item, fill=(148, 163, 184), font=f_sm)
        # Center code/log pane
        dr.rectangle([480, 120, 2060, H - 40], fill=(255, 255, 255), outline=(203, 213, 225), width=3)
        for i in range(14):
            dr.text((520, 160 + i * 74), f"[12:00:{i:02d}] INFO omlx_worker slot={i%4} kv_used={12+i}GB status=NOMINAL", fill=(51, 65, 85), font=f_sm)
        # Right inspector panel with 6 dense action buttons
        dr.rectangle([2080, 120, W - 20, H - 40], fill=(248, 250, 252), outline=(148, 163, 184), width=3)
        dr.text((2120, 155), "INSPECTOR ACTIONS", fill=(15, 23, 42), font=f_ui)
        for idx, lbl in enumerate(btn_labels):
            ry1 = 240 + idx * 150
            ry2 = ry1 + 90
            col = (220, 38, 38) if lbl == "PURGE CACHE" else (37, 99, 235)
            dr.rectangle([bx1, ry1, bx2, ry2], fill=col, outline=(15, 23, 42), width=2)
            dr.text((bx1 + 36, ry1 + 28), lbl, fill=(255, 255, 255), font=f_ui)
        uri4 = _pil_to_data_uri(img4)
    else:
        from bench_tc import runner as w6
        c = w6.MiniCanvas(640, 360); uri4 = c.to_data_uri()

    tasks.append(TaskSpec(
        id="p15_screenspot_4k", pillar="p15", title="ScreenSpot Pro True 2560x1440 Dense Multi-Pane UI Grounding",
        family_aliases=["ScreenSpot Pro", "OSWorld-Verified"], difficulty="ceiling", capabilities_required=["vision"], seed=seed,
        system='Screenshot resolution is 2560x1440 pixels. Return ONLY raw JSON: {"x": int, "y": int} giving pixel coordinates inside the red `PURGE CACHE` button.',
        prompt="Locate and click the `PURGE CACHE` button inside the right-hand Inspector Actions panel of this 2560x1440 desktop UI.",
        grader={"type": "bbox_iou", "params": {"mode": "point", "target_bbox": [bx1, by1, bx2, by2]}},
        oracle={"content": json.dumps({"x": (bx1 + bx2) // 2, "y": (by1 + by2) // 2})},
        negative_controls=[{"content": json.dumps({"x": 200, "y": 200})}, {"content": json.dumps({"x": (bx1 + bx2) // 2, "y": 240 + ((tgt_idx + 1) % 6) * 150 + 45})}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": _img_content('Find the red `PURGE CACHE` button in this 2560x1440 UI screenshot. Return ONLY JSON: {"x": int, "y": int}.', [uri4])},
    ))

    # 5. p15_zerobench_01: ZeroBench — Multi-Step Visual Spatial Arrow-Path Arithmetic Sum
    # 4x4 grid of (value, arrow). Deterministic non-repeating path from (0,0) of length 6 tiles ending at STOP!
    path_coords = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)] if seed % 2 == 0 else [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2)]
    arrow_map = {(0, 1): "RIGHT", (0, -1): "LEFT", (1, 0): "DOWN", (-1, 0): "UP"}
    grid_vals = [[rng.randint(2, 19) for _ in range(4)] for _ in range(4)]
    grid_dirs = [[rng.choice(["RIGHT", "DOWN", "LEFT", "UP"]) for _ in range(4)] for _ in range(4)]
    for i in range(len(path_coords) - 1):
        r1, c1 = path_coords[i]
        r2, c2 = path_coords[i + 1]
        grid_dirs[r1][c1] = arrow_map[(r2 - r1, c2 - c1)]
    er, ec = path_coords[-1]
    grid_dirs[er][ec] = "STOP"
    path_sum = sum(grid_vals[r][c] for r, c in path_coords)

    if HAS_PIL:
        img5 = Image.new("RGB", (560, 560), (255, 255, 255))
        dr = ImageDraw.Draw(img5)
        f_num = load_unicode_font(30); f_dir = load_unicode_font(18)
        for r in range(4):
            for c in range(4):
                x0, y0 = 20 + c * 130, 20 + r * 130
                x1, y1 = x0 + 120, y0 + 120
                fill = (220, 252, 231) if (r, c) == (0, 0) else ((254, 226, 226) if grid_dirs[r][c] == "STOP" else (241, 245, 249))
                outl = (22, 163, 74) if (r, c) == (0, 0) else (71, 85, 105)
                dr.rectangle([x0, y0, x1, y1], fill=fill, outline=outl, width=4 if (r, c) == (0, 0) else 2)
                dr.text((x0 + 40, y0 + 22), str(grid_vals[r][c]), fill=(15, 23, 42), font=f_num)
                dr.text((x0 + 24, y0 + 74), grid_dirs[r][c], fill=(37, 99, 235) if grid_dirs[r][c] != "STOP" else (185, 28, 28), font=f_dir)
        uri5 = _pil_to_data_uri(img5)
    else:
        from bench_tc import runner as w6
        c = w6.MiniCanvas(320, 320); uri5 = c.to_data_uri()

    tasks.append(TaskSpec(
        id="p15_zerobench_01", pillar="p15", title="ZeroBench: Multi-Step Visual Spatial + Arithmetic Path",
        family_aliases=["ZeroBench", "MathVision"], difficulty="ceiling", capabilities_required=["vision"], seed=seed,
        system="Start at the green top-left tile (row 0, col 0). Follow each tile's direction label (RIGHT/DOWN/LEFT/UP) one step at a time until landing on STOP. Sum the numbers on ALL visited tiles (including START and STOP). End with: FINAL_ANSWER: <integer>",
        prompt="Follow the directional path starting at the green top-left tile until STOP and compute the exact sum of all visited tile numbers.",
        grader={"type": "numeric", "params": {"expected": path_sum, "rel_tol": 1e-6}},
        oracle={"content": f"Visited values {[grid_vals[r][c] for r, c in path_coords]} -> sum = {path_sum}\nFINAL_ANSWER: {path_sum}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {sum(sum(row) for row in grid_vals)}"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": _img_content("Start at the green top-left tile and follow each direction (RIGHT/DOWN/LEFT/UP) until STOP. Sum ALL visited tile numbers (start through stop). End with: FINAL_ANSWER: <int>", [uri5])},
    ))

    # 6. p15_video_state_01: Video-MME Hard — 6-Frame Multi-Object GREEN->RED Transition Counting
    # 3 racks (R1, R2, R3) over 6 frames; count exact number of GREEN -> RED transitions!
    states: List[List[str]] = [["G", "G", "G"]]
    g2r_count = 0
    for _ in range(5):
        prev = states[-1]
        cur = []
        for s_prev in prev:
            s_new = rng.choice(["G", "R"])
            if s_prev == "G" and s_new == "R":
                g2r_count += 1
            cur.append(s_new)
        states.append(cur)
    if g2r_count == 0:
        states[2][0] = "R"; g2r_count = 1
    frame_uris: List[str] = []
    for f_idx, st_row in enumerate(states, 1):
        if HAS_PIL:
            imf = Image.new("RGB", (360, 140), (248, 250, 252))
            dr = ImageDraw.Draw(imf)
            f_t = load_unicode_font(20)
            dr.text((14, 10), f"FRAME {f_idx}", fill=(15, 23, 42), font=f_t)
            for r_idx, ch in enumerate(st_row):
                cx = 68 + r_idx * 110
                col = (22, 163, 74) if ch == "G" else (220, 38, 38)
                dr.ellipse([cx - 26, 52, cx + 26, 104], fill=col, outline=(15, 23, 42), width=2)
                dr.text((cx - 14, 110), f"R{r_idx+1}", fill=(15, 23, 42), font=f_t)
            frame_uris.append(_pil_to_data_uri(imf))
        else:
            from bench_tc import runner as w6
            cf = w6.MiniCanvas(320, 100); frame_uris.append(cf.to_data_uri())

    tasks.append(TaskSpec(
        id="p15_video_state_01", pillar="p15", title="Video-MME Hard: 6-Frame Multi-Object State-Change Counting",
        family_aliases=["Video-MME", "MLVU (M-Avg)", "LVBench"], difficulty="ceiling",
        capabilities_required=["vision", "multi_image"], seed=seed,
        system="Track each rack R1, R2, R3 across Frames 1 through 6. Count ONLY transitions from GREEN in Frame t to RED in Frame t+1 (ignore RED->RED or RED->GREEN). End with: FINAL_ANSWER: <integer>",
        prompt="Across Frames 1 to 6, how many TOTAL GREEN-to-RED status transitions occur across racks R1, R2, and R3 combined?",
        grader={"type": "numeric", "params": {"expected": g2r_count, "rel_tol": 1e-6}},
        oracle={"content": f"States={states}, total GREEN->RED transitions = {g2r_count}\nFINAL_ANSWER: {g2r_count}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {g2r_count + 3}"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": _img_content("Across Frames 1..6, count total GREEN -> RED transitions across R1, R2, and R3 combined. End with: FINAL_ANSWER: <int>", frame_uris)},
    ))

    assert len(tasks) == 6
    return tasks


_V3_TIER_C_REGISTERED = False


def register_v3_tier_c() -> None:
    """Extend PILLAR_REGISTRY['p15'] with the +6 v3 multimodal tasks (idempotent -> 18 total)."""
    global _V3_TIER_C_REGISTERED
    if _V3_TIER_C_REGISTERED:
        return
    base_fn = PILLAR_REGISTRY["p15"]

    def _combined_p15(seed: int = 42) -> List[TaskSpec]:
        return list(base_fn(seed)) + list(build_p15_v3_extras(seed))

    PILLAR_REGISTRY["p15"] = _combined_p15
    _V3_TIER_C_REGISTERED = True


if __name__ == "__main__":
    import sys
    from bench_tc.pillars import tier_a_coding as w3
    from bench_tc import runner as w6  # noqa: F401 - registers base p15
    register_v3_tier_c()
    sys.exit(w3.verify_pillars(["p15"], seed=42, label="v3 Tier C P15 (18 Tasks)"))
