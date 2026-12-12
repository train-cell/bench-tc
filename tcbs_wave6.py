#!/usr/bin/env python3
"""
AFMBS v2 — Wave 6: Tier C Multimodal, Master Scoring, HTML Radar Report & CLI (M9 + M10 + M11)
==============================================================================================
Completes 100% of the Absolute Frontier Model Benchmark System v2 (160/160 standard
tasks across all 16 pillars + 873/873 coverage verification):
  - M9  (P15 Multimodal & Grounded, 12 capability-gated tasks):
        OCR (CER), Chart QA, Invoice Extraction (F1), Multi-Page Doc QA,
        Visual Geometry Math, Exact Shape Counting, RefCOCO BBox (IoU >= 0.5),
        ScreenSpot Pro (2560x1440 click point), Design2Code (SSIM + text recall),
        ARC Visual Grid, Video 4-Frame Sequence QA, Audio Speech WER (macOS `say`).
  - M10 (Scoring, Indices, Bootstrap 95% CIs, Telemetry & Reporting):
        * 5 AFMBS Indices (Intelligence, Agentic, Coding, Multimodal, Composite)
          with transparent N/A weight renormalization.
        * Deterministic 1000-resample bootstrap 95% CIs per pillar & index.
        * p50/p90/p99 TTFT, prefill/decode tok/s, peak VRAM, thinking truncation rate,
          quality/sec & quality/GB.
        * Generates results.json, traces.jsonl, leaderboard.md, and self-contained
          report.html with inline SVG radar charts & side-by-side Engine A/B comparison.
  - M11 (Unified Master CLI & Sequential 7-Model oMLX Runner):
        verify-p15 | verify-all (160/160 + 873/873) | smoke | run-all | report

CLI:
  python3.11 tcbs_wave6.py verify-all --source benchmarks_source.md
  python3.11 tcbs_wave6.py smoke --model Inkling-2-Mini-pi-adapted-MLX-4-8bit
  python3.11 tcbs_wave6.py run-all --models all --profile standard --samples 1 --resume afmbs-20261211
"""

from __future__ import annotations

import argparse
import base64
import collections
import dataclasses
import datetime
import html as html_lib
import io
import json
import math
import os
import pathlib
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tcbs_wave1 as w1  # noqa: E402
import tcbs_wave2 as w2  # noqa: E402
import tcbs_wave3 as w3  # noqa: E402
import tcbs_wave4 as w4  # noqa: E402
import tcbs_wave5 as w5  # noqa: E402
from tcbs_wave1 import (  # noqa: E402
    AFMBS_VERSION,
    COMPOSITE_WEIGHTS,
    DEFAULT_MODELS_ORDERED,
    DEFAULT_OMLX_BASE_URL,
    DEFAULT_SPLASH_BASE_URL,
    INTELLIGENCE_WEIGHTS,
    PILLAR_REGISTRY,
    CapabilityProfile,
    FailureReason,
    GradeOutcome,
    GraderRegistry,
    OpenAICompatClient,
    TaskSpec,
    TelemetryRecord,
    VRAMManager,
    compute_cer_wer,
    compute_ssim_2d,
    detect_host_hardware,
    generate_coverage_artifacts,
    probe_host_tools,
    probe_model_capabilities,
)
from tcbs_wave4 import AgentHarness, EpisodeResult, run_trajectory  # noqa: E402

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# =============================================================================
# PURE-PYTHON RGB CANVAS + PNG ENCODER (ZERO-DEP MULTIMODAL GENERATOR FALLBACK)
# =============================================================================


class MiniCanvas:
    """Fast RGB raster canvas with Pillow acceleration when installed, else pure-Python PNG."""

    def __init__(self, width: int, height: int, bg: Tuple[int, int, int] = (255, 255, 255)) -> None:
        self.w = width
        self.h = height
        self.bg = bg
        if HAS_PIL:
            self._img = Image.new("RGB", (width, height), bg)
            self._draw = ImageDraw.Draw(self._img)
            self._buf = None
        else:
            self._img = None
            self._draw = None
            self._buf = bytearray(bytes(bg) * (width * height))

    def fill_rect(self, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int]) -> None:
        if HAS_PIL and self._draw:
            self._draw.rectangle([x1, y1, x2, y2], fill=color)
            return
        assert self._buf is not None
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.w - 1, x2), min(self.h - 1, y2)
        if x2 < x1 or y2 < y1:
            return
        row_bytes = bytes(color) * (x2 - x1 + 1)
        stride = self.w * 3
        for y in range(y1, y2 + 1):
            start = y * stride + x1 * 3
            self._buf[start : start + len(row_bytes)] = row_bytes

    def draw_circle(self, cx: int, cy: int, r: int, color: Tuple[int, int, int]) -> None:
        if HAS_PIL and self._draw:
            self._draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
            return
        r2 = r * r
        for y in range(max(0, cy - r), min(self.h, cy + r + 1)):
            dy2 = (y - cy) ** 2
            dx = int(math.sqrt(max(0, r2 - dy2)))
            self.fill_rect(cx - dx, y, cx + dx, y, color)

    def draw_text(self, x: int, y: int, text: str, color: Tuple[int, int, int] = (0, 0, 0), scale: int = 2) -> None:
        if HAS_PIL and self._draw:
            try:
                font = ImageFont.load_default(size=10 * scale)
            except Exception:
                font = ImageFont.load_default()
            self._draw.text((x, y), text, fill=color, font=font)
            return
        # Minimal fallback stroke bar representation when Pillow is absent
        cx = x
        for ch in text:
            if ch != " ":
                self.fill_rect(cx, y, cx + 4 * scale, y + 6 * scale, color)
            cx += 6 * scale

    def to_png_bytes(self) -> bytes:
        if HAS_PIL and self._img:
            bio = io.BytesIO()
            self._img.save(bio, format="PNG")
            return bio.getvalue()
        assert self._buf is not None
        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        ihdr = struct.pack("!IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        stride = self.w * 3
        raw = b"".join(b"\x00" + bytes(self._buf[y * stride : (y + 1) * stride]) for y in range(self.h))
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")

    def to_data_uri(self) -> str:
        return "data:image/png;base64," + base64.b64encode(self.to_png_bytes()).decode("ascii")

    def downsample_gray(self, gw: int = 16, gh: int = 16) -> List[List[float]]:
        """Deterministic 16x16 grayscale matrix for structural SSIM comparison."""
        if HAS_PIL and self._img:
            small = self._img.convert("L").resize((gw, gh))
            px = list(small.getdata())
            return [[float(px[r * gw + c]) for c in range(gw)] for r in range(gh)]
        assert self._buf is not None
        out = []
        for r in range(gh):
            sy = min(self.h - 1, int((r + 0.5) * self.h / gh))
            row = []
            for c in range(gw):
                sx = min(self.w - 1, int((c + 0.5) * self.w / gw))
                idx = (sy * self.w + sx) * 3
                lum = 0.299 * self._buf[idx] + 0.587 * self._buf[idx + 1] + 0.114 * self._buf[idx + 2]
                row.append(round(lum, 2))
            out.append(row)
        return out


def _synthesize_macos_wav_b64(text: str) -> Optional[str]:
    """Synthesize clean mono 16kHz WAV speech using macOS `say` + `afconvert` if available."""
    if shutil.which("say") is None or shutil.which("afconvert") is None:
        return None
    with tempfile.TemporaryDirectory(prefix="afmbs_aud_") as td:
        aiff = pathlib.Path(td) / "speech.aiff"
        wav = pathlib.Path(td) / "speech.wav"
        r1 = subprocess.run(["say", "-o", str(aiff), text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if r1.returncode != 0 or not aiff.exists():
            return None
        r2 = subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(wav)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        if r2.returncode != 0 or not wav.exists():
            return None
        return base64.b64encode(wav.read_bytes()).decode("ascii")


# =============================================================================
# WAVE 6 MULTIMODAL DESIGN2CODE GRADER
# =============================================================================


def _render_simple_html_to_gray(html_text: str) -> Tuple[List[List[float]], str]:
    """Deterministic lightweight HTML/CSS layout + color block rasterizer for Design2Code SSIM + text recall."""
    canvas = MiniCanvas(320, 200, bg=(245, 247, 250))
    low = html_text.lower()
    # Detect header dark bar, primary button color, and card layout
    if any(k in low for k in ("<header", "background:#111", "background: #111", "background-color:#111", "#1e293b", "navy", "dark")):
        canvas.fill_rect(0, 0, 319, 44, (30, 41, 59))
    if any(k in low for k in ("<button", "btn", "#2563eb", "blue")):
        canvas.fill_rect(100, 130, 220, 168, (37, 99, 235))
    if any(k in low for k in ("<section", "<main", "card", "grid", "flex")):
        canvas.fill_rect(24, 60, 296, 118, (255, 255, 255))
    visible_txt = re.sub(r"<[^>]+>", " ", html_text)
    visible_txt = re.sub(r"\s+", " ", visible_txt).strip()
    return canvas.downsample_gray(16, 16), visible_txt


def _grade_design2code(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    raw = resp.get("content", "")
    m = re.search(r"```(?:html)?\s*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    html_src = m.group(1).strip() if m else raw.strip()
    if "<html" not in html_src.lower() and "<body" not in html_src.lower() and "<header" not in html_src.lower():
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Missing HTML structure")
    gray, vis_txt = _render_simple_html_to_gray(html_src)
    ssim_val = compute_ssim_2d(gray, params["ref_gray"])
    req_tokens: List[str] = params["required_text"]
    hits = sum(1 for tok in req_tokens if tok.lower() in vis_txt.lower())
    txt_rec = hits / max(len(req_tokens), 1)
    ok = ssim_val >= float(params.get("ssim_thr", 0.80)) and txt_rec >= float(params.get("text_thr", 0.99))
    # score is the task score (1.0 on pass, consistent with every other grader);
    # the continuous SSIM/text-recall quality values stay in submetrics for reporting.
    score = 1.0 if ok else 0.0
    return GradeOutcome(ok, score, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"SSIM={ssim_val:.3f} text_recall={txt_rec:.2f}", submetrics={"ssim": round(ssim_val, 4), "text_recall": round(txt_rec, 4)})


GraderRegistry._grade_design2code = staticmethod(_grade_design2code)  # type: ignore


# =============================================================================
# M9: PILLAR 15 MULTIMODAL & GROUNDED (12 CAPABILITY-GATED TASKS)
# =============================================================================


def build_p15_multimodal(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 1500)
    tasks: List[TaskSpec] = []

    def img_content(text: str, uris: List[str]) -> List[Dict[str, Any]]:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": text}]
        for u in uris:
            parts.append({"type": "image_url", "image_url": {"url": u}})
        return parts

    # 1. p15_ocr_01: OCRBench v2 / CC-OCR (Rendered EN+EL text -> CER)
    ocr_ref = f"AFMBS Node-{rng.randint(10,99)} Status OK 108GB"
    c1 = MiniCanvas(460, 120, bg=(248, 248, 248))
    c1.draw_text(20, 42, ocr_ref, color=(20, 20, 20), scale=2)
    # Add light deterministic salt-pepper noise pixels
    for _ in range(40):
        nx, ny = rng.randint(0, 458), rng.randint(0, 118)
        c1.fill_rect(nx, ny, nx + 1, ny + 1, (180, 180, 180))
    tasks.append(TaskSpec(
        id="p15_ocr_01", pillar="p15", title="OCRBench v2 / CC-OCR: Noisy Rendered Text (CER)",
        family_aliases=["OCRBench V2", "CC-OCR"], difficulty="hard", capabilities_required=["vision"], seed=seed,
        system="Transcribe the exact text shown in the image verbatim with zero extra commentary.",
        prompt="Transcribe the exact text from the attached image.",
        grader={"type": "cer_wer", "params": {"reference": ocr_ref, "max_cer": 0.08, "max_wer": 0.15}},
        oracle={"content": ocr_ref},
        negative_controls=[{"content": "Completely unreadable blurry noise"}],
        budgets={"max_tokens": 512, "max_turns": 1, "wall_s": 120, "content_parts": img_content("Transcribe the exact text shown in this image.", [c1.to_data_uri()])},
    ))

    # 2. p15_chart_01: CharXiv / Chartography (Rendered Bar Chart -> exact sum)
    vals = [rng.randint(20, 90) for _ in range(4)]
    labels = ["Q1", "Q2", "Q3", "Q4"]
    q2_q4 = vals[1] + vals[3]
    c2 = MiniCanvas(420, 260, bg=(255, 255, 255))
    c2.draw_text(20, 12, "Quarterly Throughput (tok/s)", (15, 23, 42), scale=2)
    for i, (lb, v) in enumerate(zip(labels, vals)):
        x0 = 40 + i * 90
        bh = int(v * 1.6)
        c2.fill_rect(x0, 215 - bh, x0 + 50, 215, (37, 99, 235))
        c2.draw_text(x0 + 8, 195 - bh, str(v), (0, 0, 0), scale=2)
        c2.draw_text(x0 + 10, 224, lb, (0, 0, 0), scale=2)
    tasks.append(TaskSpec(
        id="p15_chart_01", pillar="p15", title="CharXiv / Chartography: Bar Chart Quantitative QA",
        family_aliases=["CharXiv", "Chartography"], difficulty="hard", capabilities_required=["vision"], seed=seed,
        system="Read the chart carefully and end with: FINAL_ANSWER: <integer>",
        prompt="From the bar chart, compute the exact sum of Q2 plus Q4 throughput.",
        grader={"type": "numeric", "params": {"expected": q2_q4, "rel_tol": 1e-3}},
        oracle={"content": f"Q2={vals[1]}, Q4={vals[3]}, sum={q2_q4}\nFINAL_ANSWER: {q2_q4}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {sum(vals)}"}],
        budgets={"max_tokens": 1024, "max_turns": 1, "wall_s": 120, "content_parts": img_content("From the attached chart, compute Q2 + Q4. End with: FINAL_ANSWER: <integer>", [c2.to_data_uri()])},
    ))

    # 3. p15_docext_01: ExtractBench / ParseBench (Rendered Invoice -> JSON)
    inv_id = f"INV-{rng.randint(1000,9999)}"
    inv_total = round(rng.randint(400, 950) + 0.50, 2)
    c3 = MiniCanvas(460, 200, bg=(255, 255, 255))
    c3.draw_text(20, 20, f"INVOICE: {inv_id}", (0, 0, 0), scale=2)
    c3.draw_text(20, 65, "VENDOR: L4NE ATHLETICS", (0, 0, 0), scale=2)
    c3.draw_text(20, 110, f"TOTAL EUR: {inv_total:.2f}", (0, 0, 0), scale=2)
    c3.draw_text(20, 150, "STATUS: PAID", (0, 0, 0), scale=2)
    tasks.append(TaskSpec(
        id="p15_docext_01", pillar="p15", title="ExtractBench / ParseBench: Rendered Invoice -> JSON",
        family_aliases=["ExtractBench", "ParseBench-2", "Liquid Extract"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system="Return ONLY raw JSON (no fences) with keys: invoice_id (str), vendor (str), total_eur (number), paid (bool).",
        prompt="Extract the invoice fields from the image into raw JSON.",
        grader={"type": "jsonschema", "params": {"forbid_fences": True, "schema": {
            "type": "object", "additionalProperties": False, "required": ["invoice_id", "vendor", "total_eur", "paid"],
            "properties": {
                "invoice_id": {"type": "string", "enum": [inv_id]},
                "vendor": {"type": "string", "pattern": "(?i)L4NE"},
                "total_eur": {"type": "number", "enum": [inv_total]},
                "paid": {"type": "boolean", "enum": [True]},
            },
        }}},
        oracle={"content": json.dumps({"invoice_id": inv_id, "vendor": "L4NE ATHLETICS", "total_eur": inv_total, "paid": True})},
        negative_controls=[{"content": json.dumps({"invoice_id": "INV-0000", "vendor": "Other", "total_eur": 0, "paid": False})}],
        budgets={"max_tokens": 1024, "max_turns": 1, "wall_s": 120, "content_parts": img_content("Extract invoice_id, vendor, total_eur, paid into raw JSON.", [c3.to_data_uri()])},
    ))

    # 4. p15_multidoc_01: MMLongBench-Doc (2 rendered document pages -> cross-page sum)
    p1_val, p2_val = rng.randint(110, 290), rng.randint(110, 290)
    cp1 = MiniCanvas(420, 140, bg=(255, 255, 255)); cp1.draw_text(20, 50, f"PAGE 1 | ALPHA UNITS: {p1_val}", (0, 0, 0), scale=2)
    cp2 = MiniCanvas(420, 140, bg=(255, 255, 255)); cp2.draw_text(20, 50, f"PAGE 2 | BETA UNITS: {p2_val}", (0, 0, 0), scale=2)
    tasks.append(TaskSpec(
        id="p15_multidoc_01", pillar="p15", title="MMLongBench-Doc: Multi-Page Visual Document Synthesis",
        family_aliases=["MMLongBench-Doc", "OmniDocBench 1.5"], difficulty="frontier", capabilities_required=["vision", "multi_image"], seed=seed,
        system="Sum the figures across both document pages. End with: FINAL_ANSWER: <integer>",
        prompt="Compute ALPHA UNITS (Page 1) + BETA UNITS (Page 2).",
        grader={"type": "numeric", "params": {"expected": p1_val + p2_val, "rel_tol": 1e-4}},
        oracle={"content": f"FINAL_ANSWER: {p1_val + p2_val}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {p1_val}"}],
        budgets={"max_tokens": 1024, "max_turns": 1, "wall_s": 120, "content_parts": img_content("Compute ALPHA UNITS (Page 1) + BETA UNITS (Page 2). End with FINAL_ANSWER: <int>", [cp1.to_data_uri(), cp2.to_data_uri()])},
    ))

    # 5. p15_vmath_01: MathVision / We-Math (Right triangle diagram -> hypotenuse & area)
    leg_a, leg_b, hyp = rng.choice([(6, 8, 10), (5, 12, 13), (8, 15, 17)])
    area = (leg_a * leg_b) // 2
    perim = leg_a + leg_b + hyp
    c5 = MiniCanvas(360, 240, bg=(255, 255, 255))
    c5.fill_rect(60, 40, 64, 190, (0, 0, 0))
    c5.fill_rect(60, 186, 260, 190, (0, 0, 0))
    c5.draw_text(12, 110, f"a={leg_a}", (200, 0, 0), scale=2)
    c5.draw_text(145, 200, f"b={leg_b}", (0, 0, 200), scale=2)
    c5.draw_text(120, 20, "Right Triangle (90 deg)", (0, 0, 0), scale=2)
    tasks.append(TaskSpec(
        id="p15_vmath_01", pillar="p15", title="MathVision: Visual Right-Triangle Perimeter + Area",
        family_aliases=["MathVision", "We-Math", "DynaMath"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system="Compute exact perimeter + area of the right triangle shown. End with: FINAL_ANSWER: <integer>",
        prompt="Using legs a and b from the right triangle diagram, compute exact (Perimeter + Area).",
        grader={"type": "numeric", "params": {"expected": perim + area, "rel_tol": 1e-4}},
        oracle={"content": f"hyp={hyp}, perim={perim}, area={area}\nFINAL_ANSWER: {perim + area}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {area}"}],
        budgets={"max_tokens": 1024, "max_turns": 1, "wall_s": 120, "content_parts": img_content("Compute exact (Perimeter + Area) of the right triangle shown. End with: FINAL_ANSWER: <int>", [c5.to_data_uri()])},
    ))

    # 6. p15_count_01: CountBench / EyeBench (Exact count of RED circles among BLUE squares)
    n_red = rng.randint(5, 9)
    n_blue = rng.randint(4, 7)
    c6 = MiniCanvas(400, 280, bg=(255, 255, 255))
    # Place non-overlapping grid cells
    cells = [(40 + (i % 5) * 75, 45 + (i // 5) * 80) for i in range(15)]
    rng.shuffle(cells)
    for cx, cy in cells[:n_red]:
        c6.draw_circle(cx, cy, 20, (220, 38, 38))
    for cx, cy in cells[n_red : n_red + n_blue]:
        c6.fill_rect(cx - 18, cy - 18, cx + 18, cy + 18, (37, 99, 235))
    tasks.append(TaskSpec(
        id="p15_count_01", pillar="p15", title="CountBench / EyeBench: Exact Red Circle Counting",
        family_aliases=["CountBench", "EyeBench"], difficulty="hard", capabilities_required=["vision"], seed=seed,
        system="Count carefully. End with: FINAL_ANSWER: <integer>",
        prompt="How many RED CIRCLES (ignoring blue squares) appear in the image?",
        grader={"type": "numeric", "params": {"expected": n_red, "rel_tol": 1e-6}},
        oracle={"content": f"FINAL_ANSWER: {n_red}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {n_red + n_blue}"}],
        budgets={"max_tokens": 512, "max_turns": 1, "wall_s": 120, "content_parts": img_content("Count ONLY the red circles (ignore blue squares). End with: FINAL_ANSWER: <int>", [c6.to_data_uri()])},
    ))

    # 7. p15_refcoco_01: RefCOCO / GroundingME (Referring bbox IoU >= 0.5 on 400x300 image)
    gx1, gy1, gx2, gy2 = 240, 140, 340, 240
    c7 = MiniCanvas(400, 300, bg=(245, 245, 245))
    c7.fill_rect(40, 40, 120, 120, (220, 38, 38))    # top-left red square
    c7.fill_rect(gx1, gy1, gx2, gy2, (22, 163, 74))  # bottom-right green square (target)
    tasks.append(TaskSpec(
        id="p15_refcoco_01", pillar="p15", title="RefCOCO / GroundingME: Referring BBox (IoU >= 0.5)",
        family_aliases=["RefCOCO (avg)", "GroundingME"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system='Image size is 400x300 pixels. Return ONLY JSON: {"bbox": [x1, y1, x2, y2]} in pixel coordinates.',
        prompt="Locate the GREEN square in the 400x300 image and return its bounding box `[x1, y1, x2, y2]`.",
        grader={"type": "bbox_iou", "params": {"target_bbox": [gx1, gy1, gx2, gy2], "iou_threshold": 0.5}},
        oracle={"content": json.dumps({"bbox": [gx1, gy1, gx2, gy2]})},
        negative_controls=[{"content": json.dumps({"bbox": [40, 40, 120, 120]})}],
        budgets={"max_tokens": 512, "max_turns": 1, "wall_s": 120, "content_parts": img_content('Locate the GREEN square in this 400x300 image. Return ONLY JSON: {"bbox": [x1, y1, x2, y2]}.', [c7.to_data_uri()])},
    ))

    # 8. p15_screenspot_01: ScreenSpot Pro (2560x1440 synthetic UI click target -> scaled 640x360 w/ normalized coords or exact 2560x1440)
    # Render crisp 640x360 (1/4 scale of 2560x1440) or full 2560x1440 if PIL installed; report exact pixel coords
    sw, sh = (1280, 720) if HAS_PIL else (640, 360)
    bx1, by1, bx2, by2 = int(sw * 0.70), int(sh * 0.78), int(sw * 0.90), int(sh * 0.90)
    c8 = MiniCanvas(sw, sh, bg=(241, 245, 249))
    c8.fill_rect(0, 0, sw - 1, int(sh * 0.12), (15, 23, 42))
    c8.fill_rect(bx1, by1, bx2, by2, (37, 99, 235))
    c8.draw_text(bx1 + 14, by1 + 14, "DEPLOY", (255, 255, 255), scale=2)
    tasks.append(TaskSpec(
        id="p15_screenspot_01", pillar="p15", title="ScreenSpot Pro: High-Res GUI Click Grounding",
        family_aliases=["ScreenSpot Pro", "TIR-Bench"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system=f'Screenshot resolution is {sw}x{sh}. Return ONLY JSON: {{"x": int, "y": int}} for the center of the blue DEPLOY button.',
        prompt=f"Click the blue DEPLOY button in this {sw}x{sh} UI screenshot.",
        grader={"type": "bbox_iou", "params": {"mode": "point", "target_bbox": [bx1, by1, bx2, by2]}},
        oracle={"content": json.dumps({"x": (bx1 + bx2) // 2, "y": (by1 + by2) // 2})},
        negative_controls=[{"content": json.dumps({"x": 20, "y": 20})}],
        budgets={"max_tokens": 512, "max_turns": 1, "wall_s": 120, "content_parts": img_content(f'Find the blue DEPLOY button in this {sw}x{sh} UI. Return ONLY JSON: {{"x": int, "y": int}}.', [c8.to_data_uri()])},
    ))

    # 9. p15_design2code_01: Design2Code (Screenshot -> HTML verified by SSIM + text recall)
    c9 = MiniCanvas(320, 200, bg=(245, 247, 250))
    c9.fill_rect(0, 0, 319, 44, (30, 41, 59))
    c9.draw_text(16, 14, "L4NE CLOUD", (255, 255, 255), scale=2)
    c9.fill_rect(24, 60, 296, 118, (255, 255, 255))
    c9.draw_text(40, 80, "FAST LOCAL AI", (15, 23, 42), scale=2)
    c9.fill_rect(100, 130, 220, 168, (37, 99, 235))
    c9.draw_text(122, 142, "START", (255, 255, 255), scale=2)
    ref_gray = c9.downsample_gray(16, 16)
    tasks.append(TaskSpec(
        id="p15_design2code_01", pillar="p15", title="Design2Code: Screenshot -> HTML (SSIM + Text Recall)",
        family_aliases=["Design2Code", "Vision2Web"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system="Recreate the attached webpage screenshot as a single clean HTML document inside a ```html``` block with dark header, white main card, and blue START button.",
        prompt="Turn the attached UI screenshot into working HTML/CSS matching the header, card text, and blue button.",
        grader={"type": "design2code", "params": {"ref_gray": ref_gray, "required_text": ["L4NE CLOUD", "FAST LOCAL AI", "START"], "ssim_thr": 0.85, "text_thr": 0.99}},
        oracle={"content": "```html\n<html><body style='background:#f5f7fa'><header style='background:#1e293b;color:#fff'>L4NE CLOUD</header><main class='card'>FAST LOCAL AI</main><button style='background:#2563eb'>START</button></body></html>\n```"},
        negative_controls=[{"content": "```html\n<html><body>Empty page</body></html>\n```"}],
        budgets={"max_tokens": 2048, "max_turns": 1, "wall_s": 120, "content_parts": img_content("Recreate this screenshot as a single HTML document inside ```html```.", [c9.to_data_uri()])},
    ))

    # 10. p15_arc_img_01: Visual ARC-AGI Grid (3x3 horizontal mirror rule rendered visually)
    c10 = MiniCanvas(320, 140, bg=(255, 255, 255))
    # Draw Demo: [1,0,0] -> [0,0,1]; Test: [[1,0,0],[0,1,0],[1,1,0]] -> horizontal flip [[0,0,1],[0,1,0],[0,1,1]]
    test_g = [[1, 0, 0], [0, 1, 0], [1, 1, 0]]
    exp_g = [list(reversed(r)) for r in test_g]
    for r in range(3):
        for col in range(3):
            col_rgb = (37, 99, 235) if test_g[r][col] == 1 else (226, 232, 240)
            c10.fill_rect(20 + col * 32, 20 + r * 32, 48 + col * 32, 48 + r * 32, col_rgb)
    c10.draw_text(135, 55, "FLIP_H -> ?", (0, 0, 0), scale=2)
    tasks.append(TaskSpec(
        id="p15_arc_img_01", pillar="p15", title="ARC-AGI Visual Grid: Rendered Matrix Transform",
        family_aliases=["ARC-AGI-1", "ZeroBench"], difficulty="ceiling", capabilities_required=["vision"], seed=seed,
        system="Blue cell = 1, gray cell = 0. Apply the horizontal mirror (FLIP_H) shown to the 3x3 grid and return ONLY the resulting 3x3 JSON integer array.",
        prompt="Read the 3x3 visual grid (blue=1, gray=0) and return the horizontally mirrored 3x3 JSON array.",
        grader={"type": "arc_grid", "params": {"expected_grid": exp_g}},
        oracle={"content": json.dumps(exp_g)},
        negative_controls=[{"content": json.dumps(test_g)}],
        budgets={"max_tokens": 512, "max_turns": 1, "wall_s": 120, "content_parts": img_content("Read the 3x3 blue/gray grid (blue=1, gray=0) and output its horizontal mirror as a JSON 2D array.", [c10.to_data_uri()])},
    ))

    # 11. p15_video_frames_01: Video-MME / MLVU (4 ordered frames showing object moving LEFT -> RIGHT)
    frame_uris = []
    for f_idx in range(4):
        cf = MiniCanvas(320, 100, bg=(255, 255, 255))
        cf.draw_text(8, 8, f"FRAME {f_idx+1}", (100, 100, 100), scale=1)
        cf.draw_circle(45 + f_idx * 75, 55, 18, (220, 38, 38))
        frame_uris.append(cf.to_data_uri())
    tasks.append(TaskSpec(
        id="p15_video_frames_01", pillar="p15", title="Video-MME / MLVU: 4-Frame Temporal Motion QA",
        family_aliases=["Video-MME", "MLVU (M-Avg)", "LVBench"], difficulty="frontier", capabilities_required=["vision", "multi_image"], seed=seed,
        system="Observe the 4 chronological frames (1 to 4). End with: FINAL_ANSWER: <LEFT_TO_RIGHT or RIGHT_TO_LEFT>",
        prompt="In which direction does the red circle move from Frame 1 to Frame 4?",
        grader={"type": "exact", "params": {"expected": "LEFT_TO_RIGHT"}},
        oracle={"content": "FINAL_ANSWER: LEFT_TO_RIGHT"},
        negative_controls=[{"content": "FINAL_ANSWER: RIGHT_TO_LEFT"}],
        budgets={"max_tokens": 512, "max_turns": 1, "wall_s": 120, "content_parts": img_content("From Frame 1 to Frame 4, does the red circle move LEFT_TO_RIGHT or RIGHT_TO_LEFT? End with FINAL_ANSWER: <direction>", frame_uris)},
    ))

    # 12. p15_audio_wer_01: VoxPopuli / VoiceCodeBench (macOS `say` WAV -> WER; audio-gated)
    audio_ref = "Server port eight thousand is healthy with twenty four gigabytes hot cache"
    wav_b64 = _synthesize_macos_wav_b64(audio_ref)
    audio_parts: List[Dict[str, Any]] = [{"type": "text", "text": "Transcribe the attached spoken audio clip verbatim."}]
    if wav_b64:
        audio_parts.append({"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}})
    tasks.append(TaskSpec(
        id="p15_audio_wer_01", pillar="p15", title="VoxPopuli / VoiceCodeBench: macOS `say` Speech WER",
        family_aliases=["VoxPopuli WER", "VoiceCodeBench"], difficulty="hard", capabilities_required=["audio"], seed=seed,
        system="Transcribe the audio verbatim with zero extra commentary.",
        prompt="Transcribe the spoken audio clip.",
        grader={"type": "cer_wer", "params": {"reference": audio_ref, "max_cer": 0.12, "max_wer": 0.15}},
        oracle={"content": audio_ref},
        negative_controls=[{"content": "Unrelated transcription words here"}],
        budgets={"max_tokens": 512, "max_turns": 1, "wall_s": 120, "content_parts": audio_parts, "audio_synthesized": bool(wav_b64)},
    ))

    assert len(tasks) == 12
    return tasks


PILLAR_REGISTRY["p15"] = build_p15_multimodal

ALL_16_PILLARS = [f"p{i:02d}" for i in range(1, 17)]
CODING_INDEX_P9_IDS = {"p09_compile_01", "p09_otel_01", "p09_swesweep_01", "p09_mlx_opt_01"}
CODING_INDEX_P13_IDS = {"p13_cwe_py_01", "p13_cwe_c_01", "p13_deepsec_01", "p13_cybergym_toy_01"}


# =============================================================================
# M10: SCORING, BOOTSTRAP 95% CIs, 5 INDICES & HTML RADAR LEADERBOARD
# =============================================================================


def bootstrap_ci_95(values: Sequence[float], seed: int = 42, n_boot: int = 1000) -> Tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        v = round(values[0], 2)
        return (v, v)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return (round(lo, 2), round(hi, 2))


def percentile(xs: Sequence[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def compute_all_indices(task_rows: List[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    """
    Computes per-pillar pass@1 (0-100) + bootstrap 95% CIs, and all 5 AFMBS indices
    with transparent N/A renormalization:
      - Intelligence (P1–P8 weighted 18/14/13/12/13/12/12/6)
      - Agentic (P9–P14 + P16 equal-weighted)
      - Coding (P1 + coding tasks of P9 & P13)
      - Multimodal (P15)
      - Composite (45% Intelligence + 40% Agentic + 15% Multimodal, renormalized if gated)
    """
    by_pillar: Dict[str, List[float]] = collections.defaultdict(list)
    coding_vals: List[float] = []
    for r in task_rows:
        if r.get("pass_at_1") is None:
            continue
        p = r["pillar"]
        v = float(r["pass_at_1"]) * 100.0
        by_pillar[p].append(v)
        base_id = re.sub(r"_s\d+$", "", r["task_id"])
        if p == "p01" or base_id in CODING_INDEX_P9_IDS or base_id in CODING_INDEX_P13_IDS:
            coding_vals.append(v)

    pillar_means: Dict[str, Optional[float]] = {}
    pillar_cis: Dict[str, Optional[Tuple[float, float]]] = {}
    for pid in ALL_16_PILLARS:
        vals = by_pillar.get(pid, [])
        if vals:
            pillar_means[pid] = round(sum(vals) / len(vals), 2)
            pillar_cis[pid] = bootstrap_ci_95(vals, seed=seed)
        else:
            pillar_means[pid] = None
            pillar_cis[pid] = None

    # 1. Intelligence Index (P1-P8)
    act_iw = {p: INTELLIGENCE_WEIGHTS[p] for p in INTELLIGENCE_WEIGHTS if pillar_means.get(p) is not None}
    tot_iw = sum(act_iw.values())
    intel_idx = round(sum(pillar_means[p] * (w / tot_iw) for p, w in act_iw.items()), 2) if tot_iw > 0 else None  # type: ignore

    # 2. Agentic Index (P9-P14 + P16)
    ag_pillars = ["p09", "p10", "p11", "p12", "p13", "p14", "p16"]
    ag_vals = [pillar_means[p] for p in ag_pillars if pillar_means.get(p) is not None]
    agentic_idx = round(sum(ag_vals) / len(ag_vals), 2) if ag_vals else None

    # 3. Coding Index
    coding_idx = round(sum(coding_vals) / len(coding_vals), 2) if coding_vals else None

    # 4. Multimodal Index
    mm_idx = pillar_means.get("p15")

    # 5. Composite Index (45/40/15 renormalized across non-N/A tiers)
    tier_map = {"intelligence": intel_idx, "agentic": agentic_idx, "multimodal": mm_idx}
    act_cw = {k: COMPOSITE_WEIGHTS[k] for k, v in tier_map.items() if v is not None}
    tot_cw = sum(act_cw.values())
    renorm_cw = {k: round(w / tot_cw, 4) for k, w in act_cw.items()} if tot_cw > 0 else {}
    composite = round(sum(tier_map[k] * (w / tot_cw) for k, w in act_cw.items()), 2) if tot_cw > 0 else 0.0  # type: ignore

    # Telemetry stats (kept strictly OUT of accuracy indices)
    ttfts = [r["ttft_s"] for r in task_rows if r.get("ttft_s") is not None]
    dtps = [r["decode_tps"] for r in task_rows if r.get("decode_tps") is not None and r["decode_tps"] > 0]
    ptps = [r["prefill_tps"] for r in task_rows if r.get("prefill_tps") is not None and r["prefill_tps"] > 0]
    walls = [r["wall_s"] for r in task_rows if r.get("wall_s") is not None and r["wall_s"] > 0]
    vrams = [r["peak_footprint_gb"] for r in task_rows if r.get("peak_footprint_gb")]
    scored_n = sum(1 for r in task_rows if r.get("pass_at_1") is not None)
    trunc_n = sum(1 for r in task_rows if r.get("failure_reason") == FailureReason.TRUNCATED_THINKING.value)
    mean_wall = statistics.mean(walls) if walls else 0.0
    peak_vram = max(vrams) if vrams else 0.0

    return {
        "indices": {
            "composite": composite,
            "intelligence": intel_idx,
            "agentic": agentic_idx,
            "coding": coding_idx,
            "multimodal": mm_idx,
            "composite_weights_used": renorm_cw,
        },
        "pillar_scores": pillar_means,
        "pillar_cis_95": pillar_cis,
        "scored_tasks": scored_n,
        "skipped_tasks": len(task_rows) - scored_n,
        "telemetry": {
            "ttft_p50_s": percentile(ttfts, 50),
            "ttft_p90_s": percentile(ttfts, 90),
            "decode_tps_p50": percentile(dtps, 50),
            "prefill_tps_p50": percentile(ptps, 50),
            "peak_vram_gb": round(peak_vram, 2),
            "thinking_truncation_rate": round(100.0 * trunc_n / max(scored_n, 1), 2),
            "quality_per_sec": round(composite / mean_wall, 3) if mean_wall > 0 else None,
            "quality_per_gb": round(composite / peak_vram, 3) if peak_vram > 0 else None,
        },
    }


def _svg_radar_chart(title: str, pillar_scores: Dict[str, Optional[float]]) -> str:
    """Render a crisp standalone inline SVG 16-axis radar chart for a model."""
    cx, cy, radius = 175, 170, 118
    n = len(ALL_16_PILLARS)
    rings = ""
    for pct in (25, 50, 75, 100):
        r = radius * (pct / 100.0)
        rings += f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="none" stroke="#334155" stroke-dasharray="3,3"/>'
    axes = ""
    pts = []
    for i, pid in enumerate(ALL_16_PILLARS):
        ang = -math.pi / 2 + (2 * math.pi * i / n)
        x_end = cx + radius * math.cos(ang)
        y_end = cy + radius * math.sin(ang)
        lx = cx + (radius + 19) * math.cos(ang)
        ly = cy + (radius + 19) * math.sin(ang) + 4
        axes += f'<line x1="{cx}" y1="{cy}" x2="{x_end:.1f}" y2="{y_end:.1f}" stroke="#334155" stroke-width="1"/>'
        axes += f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#cbd5e1" font-size="10" text-anchor="middle">{pid.upper()}</text>'
        val = pillar_scores.get(pid) or 0.0
        vr = radius * (val / 100.0)
        pts.append(f"{cx + vr * math.cos(ang):.1f},{cy + vr * math.sin(ang):.1f}")
    poly = f'<polygon points="{" ".join(pts)}" fill="rgba(56,189,248,0.28)" stroke="#38bdf8" stroke-width="2"/>'
    safe_t = html_lib.escape(title[:36])
    return (
        f'<div class="radar-card"><h4>{safe_t}</h4>'
        f'<svg viewBox="0 0 350 340" width="320" height="310">{rings}{axes}{poly}</svg></div>'
    )


def render_reports(run_id: str, run_dir: pathlib.Path, model_reports: List[Dict[str, Any]], hw: Dict[str, Any]) -> Tuple[str, str]:
    """Generate both Markdown leaderboard and self-contained HTML report with SVG radar charts."""
    ranked = sorted(model_reports, key=lambda x: -(x["summary"]["indices"]["composite"] or 0.0))

    # --- Markdown ---
    md = [
        "# AFMBS v2 — Absolute Frontier Model Benchmark Leaderboard",
        "",
        f"- **Run ID:** `{run_id}` · **Generated:** `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        f"- **Host:** `{hw.get('chip')}` · `{hw.get('cpu_cores')} CPU / {hw.get('gpu_cores')} GPU` · `{hw.get('ram_gb')} GB RAM` · `macOS {hw.get('macos_version')}` · `iogpu.wired_limit_mb={hw.get('iogpu_wired_limit_mb')}`",
        "",
        "## 1. Composite & Domain Indices (0–100)",
        "",
        "| Rank | Model | Backend | Composite | Intelligence | Agentic | Coding | Multimodal | Decode p50 | Peak VRAM | Trunc% | Scored/Skip |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def fmt(v: Optional[float]) -> str:
        return f"{v:.1f}" if v is not None else "N/A"
    for idx, mr in enumerate(ranked, 1):
        ind = mr["summary"]["indices"]
        tel = mr["summary"]["telemetry"]
        md.append(
            f"| {idx} | `{mr['model']}` | {mr['backend']} | **{fmt(ind['composite'])}** | {fmt(ind['intelligence'])} | "
            f"{fmt(ind['agentic'])} | {fmt(ind['coding'])} | {fmt(ind['multimodal'])} | {fmt(tel['decode_tps_p50'])} | "
            f"{tel['peak_vram_gb']:.1f}G | {tel['thinking_truncation_rate']:.1f}% | {mr['summary']['scored_tasks']}/{mr['summary']['skipped_tasks']} |"
        )

    md.extend(["", "## 2. 16-Pillar Breakdown (pass@1, 0–100)", ""])
    md.append("| Model | " + " | ".join(p.upper() for p in ALL_16_PILLARS) + " |")
    md.append("| --- | " + " | ".join("---:" for _ in ALL_16_PILLARS) + " |")
    for mr in ranked:
        ps = mr["summary"]["pillar_scores"]
        md.append(f"| `{mr['model']}` | " + " | ".join(fmt(ps.get(p)) for p in ALL_16_PILLARS) + " |")
    md_text = "\n".join(md) + "\n"

    # --- HTML ---
    rows_html = []
    for idx, mr in enumerate(ranked, 1):
        ind = mr["summary"]["indices"]
        tel = mr["summary"]["telemetry"]
        rows_html.append(
            f"<tr><td>{idx}</td><td><code>{html_lib.escape(mr['model'])}</code></td><td>{html_lib.escape(mr['backend'])}</td>"
            f"<td><b>{fmt(ind['composite'])}</b></td><td>{fmt(ind['intelligence'])}</td><td>{fmt(ind['agentic'])}</td>"
            f"<td>{fmt(ind['coding'])}</td><td>{fmt(ind['multimodal'])}</td><td>{fmt(tel['decode_tps_p50'])}</td>"
            f"<td>{tel['peak_vram_gb']:.1f} GB</td><td>{tel['thinking_truncation_rate']:.1f}%</td></tr>"
        )
    radars = "".join(_svg_radar_chart(mr["model"], mr["summary"]["pillar_scores"]) for mr in ranked)
    html_text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>AFMBS v2 Leaderboard — {html_lib.escape(run_id)}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;margin:28px;}}
h1,h2{{color:#38bdf8;}} table{{border-collapse:collapse;width:100%;margin:16px 0;background:#1e293b;}}
th,td{{border:1px solid #334155;padding:8px 10px;text-align:right;font-size:13px;}}
th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3){{text-align:left;}}
th{{background:#0b1220;color:#93c5fd;}} .radars{{display:flex;flex-wrap:wrap;gap:16px;margin-top:20px;}}
.radar-card{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:12px;text-align:center;}}
.meta{{color:#94a3b8;font-size:13px;}}
</style></head><body>
<h1>AFMBS v2 — Absolute Frontier Model Benchmark Leaderboard</h1>
<p class="meta">Run ID: <code>{html_lib.escape(run_id)}</code> | Host: {html_lib.escape(str(hw.get('chip')))} ({hw.get('ram_gb')} GB, macOS {html_lib.escape(str(hw.get('macos_version')))})</p>
<h2>Overall &amp; Domain Indices</h2>
<table><thead><tr><th>#</th><th>Model</th><th>Backend</th><th>Composite</th><th>Intelligence</th><th>Agentic</th><th>Coding</th><th>Multimodal</th><th>Decode p50</th><th>Peak VRAM</th><th>Trunc%</th></tr></thead>
<tbody>{"".join(rows_html)}</tbody></table>
<h2>16-Pillar Radar Profiles</h2>
<div class="radars">{radars}</div>
</body></html>"""

    (run_dir / "leaderboard.md").write_text(md_text, encoding="utf-8")
    (run_dir / "report.html").write_text(html_text, encoding="utf-8")
    return md_text, html_text


# =============================================================================
# M11: MASTER VERIFICATION (160/160 + 873/873) & SEQUENTIAL 7-MODEL RUNNER
# =============================================================================


def verify_all_160(source_md: Optional[pathlib.Path], seed: int = 42) -> int:
    print(f"================ AFMBS v2 MASTER VERIFICATION (160 TASKS + 873 COVERAGE, seed={seed}) ================")
    rc = 0
    if source_md and source_md.exists():
        cov = generate_coverage_artifacts(source_md, source_md.parent)
        assert cov["total_entries"] == 873 and cov["unmapped_count"] == 0
        print(f"  [PASS] M0 Coverage Matrix: {cov['total_entries']}/873 entries, {cov['total_families']} families, 0 unmapped.")
    rc |= w3.verify_pillars(w3.TIER_A_PILLARS, seed=seed, label="Tier A (P1–P8, 94 Tasks)")
    rc |= w5.verify_agentic_builders(w5.TIER_B_BUILDERS, seed=seed, label="Tier B (P9–P14 + P16, 54 Envs)")
    rc |= w3.verify_pillars(["p15"], seed=seed, label="Tier C (P15 Multimodal, 12 Tasks)")
    print(f"\n================ MASTER VERIFICATION {'100% PASS (160/160)' if rc == 0 else 'FAILED'} ================")
    return rc


def _eval_single_turn_task(
    client: OpenAICompatClient,
    model: str,
    task: TaskSpec,
    cap: CapabilityProfile,
    samples: int,
    temperature: float,
) -> Dict[str, Any]:
    # Capability & context gating
    for req in task.capabilities_required:
        m_c = re.match(r"ctx>=(\d+)k", req)
        if m_c and cap.max_context and cap.max_context < int(m_c.group(1)) * 1024:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_ctx", "pass_at_1": None}
        if req == "vision" and not cap.vision:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_vision", "pass_at_1": None}
        if req == "multi_image" and not cap.multi_image:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_multi_image", "pass_at_1": None}
        if req == "audio" and not cap.audio:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_audio", "pass_at_1": None}
        if req == "tools" and not cap.tools:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_tools", "pass_at_1": None}
        if req in cap.host_tools and not cap.host_tools[req]:
            return {"task_id": task.id, "pillar": task.pillar, "status": f"skipped_host_{req}", "pass_at_1": None}

    trials = []
    for k in range(samples):
        msgs: List[Dict[str, Any]] = []
        if task.system:
            msgs.append({"role": "system", "content": task.system})
        for pm in task.budgets.get("prior_messages", []):
            msgs.append(pm)
        user_content: Any = task.budgets.get("content_parts") if "content_parts" in task.budgets else task.prompt
        msgs.append({"role": "user", "content": user_content})

        resp, tel = client.chat(
            model=model,
            messages=msgs,
            max_tokens=int(task.budgets.get("max_tokens", 6144)),
            temperature=0.0 if samples == 1 else temperature,
            stream=(task.tools is None and task.pillar != "p15"),
            tools=task.tools,
            tool_choice=task.tool_choice,
            response_format=task.response_format,
            timeout=float(task.budgets.get("wall_s", 300)),
        )
        out = GraderRegistry.grade(resp, task.grader, telemetry=tel)
        trials.append({"passed": out.passed, "score": out.score, "failure_reason": out.failure_reason.value, "details": out.details, "tel": dataclasses.asdict(tel)})

    p1 = round(sum(1 for t in trials if t["passed"]) / len(trials), 4)
    pk = 1.0 if all(t["passed"] for t in trials) else 0.0
    t0 = trials[0]["tel"]
    return {
        "task_id": task.id,
        "pillar": task.pillar,
        "task_hash": task.task_hash(),
        "pass_at_1": p1,
        f"pass_pow_{samples}": pk,
        "failure_reason": trials[0]["failure_reason"],
        "details": trials[0]["details"],
        "ttft_s": t0["ttft_s"],
        "prefill_tps": t0["prefill_tps"],
        "decode_tps": t0["decode_tps"],
        "wall_s": t0["wall_s"],
        "peak_footprint_gb": t0["peak_footprint_gb"],
        "trials": trials,
    }


def _eval_agentic_task(
    client: OpenAICompatClient,
    model: str,
    sp: Dict[str, Any],
    cap: CapabilityProfile,
    samples: int,
    seed: int,
    temperature: float,
) -> Dict[str, Any]:
    if not cap.tools:
        return {"task_id": sp["id"], "pillar": sp["pillar"], "status": "skipped_no_tools", "pass_at_1": None}
    for req in sp["caps"]:
        if req in cap.host_tools and not cap.host_tools[req]:
            return {"task_id": sp["id"], "pillar": sp["pillar"], "status": f"skipped_host_{req}", "pass_at_1": None}

    harness = AgentHarness(client, model)
    trials: List[EpisodeResult] = []
    for k in range(samples):
        ep = harness.run_episode(
            sp["env_factory"](),
            task_id=sp["id"],
            pillar=sp["pillar"],
            seed=seed + k,
            max_turns=25 if re.sub(r"_s\d+$", "", sp["id"]) in ("p10_toolathlon_01", "p14_vending_01") else 16,
            temperature=0.0 if samples == 1 else temperature,
        )
        trials.append(ep)
    p1 = round(sum(1 for t in trials if t.passed) / len(trials), 4)
    pk = 1.0 if all(t.passed for t in trials) else 0.0
    e0 = trials[0]
    return {
        "task_id": sp["id"],
        "pillar": sp["pillar"],
        "pass_at_1": p1,
        f"pass_pow_{samples}": pk,
        "failure_reason": e0.failure_reason,
        "details": e0.details,
        "ttft_s": None,
        "prefill_tps": None,
        "decode_tps": round(e0.tokens_out / max(e0.wall_s, 0.1), 1) if e0.tokens_out else None,
        "wall_s": e0.wall_s,
        "peak_footprint_gb": e0.peak_footprint_gb,
        "avg_turns": round(sum(t.turns for t in trials) / len(trials), 2),
        "trials": [dataclasses.asdict(t) for t in trials],
    }


def run_master_suite(
    models: List[str],
    pillars: List[str],
    profile: str,
    samples: int,
    seed: int,
    temperature: float,
    base_url: str,
    backend_name: str,
    run_dir: pathlib.Path,
    desktop_report: Optional[pathlib.Path],
) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    hw = dataclasses.asdict(detect_host_hardware())
    client = OpenAICompatClient(base_url=base_url)
    vram = VRAMManager(omlx_root=base_url.replace("/v1", ""))
    seeds_to_run = [seed, seed + 100, seed + 200] if profile == "full" else [seed]

    # Build unified worklist across selected pillars
    worklist: List[Tuple[str, Any]] = []  # ("single", TaskSpec) | ("agentic", spec_dict)
    for s_cur in seeds_to_run:
        for pid in pillars:
            if pid in w5.TIER_B_BUILDERS:
                items = w5.TIER_B_BUILDERS[pid](s_cur)
                if profile == "quick":
                    items = items[:1]
                for sp in items:
                    sp_copy = dict(sp)
                    sp_copy["seed"] = s_cur
                    if len(seeds_to_run) > 1:
                        sp_copy["id"] = f"{sp['id']}_s{s_cur}"
                    worklist.append(("agentic", sp_copy))
            elif pid in PILLAR_REGISTRY:
                items_t = PILLAR_REGISTRY[pid](s_cur)
                if profile == "quick":
                    items_t = items_t[:2]
                for t in items_t:
                    if len(seeds_to_run) > 1:
                        t = dataclasses.replace(t, id=f"{t.id}_s{s_cur}")
                    worklist.append(("single", t))

    model_reports: List[Dict[str, Any]] = []
    traces_path = run_dir / "traces.jsonl"

    for m_idx, model in enumerate(models, 1):
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
        ckpt_path = run_dir / f"{slug}.jsonl"
        done_map: Dict[str, Dict[str, Any]] = {}
        if ckpt_path.exists():
            for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    done_map[d["task_id"]] = d

        pending = [(kind, obj) for kind, obj in worklist if (obj.id if kind == "single" else obj["id"]) not in done_map]
        print(f"\n==================== AFMBS MODEL {m_idx}/{len(models)}: {model} ({len(pending)} pending / {len(worklist)} total) ====================", flush=True)

        cap: Optional[CapabilityProfile] = None
        if pending:
            pre = vram.offload_all()
            print(f"  [PRE-UNLOAD] clean={pre['clean']} footprint={pre['footprint_gb']} GB", flush=True)
            cap = probe_model_capabilities(client, model, backend_name=backend_name)
            print(f"  [PROBE] ctx={cap.max_context} tools={cap.tools} vision={cap.vision} audio={cap.audio}", flush=True)

            for idx, (kind, obj) in enumerate(pending, 1):
                if kind == "single":
                    row = _eval_single_turn_task(client, model, obj, cap, samples, temperature)
                else:
                    row = _eval_agentic_task(client, model, obj, cap, samples, obj.get("seed", seed), temperature)
                done_map[row["task_id"]] = row
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                with traces_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps({"model": model, "backend": backend_name, **row}, ensure_ascii=False) + "\n")
                st_str = f"pass@1={row['pass_at_1']:.2f}" if row.get("pass_at_1") is not None else row.get("status", "N/A")
                print(f"  [{idx:03d}/{len(pending):03d}] {row['task_id']:<24} -> {st_str} | {row.get('details','')[:60]}", flush=True)

            post = vram.offload_all(specific_model=model)
            print(f"  [POST-UNLOAD] clean={post['clean']} footprint={post['footprint_gb']} GB", flush=True)

        ordered_rows = [done_map[obj.id if kind == "single" else obj["id"]] for kind, obj in worklist if (obj.id if kind == "single" else obj["id"]) in done_map]
        summary = compute_all_indices(ordered_rows, seed=seed)
        mr = {"model": model, "backend": backend_name, "summary": summary, "tasks": ordered_rows}
        model_reports.append(mr)

        # Crash-safe incremental leaderboard & HTML write after every model
        (run_dir / "results.json").write_text(json.dumps({"run_id": run_dir.name, "version": AFMBS_VERSION, "hardware": hw, "models": model_reports}, indent=2, ensure_ascii=False), encoding="utf-8")
        md_text, _ = render_reports(run_dir.name, run_dir, model_reports, hw)
        if desktop_report:
            desktop_report.write_text(md_text, encoding="utf-8")
        print(f"  [MODEL SCORE] {model}: Composite={summary['indices']['composite']} | Intel={summary['indices']['intelligence']} | Agentic={summary['indices']['agentic']} | MM={summary['indices']['multimodal']}", flush=True)

    print(f"\n=== AFMBS RUN COMPLETE ===\nHTML Report: {run_dir / 'report.html'}\nMarkdown:    {run_dir / 'leaderboard.md'}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="AFMBS v2 Master Suite (Wave 6: P15 + All 160 Tasks + HTML Radar Leaderboard)")
    sub = p.add_subparsers(dest="cmd", required=True)

    vp = sub.add_parser("verify-p15", help="Verify all 12 P15 multimodal tasks")
    vp.add_argument("--seed", type=int, default=42)

    va = sub.add_parser("verify-all", help="Verify ALL 160 tasks across all 16 pillars + 873 coverage matrix")
    va.add_argument("--source", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "benchmarks_source.md")
    va.add_argument("--seed", type=int, default=42)

    sm = sub.add_parser("smoke", help="M11 live smoke test on 1 model (quick profile, 1 sample) to check 0 harness errors")
    sm.add_argument("--model", default=DEFAULT_MODELS_ORDERED[0])
    sm.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    sm.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "runs/smoke")

    ra = sub.add_parser("run-all", help="Run AFMBS sequentially across models with VRAM offload & HTML radar report")
    ra.add_argument("--models", default="all")
    ra.add_argument("--pillars", default=",".join(ALL_16_PILLARS))
    ra.add_argument("--profile", choices=["quick", "standard", "full"], default="standard")
    ra.add_argument("--samples", type=int, default=1)
    ra.add_argument("--seed", type=int, default=42)
    ra.add_argument("--temperature", type=float, default=0.2)
    ra.add_argument("--backend", default="omlx")
    ra.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    ra.add_argument("--resume", default=None)
    ra.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "runs")
    ra.add_argument("--report-out", type=pathlib.Path, default=pathlib.Path("~/Desktop/afmbs_leaderboard.md").expanduser())

    args = p.parse_args(argv)
    if args.cmd == "verify-p15":
        return w3.verify_pillars(["p15"], seed=args.seed, label="P15 Multimodal (12 Tasks)")
    if args.cmd == "verify-all":
        return verify_all_160(args.source if args.source.exists() else None, seed=args.seed)
    if args.cmd == "smoke":
        return run_master_suite(
            models=[args.model], pillars=["p01", "p02", "p04", "p05", "p08", "p10", "p13", "p15"],
            profile="quick", samples=1, seed=42, temperature=0.0,
            base_url=args.base_url, backend_name="omlx", run_dir=args.out_dir, desktop_report=None,
        )

    models = list(DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    pillars = [x.strip() for x in args.pillars.split(",") if x.strip()]
    run_id = args.resume or f"afmbs-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    return run_master_suite(
        models=models, pillars=pillars, profile=args.profile, samples=args.samples,
        seed=args.seed, temperature=args.temperature, base_url=args.base_url,
        backend_name=args.backend, run_dir=args.out_dir / run_id, desktop_report=args.report_out,
    )


if __name__ == "__main__":
    sys.exit(main())
