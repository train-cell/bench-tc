#!/usr/bin/env python3
"""
bench-tc v4.0.0 — Tier C Multimodal, Master Scoring, Pareto/Radar Report & Runner
=================================================================================
Runs and grades all 267 tasks across 16 pillars (100% MIT taxonomy coverage):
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
  bench-tc verify --seed 42
  bench-tc smoke --model Inkling-2-Mini-pi-adapted-MLX-4-8bit
  bench-tc run --models all --profile standard --samples 1 --resume bench-tc-run
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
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
from bench_tc.core import engine as w1
from bench_tc.core.packs import load_external_pack
from bench_tc.core.stats import pairwise_significance_matrix
from bench_tc.reports.pareto import render_significance_html, render_significance_md, svg_pareto_chart  # noqa: E402
from bench_tc.pillars import tier_a_reasoning as w2  # noqa: E402
from bench_tc.pillars import tier_a_coding as w3  # noqa: E402
from bench_tc.agents import envs_p09_p11 as w4  # noqa: E402
from bench_tc.agents import envs_p12_p16 as w5  # noqa: E402
from bench_tc.pillars import tier_a_v3 as v3a  # noqa: E402
from bench_tc.agents import envs_v3 as v3b  # noqa: E402
from bench_tc.pillars import multimodal_v3 as v3c  # noqa: E402
from bench_tc.core.engine import (  # noqa: E402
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
from bench_tc.agents.envs_p09_p11 import AgentHarness, EpisodeResult, run_trajectory  # noqa: E402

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
            font = v3c.load_unicode_font(size=12 * scale)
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
            px = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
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


def _synthesize_macos_wav_b64(text: str, voice: Optional[str] = None) -> Optional[str]:
    """Cross-platform 16kHz mono WAV synthesizer: macOS `say` -> Linux `espeak-ng`/`espeak` -> pure-Python PCM fallback."""
    with tempfile.TemporaryDirectory(prefix="bench_tc_aud_") as td:
        wav = pathlib.Path(td) / "speech.wav"
        if shutil.which("say") and shutil.which("afconvert"):
            aiff = pathlib.Path(td) / "speech.aiff"
            cmd = ["say"] + (["-v", voice] if voice else []) + ["-o", str(aiff), text]
            r1 = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            if r1.returncode == 0 and aiff.exists():
                r2 = subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(wav)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                if r2.returncode == 0 and wav.exists():
                    return base64.b64encode(wav.read_bytes()).decode("ascii")
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak:
            r = subprocess.run([espeak, "-w", str(wav), text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            if r.returncode == 0 and wav.exists():
                return base64.b64encode(wav.read_bytes()).decode("ascii")
        # Pure-Python deterministic 16kHz mono 16-bit PCM WAV fallback (enables Linux headless CI verification)
        sr, dur_s = 16000, 0.25
        n_samples = int(sr * dur_s)
        freq = 440.0 + (sum(ord(c) for c in text) % 220)
        pcm = bytearray()
        for i in range(n_samples):
            v = int(8000 * math.sin(2.0 * math.pi * freq * i / sr))
            pcm.extend(struct.pack("<h", v))
        data_sz = len(pcm)
        hdr = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data_sz, b"WAVE", b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16, b"data", data_sz)
        return base64.b64encode(hdr + bytes(pcm)).decode("ascii")


# =============================================================================
# WAVE 6 MULTIMODAL DESIGN2CODE GRADER (REAL ISOLATED HEADLESS BROWSER v2)
# =============================================================================


def _grade_design2code(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    from bench_tc.core.design2code_renderer import evaluate_design2code_real

    raw = resp.get("content", "")
    m = re.search(r"```(?:html)?\s*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    html_src = m.group(1).strip() if m else raw.strip()
    if "<html" not in html_src.lower() and "<body" not in html_src.lower() and "<header" not in html_src.lower():
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Missing HTML structure")

    res = evaluate_design2code_real(
        html_src,
        required_text=list(params.get("required_text") or []),
        reference_html=params.get("reference_html"),
        ssim_threshold=float(params.get("ssim_thr", 0.65)),
        text_threshold=float(params.get("text_thr", 0.99)),
    )
    if res["status"] == "unavailable":
        return GradeOutcome(
            False,
            0.0,
            FailureReason.UNAVAILABLE,
            res["details"],
            submetrics=res["submetrics"],
        )
    ok = bool(res["passed"])
    return GradeOutcome(
        ok,
        1.0 if ok else 0.0,
        FailureReason.NONE if ok else FailureReason.WRONG_ANSWER,
        res["details"],
        submetrics=res["submetrics"],
    )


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
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content("Transcribe the exact text shown in this image.", [c1.to_data_uri()])},
    ))

    # 2. p15_chart_01: CharXiv / Chartography (Real Matplotlib Bar Chart -> exact sum)
    vals = [rng.randint(20, 90) for _ in range(4)]
    labels = ["Q1", "Q2", "Q3", "Q4"]
    q2_q4 = vals[1] + vals[3]
    if v3c.HAS_MPL:
        import matplotlib.pyplot as _plt  # type: ignore
        fig, ax = _plt.subplots(figsize=(5.4, 3.4), dpi=120)
        bars = ax.bar(labels, vals, color="#2563eb", width=0.52)
        ax.set_title("Quarterly Throughput (tok/s)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Tokens / sec")
        ax.set_ylim(0, max(vals) + 20)
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2.0, v + 2.5, str(v), ha="center", va="bottom", fontweight="bold")
        fig.tight_layout()
        bio_ch = io.BytesIO()
        fig.savefig(bio_ch, format="png")
        _plt.close(fig)
        chart1_uri = "data:image/png;base64," + base64.b64encode(bio_ch.getvalue()).decode("ascii")
    else:
        c2 = MiniCanvas(420, 260, bg=(255, 255, 255))
        c2.draw_text(20, 12, "Quarterly Throughput (tok/s)", (15, 23, 42), scale=2)
        for i, (lb, v) in enumerate(zip(labels, vals)):
            x0 = 40 + i * 90
            bh = int(v * 1.6)
            c2.fill_rect(x0, 215 - bh, x0 + 50, 215, (37, 99, 235))
            c2.draw_text(x0 + 8, 195 - bh, str(v), (0, 0, 0), scale=2)
            c2.draw_text(x0 + 10, 224, lb, (0, 0, 0), scale=2)
        chart1_uri = c2.to_data_uri()
    tasks.append(TaskSpec(
        id="p15_chart_01", pillar="p15", title="CharXiv / Chartography: Bar Chart Quantitative QA",
        family_aliases=["CharXiv", "Chartography"], difficulty="hard", capabilities_required=["vision"], seed=seed,
        system="Read the chart carefully and end with: FINAL_ANSWER: <integer>",
        prompt="From the bar chart, compute the exact sum of Q2 plus Q4 throughput.",
        grader={"type": "numeric", "params": {"expected": q2_q4, "rel_tol": 1e-3}},
        oracle={"content": f"Q2={vals[1]}, Q4={vals[3]}, sum={q2_q4}\nFINAL_ANSWER: {q2_q4}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {sum(vals)}"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content("From the attached chart, compute Q2 + Q4. End with: FINAL_ANSWER: <integer>", [chart1_uri])},
    ))

    # 3. p15_docext_01: ExtractBench / ParseBench (Rendered Invoice -> JSON)
    inv_id = f"INV-{rng.randint(1000,9999)}"
    inv_total = round(rng.randint(400, 950) + 0.50, 2)
    c3 = MiniCanvas(460, 200, bg=(255, 255, 255))
    c3.draw_text(20, 20, f"INVOICE: {inv_id}", (0, 0, 0), scale=2)
    c3.draw_text(20, 65, "VENDOR: APEX LABS", (0, 0, 0), scale=2)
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
                "vendor": {"type": "string", "pattern": "(?i)APEX"},
                "total_eur": {"type": "number", "enum": [inv_total]},
                "paid": {"type": "boolean", "enum": [True]},
            },
        }}},
        oracle={"content": json.dumps({"invoice_id": inv_id, "vendor": "APEX LABS", "total_eur": inv_total, "paid": True})},
        negative_controls=[{"content": json.dumps({"invoice_id": "INV-0000", "vendor": "Other", "total_eur": 0, "paid": False})}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content("Extract invoice_id, vendor, total_eur, paid into raw JSON.", [c3.to_data_uri()])},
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
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content("Compute ALPHA UNITS (Page 1) + BETA UNITS (Page 2). End with FINAL_ANSWER: <int>", [cp1.to_data_uri(), cp2.to_data_uri()])},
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
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content("Compute exact (Perimeter + Area) of the right triangle shown. End with: FINAL_ANSWER: <int>", [c5.to_data_uri()])},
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
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content("Count ONLY the red circles (ignore blue squares). End with: FINAL_ANSWER: <int>", [c6.to_data_uri()])},
    ))

    # 7. p15_refcoco_01: RefCOCO / GroundingME (Referring bbox IoU >= 0.5 on 400x300 image)
    gx1, gy1, gx2, gy2, rx1, ry1, rx2, ry2 = rng.choice([
        (240, 140, 340, 240, 40, 40, 120, 120),
        (230, 30, 330, 130, 40, 160, 120, 240),
        (50, 160, 150, 260, 250, 40, 330, 120),
    ])
    c7 = MiniCanvas(400, 300, bg=(245, 245, 245))
    c7.fill_rect(rx1, ry1, rx2, ry2, (220, 38, 38))  # red distractor
    c7.fill_rect(gx1, gy1, gx2, gy2, (22, 163, 74))  # green target
    tasks.append(TaskSpec(
        id="p15_refcoco_01", pillar="p15", title="RefCOCO / GroundingME: Referring BBox (IoU >= 0.5)",
        family_aliases=["RefCOCO (avg)", "GroundingME"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system='Image size is 400x300 pixels. Return ONLY JSON: {"bbox": [x1, y1, x2, y2]} in pixel coordinates.',
        prompt="Locate the GREEN square in the 400x300 image and return its bounding box `[x1, y1, x2, y2]`.",
        grader={"type": "bbox_iou", "params": {"target_bbox": [gx1, gy1, gx2, gy2], "iou_threshold": 0.5}},
        oracle={"content": json.dumps({"bbox": [gx1, gy1, gx2, gy2]})},
        negative_controls=[{"content": json.dumps({"bbox": [rx1, ry1, rx2, ry2]})}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content('Locate the GREEN square in this 400x300 image. Return ONLY JSON: {"bbox": [x1, y1, x2, y2]}.', [c7.to_data_uri()])},
    ))

    # 8. p15_screenspot_01: ScreenSpot Pro (synthetic UI click target)
    sw, sh = (1280, 720) if HAS_PIL else (640, 360)
    btn_lbl = rng.choice(["DEPLOY", "PUBLISH", "LAUNCH", "SUBMIT"])
    fx1, fy1 = rng.choice([(0.70, 0.78), (0.62, 0.68), (0.12, 0.74)])
    bx1, by1, bx2, by2 = int(sw * fx1), int(sh * fy1), int(sw * (fx1 + 0.20)), int(sh * (fy1 + 0.12))
    c8 = MiniCanvas(sw, sh, bg=(241, 245, 249))
    c8.fill_rect(0, 0, sw - 1, int(sh * 0.12), (15, 23, 42))
    c8.fill_rect(bx1, by1, bx2, by2, (37, 99, 235))
    c8.draw_text(bx1 + 14, by1 + 14, btn_lbl, (255, 255, 255), scale=2)
    tasks.append(TaskSpec(
        id="p15_screenspot_01", pillar="p15", title="ScreenSpot Pro: High-Res GUI Click Grounding",
        family_aliases=["ScreenSpot Pro", "TIR-Bench"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system=f'Screenshot resolution is {sw}x{sh}. Return ONLY JSON: {{"x": int, "y": int}} for the center of the blue {btn_lbl} button.',
        prompt=f"Click the blue {btn_lbl} button in this {sw}x{sh} UI screenshot.",
        grader={"type": "bbox_iou", "params": {"mode": "point", "target_bbox": [bx1, by1, bx2, by2]}},
        oracle={"content": json.dumps({"x": (bx1 + bx2) // 2, "y": (by1 + by2) // 2})},
        negative_controls=[{"content": json.dumps({"x": 20, "y": 20})}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content(f'Find the blue {btn_lbl} button in this {sw}x{sh} UI. Return ONLY JSON: {{"x": int, "y": int}}.', [c8.to_data_uri()])},
    ))

    # 9. p15_design2code_01: Design2Code (Screenshot -> HTML verified by SSIM + text recall)
    hdr_txt = rng.choice(["BENCH CLOUD", "NEXUS ENGINE", "PULSE STUDIO", "VECTOR LAB"])
    card_txt = rng.choice(["FAST LOCAL AI", "ZERO CLOUD EVAL", "CLEAN METRICS"])
    cta_txt = rng.choice(["START", "LAUNCH", "BEGIN"])
    c9 = MiniCanvas(320, 200, bg=(245, 247, 250))
    c9.fill_rect(0, 0, 319, 44, (30, 41, 59))
    c9.draw_text(16, 14, hdr_txt, (255, 255, 255), scale=2)
    c9.fill_rect(24, 60, 296, 118, (255, 255, 255))
    c9.draw_text(40, 80, card_txt, (15, 23, 42), scale=2)
    c9.fill_rect(100, 130, 220, 168, (37, 99, 235))
    c9.draw_text(122, 142, cta_txt, (255, 255, 255), scale=2)
    ref_gray = c9.downsample_gray(16, 16)
    ref_html = (
        "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<style>body{margin:0;background:#f5f7fa;font-family:sans-serif;color:#0f172a}"
        "header{background:#1e293b;color:#fff;padding:14px 20px;font-weight:700;font-size:18px}"
        "main.card{background:#fff;margin:18px 20px;padding:18px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.08)}"
        ".cta-wrap{text-align:center;margin:16px 0}button{background:#2563eb;color:#fff;border:none;padding:10px 28px;border-radius:6px;font-weight:700;font-size:15px}</style></head>"
        f"<body><header>{hdr_txt}</header><main class='card'>{card_txt}</main><div class='cta-wrap'><button type='button'>{cta_txt}</button></div></body></html>"
    )
    tasks.append(TaskSpec(
        id="p15_design2code_01", pillar="p15", title="Design2Code: Screenshot -> HTML (Real Browser DOM + 2-Viewport SSIM)",
        family_aliases=["Design2Code", "Vision2Web"], difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system=f"Recreate the attached webpage screenshot as a single clean HTML document inside a ```html``` block with dark header, white main card, and blue {cta_txt} button.",
        prompt="Turn the attached UI screenshot into working HTML/CSS matching the header, card text, and blue button.",
        grader={"type": "design2code", "params": {"ref_gray": ref_gray, "reference_html": ref_html, "required_text": [hdr_txt, card_txt, cta_txt], "ssim_thr": 0.65, "text_thr": 0.99}},
        oracle={"content": f"```html\n{ref_html}\n```"},
        negative_controls=[
            {"content": "```html\n<html><body>Empty page</body></html>\n```"},
            {"content": f"<html><body>dark blue card {hdr_txt} {card_txt} {cta_txt}</body></html>"},
        ],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content("Recreate this screenshot as a single HTML document inside ```html```.", [c9.to_data_uri()])},
    ))

    # 10. p15_arc_img_01: Visual ARC-AGI Grid (3x3 horizontal/vertical mirror rule rendered visually)
    c10 = MiniCanvas(320, 140, bg=(255, 255, 255))
    arc_grids = [
        [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
        [[1, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[0, 1, 1], [0, 0, 1], [1, 0, 0]],
        [[1, 0, 1], [1, 1, 0], [0, 0, 1]],
    ]
    test_g = arc_grids[seed % len(arc_grids)]
    flip_mode = "FLIP_H" if ((seed // len(arc_grids)) % 2 == 0) else "FLIP_V"
    exp_g = [list(reversed(r)) for r in test_g] if flip_mode == "FLIP_H" else list(reversed([list(r) for r in test_g]))
    if exp_g == test_g:
        flip_mode = "FLIP_H"
        exp_g = [list(reversed(r)) for r in test_g]
    for r in range(3):
        for col in range(3):
            col_rgb = (37, 99, 235) if test_g[r][col] == 1 else (226, 232, 240)
            c10.fill_rect(20 + col * 32, 20 + r * 32, 48 + col * 32, 48 + r * 32, col_rgb)
    c10.draw_text(135, 55, f"{flip_mode} -> ?", (0, 0, 0), scale=2)
    flip_desc = "horizontal mirror (FLIP_H)" if flip_mode == "FLIP_H" else "vertical mirror (FLIP_V)"
    tasks.append(TaskSpec(
        id="p15_arc_img_01", pillar="p15", title="ARC-AGI Visual Grid: Rendered Matrix Transform",
        family_aliases=["ARC-AGI-1", "ZeroBench"], difficulty="ceiling", capabilities_required=["vision"], seed=seed,
        system=f"Blue cell = 1, gray cell = 0. Apply the {flip_desc} shown to the 3x3 grid and return ONLY the resulting 3x3 JSON integer array.",
        prompt=f"Read the 3x3 visual grid (blue=1, gray=0) and return the {flip_desc} 3x3 JSON array.",
        grader={"type": "arc_grid", "params": {"expected_grid": exp_g}},
        oracle={"content": json.dumps(exp_g)},
        negative_controls=[{"content": json.dumps(test_g)}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content(f"Read the 3x3 blue/gray grid (blue=1, gray=0) and output its {flip_desc} as a JSON 2D array.", [c10.to_data_uri()])},
    ))

    # 11. p15_video_frames_01: Video-MME / MLVU (4 ordered frames showing object moving LEFT <-> RIGHT)
    ltr = bool((seed + rng.randint(0, 1)) % 2)
    if seed == 42:
        ltr = True
    elif seed == 99:
        ltr = False
    exp_dir = "LEFT_TO_RIGHT" if ltr else "RIGHT_TO_LEFT"
    opp_dir = "RIGHT_TO_LEFT" if ltr else "LEFT_TO_RIGHT"
    col_name, col_rgb = rng.choice([("red", (220, 38, 38)), ("blue", (37, 99, 235)), ("green", (22, 163, 74)), ("orange", (234, 88, 12))])
    y_off = rng.choice([48, 55, 62])
    frame_uris = []
    for f_idx in range(4):
        cf = MiniCanvas(320, 100, bg=(255, 255, 255))
        cf.draw_text(8, 8, f"FRAME {f_idx+1}", (100, 100, 100), scale=1)
        x_pos = (45 + f_idx * 75) if ltr else (270 - f_idx * 75)
        cf.draw_circle(x_pos, y_off, 18, col_rgb)
        frame_uris.append(cf.to_data_uri())
    tasks.append(TaskSpec(
        id="p15_video_frames_01", pillar="p15", title="Video-MME / MLVU: 4-Frame Temporal Motion QA",
        family_aliases=["Video-MME", "MLVU (M-Avg)", "LVBench"], difficulty="frontier", capabilities_required=["vision", "multi_image"], seed=seed,
        system="Observe the 4 chronological frames (1 to 4). End with: FINAL_ANSWER: <LEFT_TO_RIGHT or RIGHT_TO_LEFT>",
        prompt=f"In which direction does the {col_name} circle move from Frame 1 to Frame 4?",
        grader={"type": "exact", "params": {"expected": exp_dir}},
        oracle={"content": f"FINAL_ANSWER: {exp_dir}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {opp_dir}"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": img_content(f"From Frame 1 to Frame 4, does the {col_name} circle move LEFT_TO_RIGHT or RIGHT_TO_LEFT? End with FINAL_ANSWER: <direction>", frame_uris)},
    ))

    # 12. p15_audio_wer_01: VoxPopuli / VoiceCodeBench (cross-platform synthesized WAV -> WER; audio-gated)
    port_w = rng.choice(["eight thousand", "eight thousand one", "nine thousand", "seven thousand two"])
    gb_w = rng.choice(["twenty four", "thirty two", "forty eight", "sixty four"])
    audio_ref = f"Server port {port_w} is healthy with {gb_w} gigabytes hot cache"
    wav_b64 = _synthesize_macos_wav_b64(audio_ref)
    audio_parts: List[Dict[str, Any]] = [{"type": "text", "text": "Transcribe the attached spoken audio clip verbatim."}]
    if wav_b64:
        audio_parts.append({"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}})
    tasks.append(TaskSpec(
        id="p15_audio_wer_01", pillar="p15", title="VoxPopuli / VoiceCodeBench: Speech WER",
        family_aliases=["VoxPopuli WER", "VoiceCodeBench"], difficulty="hard", capabilities_required=["audio"], seed=seed,
        system="Transcribe the audio verbatim with zero extra commentary.",
        prompt="Transcribe the spoken audio clip.",
        grader={"type": "cer_wer", "params": {"reference": audio_ref, "max_cer": 0.12, "max_wer": 0.15}},
        oracle={"content": audio_ref},
        negative_controls=[{"content": "Unrelated transcription words here"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 180, "content_parts": audio_parts, "audio_synthesized": bool(wav_b64)},
    ))

    assert len(tasks) == 12
    return tasks


PILLAR_REGISTRY["p15"] = build_p15_multimodal

# Register all AFMBS / TCBS v3.0.0 expansions (+100 tasks -> 260 total across 16 pillars)
v3a.register_v3_tier_a()
v3b.register_v3_tier_b()
v3c.register_v3_tier_c()

ALL_16_PILLARS = [f"p{i:02d}" for i in range(1, 17)]
CODING_INDEX_P9_IDS = {"p09_compile_01", "p09_compile_02", "p09_otel_01", "p09_swesweep_01", "p09_swesweep_02", "p09_mlx_opt_01"}
CODING_INDEX_P13_IDS = {"p13_cwe_py_01", "p13_cwe_c_01", "p13_deepsec_01", "p13_cybergym_toy_01", "p13_sec_ace_01"}
LONG_HORIZON_AGENT_IDS = {"p10_toolathlon_01", "p14_vending_01", "p14_vending_hard", "p14_rct_park_01", "p16_frontiermem_hard", "p16_drift_adapt_01"}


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
    Computes per-pillar pass@1 (0-100) + bootstrap 95% CIs, and all AFMBS v2 indices
    with NO premature intermediate rounding and transparent N/A handling:
      - Intelligence (P1–P8 weighted 18/14/13/12/13/12/12/6)
      - Agentic (P9–P14 + P16 equal-weighted)
      - Coding (P1 + coding tasks of P9 & P13)
      - Multimodal (P15)
      - Composite (45% Intelligence + 40% Agentic + 15% Multimodal, renormalized if gated;
        strictly `None` when no weighted Composite tiers are present, NEVER 0.0!)
      - P17 Multi-Agent standalone index (strictly OUTSIDE Composite!)
    """
    from bench_tc.core.comparison import _is_valid_scored_row
    from bench_tc.core.schema import ExecutionStatus, GradeStatus

    by_pillar: Dict[str, List[float]] = collections.defaultdict(list)
    coding_vals: List[float] = []
    scored_rows: List[Dict[str, Any]] = []
    infra_error_n = 0
    unavailable_n = 0
    skipped_n = 0
    for r in task_rows:
        es = r.get("execution_status")
        gs = r.get("grade_status")
        if es == ExecutionStatus.INFRA_ERROR.value or gs == GradeStatus.PENDING.value:
            infra_error_n += 1
            continue
        if es == ExecutionStatus.UNAVAILABLE.value or gs == GradeStatus.UNAVAILABLE.value or r.get("failure_reason") == FailureReason.UNAVAILABLE.value:
            unavailable_n += 1
            continue
        if not _is_valid_scored_row(r):
            skipped_n += 1
            continue
        scored_rows.append(r)
        p = str(r["pillar"]).lower()
        v = float(r["pass_at_1"]) * 100.0
        by_pillar[p].append(v)
        base_id = re.sub(r"_s\d+$", "", str(r["task_id"]))
        if p == "p01" or base_id in CODING_INDEX_P9_IDS or base_id in CODING_INDEX_P13_IDS:
            coding_vals.append(v)

    pillar_means_raw: Dict[str, Optional[float]] = {}
    pillar_means: Dict[str, Optional[float]] = {}
    pillar_cis: Dict[str, Optional[Tuple[float, float]]] = {}
    for pid in ALL_16_PILLARS:
        vals = by_pillar.get(pid, [])
        if vals:
            raw_m = sum(vals) / len(vals)
            pillar_means_raw[pid] = raw_m
            pillar_means[pid] = round(raw_m, 2)
            pillar_cis[pid] = bootstrap_ci_95(vals, seed=seed)
        else:
            pillar_means_raw[pid] = None
            pillar_means[pid] = None
            pillar_cis[pid] = None

    # Standalone P17 Multi-Agent index (strictly excluded from Composite 45/40/15 weights)
    p17_vals = by_pillar.get("p17", [])
    p17_idx: Optional[float] = round(sum(p17_vals) / len(p17_vals), 2) if p17_vals else None
    if p17_vals:
        pillar_means["p17"] = p17_idx
        pillar_cis["p17"] = bootstrap_ci_95(p17_vals, seed=seed)

    # 1. Intelligence Index (P1-P8) — unrounded intermediate computation
    act_iw = {p: INTELLIGENCE_WEIGHTS[p] for p in INTELLIGENCE_WEIGHTS if pillar_means_raw.get(p) is not None}
    tot_iw = sum(act_iw.values())
    intel_raw: Optional[float] = sum(float(pillar_means_raw[p]) * (w / tot_iw) for p, w in act_iw.items()) if tot_iw > 0 else None  # type: ignore[arg-type]
    intel_idx = round(intel_raw, 2) if intel_raw is not None else None

    # 2. Agentic Index (P9-P14 + P16) — unrounded intermediate computation
    ag_pillars = ["p09", "p10", "p11", "p12", "p13", "p14", "p16"]
    ag_vals_raw = [float(pillar_means_raw[p]) for p in ag_pillars if pillar_means_raw.get(p) is not None]
    agentic_raw: Optional[float] = (sum(ag_vals_raw) / len(ag_vals_raw)) if ag_vals_raw else None
    agentic_idx = round(agentic_raw, 2) if agentic_raw is not None else None

    # 3. Coding Index
    coding_idx = round(sum(coding_vals) / len(coding_vals), 2) if coding_vals else None

    # 4. Multimodal Index
    mm_raw = pillar_means_raw.get("p15")
    mm_idx = round(mm_raw, 2) if mm_raw is not None else None

    # 5. Composite Index (45/40/15 renormalized across non-N/A tiers, NO premature rounding; None when empty!)
    tier_map_raw = {"intelligence": intel_raw, "agentic": agentic_raw, "multimodal": mm_raw}
    act_cw = {k: COMPOSITE_WEIGHTS[k] for k, v in tier_map_raw.items() if v is not None}
    tot_cw = sum(act_cw.values())
    renorm_cw = {k: round(w / tot_cw, 4) for k, w in act_cw.items()} if tot_cw > 0 else {}
    composite_raw: Optional[float] = sum(float(tier_map_raw[k]) * (w / tot_cw) for k, w in act_cw.items()) if tot_cw > 0 else None  # type: ignore[arg-type]
    composite: Optional[float] = round(composite_raw, 2) if composite_raw is not None else None

    # Telemetry stats (kept strictly OUT of accuracy indices)
    ttfts = [r["ttft_s"] for r in task_rows if r.get("ttft_s") is not None]
    dtps = [r["decode_tps"] for r in task_rows if r.get("decode_tps") is not None and r["decode_tps"] > 0]
    ptps = [r["prefill_tps"] for r in task_rows if r.get("prefill_tps") is not None and r["prefill_tps"] > 0]
    walls = [r["wall_s"] for r in task_rows if r.get("wall_s") is not None and r["wall_s"] > 0]
    vrams = [r["peak_footprint_gb"] for r in task_rows if r.get("peak_footprint_gb")]
    energies = [r["energy_joules"] for r in task_rows if r.get("energy_joules") is not None]
    cache_rates = [r["prefix_cache_hit_rate"] for r in task_rows if r.get("prefix_cache_hit_rate") is not None]
    cached_toks = [r["cached_tokens"] for r in task_rows if r.get("cached_tokens")]
    scored_n = len(scored_rows)
    trunc_n = sum(1 for r in scored_rows if r.get("failure_reason") == FailureReason.TRUNCATED_THINKING.value or int(r.get("truncated_thinking_turns") or 0) > 0)
    mean_wall = statistics.mean(walls) if walls else 0.0
    peak_vram = max(vrams) if vrams else 0.0

    # pass^k and unbiased pass@k headlines
    pow_vals: List[float] = []
    pak_vals: List[float] = []
    for r in scored_rows:
        pk_keys = [k for k in r if k.startswith("pass_pow_")]
        if pk_keys:
            pow_vals.append(float(r[pk_keys[0]]) * 100.0)
        if r.get("pass_at_k") is not None:
            pak_vals.append(float(r["pass_at_k"]) * 100.0)
    pass_pow_k_mean = round(sum(pow_vals) / len(pow_vals), 2) if pow_vals else None
    pass_at_k_mean = round(sum(pak_vals) / len(pak_vals), 2) if pak_vals else None

    # Per-pillar telemetry (p50/p90/p99 TTFT, prefill/decode tok/s, truncation %)
    per_pillar_tel: Dict[str, Dict[str, Any]] = {}
    for pid in ALL_16_PILLARS:
        prows = [r for r in scored_rows if r["pillar"] == pid]
        if not prows:
            continue
        p_ttft = [r["ttft_s"] for r in prows if r.get("ttft_s") is not None]
        p_dec = [r["decode_tps"] for r in prows if r.get("decode_tps") is not None and r["decode_tps"] > 0]
        p_pre = [r["prefill_tps"] for r in prows if r.get("prefill_tps") is not None and r["prefill_tps"] > 0]
        p_trunc = sum(1 for r in prows if r.get("failure_reason") == FailureReason.TRUNCATED_THINKING.value or int(r.get("truncated_thinking_turns") or 0) > 0)
        per_pillar_tel[pid] = {
            "n_scored": len(prows),
            "ttft_p50_s": percentile(p_ttft, 50),
            "ttft_p90_s": percentile(p_ttft, 90),
            "ttft_p99_s": percentile(p_ttft, 99),
            "prefill_tps_p50": percentile(p_pre, 50),
            "decode_tps_p50": percentile(p_dec, 50),
            "truncation_rate_pct": round(100.0 * p_trunc / len(prows), 2),
        }

    # P06 Long-Context Accuracy & Prefill Curve by context length bucket
    lc_buckets: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in scored_rows:
        if r["pillar"] == "p06" and r.get("target_tokens"):
            lc_buckets[int(r["target_tokens"])].append(r)
    long_context_curve: List[Dict[str, Any]] = []
    for tgt_tok in sorted(lc_buckets):
        brows = lc_buckets[tgt_tok]
        acc_b = round(100.0 * sum(float(x["pass_at_1"]) for x in brows) / len(brows), 2)
        pref_b = percentile([x["prefill_tps"] for x in brows if x.get("prefill_tps") and x["prefill_tps"] > 0], 50)
        ttft_b = percentile([x["ttft_s"] for x in brows if x.get("ttft_s") is not None], 50)
        long_context_curve.append({
            "context_tokens": tgt_tok,
            "label": f"{tgt_tok // 1024}K",
            "n_tasks": len(brows),
            "accuracy_pct": acc_b,
            "prefill_tps_p50": pref_b,
            "ttft_p50_s": ttft_b,
        })

    # Paired deltas (Greek vs English control gap on P08; SkillsBench lift on P09; cross-pillar EL drift)
    el_gaps = [float(r["language_gap_el_minus_en"]) * 100.0 for r in scored_rows if r.get("language_gap_el_minus_en") is not None]
    skill_lifts = [float(r["skill_lift_delta"]) * 100.0 for r in scored_rows if r.get("skill_lift_delta") is not None]
    from bench_tc.analysis.diff_gate import analyze_overthinking
    from bench_tc.analysis.micro_profiler import compute_micro_profile
    from bench_tc.pillars.greek_v2 import compute_multilingual_drift
    from bench_tc.pillars.safety_plus import score_safety_plus_results

    ml_drift = compute_multilingual_drift(scored_rows)
    paired_deltas: Dict[str, Any] = {
        "greek_minus_english_pct": round(sum(el_gaps) / len(el_gaps), 2) if el_gaps else None,
        "skillsbench_lift_pct": round(sum(skill_lifts) / len(skill_lifts), 2) if skill_lifts else None,
        "multilingual_drift": ml_drift,
    }
    overthinking_summary = analyze_overthinking(scored_rows)
    micro_prof = compute_micro_profile(scored_rows)
    safety_plus_summary = score_safety_plus_results(scored_rows)

    # Cost, token totals & partial-credit mean
    costs = [float(r["estimated_cost_usd"]) for r in scored_rows if r.get("estimated_cost_usd") is not None]
    ptok_tot = sum(int(r.get("prompt_tokens") or 0) for r in scored_rows)
    ctok_tot = sum(int(r.get("completion_tokens") or 0) for r in scored_rows)
    partials = [float(r.get("partial_score", r["pass_at_1"])) for r in scored_rows]
    mean_partial = round(100.0 * sum(partials) / len(partials), 2) if partials else None

    pillars_scored_16 = [p for p in ALL_16_PILLARS if pillar_means.get(p) is not None]
    out_summary: Dict[str, Any] = {
        "indices": {
            "composite": composite,
            "composite_unrounded": round(composite_raw, 5) if composite_raw is not None else None,
            "intelligence": intel_idx,
            "agentic": agentic_idx,
            "coding": coding_idx,
            "multimodal": mm_idx,
            "p17_multi_agent": p17_idx,
            "pass_pow_k": pass_pow_k_mean,
            "pass_at_k": pass_at_k_mean,
            "partial_score_mean": mean_partial,
            "composite_weights_used": renorm_cw,
        },
        "pillar_scores": pillar_means,
        "pillar_cis_95": pillar_cis,
        "scored_tasks": scored_n,
        "skipped_tasks": skipped_n,
        "infra_error_tasks": infra_error_n,
        "unavailable_tasks": unavailable_n,
        "coverage": {
            "planned_tasks": len(task_rows),
            "scored_tasks": scored_n,
            "skipped_tasks": skipped_n,
            "infra_error_tasks": infra_error_n,
            "unavailable_tasks": unavailable_n,
            "pillars_scored_16": len(pillars_scored_16),
            "pillars_total_16": 16,
            "pillars_present": pillars_scored_16,
            "p17_scored": len(p17_vals),
            "complete_for_composite": (len(pillars_scored_16) == 16 and infra_error_n == 0),
        },
        "paired_deltas": paired_deltas,
        "overthinking": overthinking_summary,
        "long_context_curve": long_context_curve,
        "per_pillar_telemetry": per_pillar_tel,
        "telemetry": {
            "ttft_p50_s": percentile(ttfts, 50),
            "ttft_p90_s": percentile(ttfts, 90),
            "ttft_p99_s": percentile(ttfts, 99),
            "decode_tps_p50": percentile(dtps, 50),
            "decode_tps_p90": percentile(dtps, 90),
            "prefill_tps_p50": percentile(ptps, 50),
            "prefill_tps_p90": percentile(ptps, 90),
            "peak_vram_gb": round(peak_vram, 2),
            "thinking_truncation_rate": round(100.0 * trunc_n / max(scored_n, 1), 2),
            "quality_per_sec": round(composite / mean_wall, 3) if (composite is not None and mean_wall > 0) else None,
            "quality_per_gb": round(composite / peak_vram, 3) if (composite is not None and peak_vram > 0) else None,
            "total_energy_joules": round(sum(energies), 2) if energies else None,
            "prefix_cache_hit_rate_p50": percentile(cache_rates, 50),
            "prefix_cache_hit_rate_mean": round(sum(cache_rates) / len(cache_rates), 4) if cache_rates else None,
            "cached_tokens_total": int(sum(cached_toks)) if cached_toks else 0,
            "total_prompt_tokens": ptok_tot,
            "total_completion_tokens": ctok_tot,
            "total_cost_usd": round(sum(costs), 4),
            "estimated_cost_usd": round(sum(costs), 4),
            "micro_profile": micro_prof,
        },
    }
    if any(v is not None for v in safety_plus_summary.values()):
        out_summary["safety_plus"] = safety_plus_summary
    return out_summary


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
    """Generate both Markdown leaderboard and self-contained HTML report with SVG radar charts, LC curves & paired deltas."""
    ranked = sorted(model_reports, key=lambda x: -(x["summary"]["indices"]["composite"] or 0.0))

    # --- Markdown ---
    md = [
        f"# bench-tc v{AFMBS_VERSION} — Frontier LLM Benchmark Leaderboard",
        "",
        f"- **Run ID:** `{run_id}` · **Generated:** `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        f"- **Suite:** `267 deterministic tasks` across `16 pillars` (`873/873` benchmark catalog coverage)",
        f"- **Host:** `{hw.get('chip')}` · `{hw.get('cpu_cores')} CPU / {hw.get('gpu_cores')} GPU` · `{hw.get('ram_gb')} GB RAM` · `macOS {hw.get('macos_version')}` · `iogpu.wired_limit_mb={hw.get('iogpu_wired_limit_mb')}`",
        "",
        "## 1. Composite & Domain Indices (0–100)",
        "",
        "| Rank | Model | Backend | Composite | Intel | Agentic | Coding | Multimodal | pass@k | pass^k | TTFT p50/p90 | Decode p50 | Prefill p50 | Peak VRAM | Est. Cost | Trunc% | Scored/Skip |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def fmt(v: Optional[float]) -> str:
        return f"{v:.1f}" if v is not None else "N/A"
    for idx, mr in enumerate(ranked, 1):
        ind = mr["summary"]["indices"]
        tel = mr["summary"]["telemetry"]
        ttft_str = f"{tel.get('ttft_p50_s') or 'N/A'}/{tel.get('ttft_p90_s') or 'N/A'}"
        cost_usd = float(tel.get("total_cost_usd") or 0.0)
        cost_str = f"${cost_usd:.3f}" if cost_usd > 0 else "$0 (local)"
        md.append(
            f"| {idx} | `{mr['model']}` | {mr['backend']} | **{fmt(ind['composite'])}** | {fmt(ind['intelligence'])} | "
            f"{fmt(ind['agentic'])} | {fmt(ind['coding'])} | {fmt(ind['multimodal'])} | {fmt(ind.get('pass_at_k'))} | {fmt(ind.get('pass_pow_k'))} | "
            f"{ttft_str} | {fmt(tel.get('decode_tps_p50'))} | {fmt(tel.get('prefill_tps_p50'))} | "
            f"{tel['peak_vram_gb']:.1f}G | {cost_str} | {tel['thinking_truncation_rate']:.1f}% | {mr['summary']['scored_tasks']}/{mr['summary']['skipped_tasks']} |"
        )

    md.extend(["", "## 2. 16-Pillar Breakdown (pass@1, 0–100)", ""])
    md.append("| Model | " + " | ".join(p.upper() for p in ALL_16_PILLARS) + " |")
    md.append("| --- | " + " | ".join("---:" for _ in ALL_16_PILLARS) + " |")
    for mr in ranked:
        ps = mr["summary"]["pillar_scores"]
        md.append(f"| `{mr['model']}` | " + " | ".join(fmt(ps.get(p)) for p in ALL_16_PILLARS) + " |")

    # Section 3: Long-Context Curve (if P06 was run)
    if any(mr["summary"].get("long_context_curve") for mr in ranked):
        md.extend(["", "## 3. Long-Context Scaling Curve (P06 Accuracy & Prefill tok/s)", ""])
        md.append("| Model | Context | Tasks | Accuracy (%) | Prefill p50 (tok/s) | TTFT p50 (s) |")
        md.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for mr in ranked:
            for pt in mr["summary"].get("long_context_curve", []):
                md.append(f"| `{mr['model']}` | {pt['label']} | {pt['n_tasks']} | {pt['accuracy_pct']:.1f} | {fmt(pt['prefill_tps_p50'])} | {fmt(pt['ttft_p50_s'])} |")

    # Section 4: Paired Control Deltas (Greek-EN Gap & SkillsBench Lift)
    if any((mr["summary"].get("paired_deltas") or {}).get("greek_minus_english_pct") is not None or (mr["summary"].get("paired_deltas") or {}).get("skillsbench_lift_pct") is not None for mr in ranked):
        md.extend(["", "## 4. Paired Diagnostic Deltas (Greek−EN Gap & SkillsBench Lift)", ""])
        md.append("| Model | Greek − English Control (pp) | SkillsBench Lift w/ SKILL.md (pp) |")
        md.append("| --- | ---: | ---: |")
        for mr in ranked:
            pd = mr["summary"].get("paired_deltas") or {}
            g_str = f"{pd['greek_minus_english_pct']:+.1f}" if pd.get("greek_minus_english_pct") is not None else "N/A"
            s_str = f"{pd['skillsbench_lift_pct']:+.1f}" if pd.get("skillsbench_lift_pct") is not None else "N/A"
            md.append(f"| `{mr['model']}` | {g_str} | {s_str} |")

    # Section 5: Pairwise Statistical Significance (McNemar Exact & Paired Bootstrap)
    sig_pairs = pairwise_significance_matrix(ranked) if len(ranked) >= 2 else []
    md.extend(render_significance_md(sig_pairs))

    md_text = "\n".join(md) + "\n"

    # --- Editorial Light Self-Contained HTML Report (Section D) ---
    from bench_tc.reports.editorial_report import render_editorial_report_html

    seed_lbl = "42"
    manifest_h = ""
    manifest_p = run_dir / "run_manifest.json"
    if manifest_p.exists():
        try:
            m_doc = json.loads(manifest_p.read_text(encoding="utf-8"))
            seed_lbl = str(m_doc.get("seed_label") or m_doc.get("seed") or "42")
            manifest_h = str(m_doc.get("manifest_hash") or "")[:12]
        except Exception:
            pass
    html_text = render_editorial_report_html(
        run_id=run_id,
        model_reports=model_reports,
        hw=hw,
        version=AFMBS_VERSION,
        seed_label=seed_lbl,
        manifest_hash=manifest_h,
    )

    (run_dir / "leaderboard.md").write_text(md_text, encoding="utf-8")
    (run_dir / "report.html").write_text(html_text, encoding="utf-8")
    return md_text, html_text


# =============================================================================
# M11: MASTER VERIFICATION (267/267 + 873/873) & SEQUENTIAL 7-MODEL RUNNER
# =============================================================================


def verify_all(source_md: Optional[pathlib.Path], seed: int = 42) -> int:
    print(f"================ bench-tc v{AFMBS_VERSION} MASTER VERIFICATION (267 TASKS + TAXONOMY, seed={seed}) ================")
    rc = 0
    if source_md and source_md.exists():
        import tempfile

        with tempfile.TemporaryDirectory(prefix="bench_tc_verify_cov_") as td:
            cov = generate_coverage_artifacts(source_md, pathlib.Path(td))
        assert cov["unmapped_count"] == 0
        if source_md.suffix.lower() in (".yaml", ".yml"):
            assert cov["total_tasks_covered"] == len(w1.STANDARD_TASK_INVENTORY)
            print(f"  [PASS] M0 MIT Taxonomy: {cov['total_entries']} capabilities, {cov['total_tasks_covered']}/{len(w1.STANDARD_TASK_INVENTORY)} tasks covered, 0 unmapped.")
        else:
            assert cov["total_entries"] == 873
            print(f"  [PASS] M0 External Catalogue: {cov['total_entries']}/873 entries, {cov['total_families']} families, 0 unmapped.")
    rc |= w3.verify_pillars(w3.TIER_A_PILLARS, seed=seed, label="Tier A (P1–P8, 162 Tasks)")
    rc |= w5.verify_agentic_builders(w5.TIER_B_BUILDERS, seed=seed, label="Tier B (P9–P14 + P16, 87 Envs)")
    rc |= w3.verify_pillars(["p15"], seed=seed, label="Tier C (P15 Multimodal, 18 Tasks)")
    print(f"\n================ MASTER VERIFICATION {'100% PASS (267/267)' if rc == 0 else 'FAILED'} ================")
    return rc


# Backwards-compatible alias
verify_all_160 = verify_all


def _is_infra_error_text(err: Optional[str]) -> bool:
    if not err:
        return False
    low = err.lower()
    return any(
        tok in low
        for tok in (
            "http 500", "http 502", "http 503", "http 504", "http 507", "http 429",
            "http 52", "connection", "timeout", "timed out", "urlopen", "remotedisconnected",
            "brokenpipe", "eof", "server_error", "insufficient storage", "out of memory",
        )
    )


def _is_safe_transient_error(err: Optional[str]) -> bool:
    if not err:
        return False
    low = err.lower()
    return any(tok in low for tok in ("http 429", "http 502", "http 503", "http 504", "connectionreset", "remotedisconnected"))


def _save_private_artifact(
    artifacts_dir: Optional[pathlib.Path],
    model_slug: str,
    task_id: str,
    sample_idx: int,
    payload: Dict[str, Any],
) -> Optional[str]:
    """Save full un-truncated private response artifact atomically and return relative path."""
    if artifacts_dir is None:
        return None
    from bench_tc.core.manifest import atomic_write_json

    safe_tid = re.sub(r"[^a-zA-Z0-9._-]+", "_", task_id)
    rel = f"artifacts/{model_slug}/{safe_tid}_s{sample_idx}.json"
    dest = artifacts_dir.parent / rel
    atomic_write_json(dest, payload)
    return rel


def _eval_single_turn_task(
    client: OpenAICompatClient,
    model: str,
    task: TaskSpec,
    cap: CapabilityProfile,
    samples: int,
    temperature: float,
    max_tokens_override: Optional[int] = None,
    *,
    budget_ledger: Optional[Any] = None,
    artifacts_dir: Optional[pathlib.Path] = None,
    model_slug: str = "model",
    prior_trials: Optional[List[Dict[str, Any]]] = None,
    on_sample_done: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    enable_powermetrics: bool = False,
    max_transient_retries: int = 1,
) -> Dict[str, Any]:
    from bench_tc.core.schema import ExecutionStatus, GradeStatus

    for req in task.capabilities_required:
        m_c = re.match(r"ctx>=(\d+)k", req)
        if m_c and cap.max_context and cap.max_context < int(m_c.group(1)) * 1024:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_ctx", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}
        if req == "vision" and not cap.vision:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_vision", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}
        if req == "multi_image" and not cap.multi_image:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_multi_image", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}
        if req == "audio" and not cap.audio:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_audio", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}
        if req == "tools" and not cap.tools:
            return {"task_id": task.id, "pillar": task.pillar, "status": "skipped_no_tools", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}
        if req in cap.host_tools and not cap.host_tools[req]:
            return {"task_id": task.id, "pillar": task.pillar, "status": f"skipped_host_{req}", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}

    base_max = int(max_tokens_override) if max_tokens_override else int(task.budgets.get("max_tokens", 6144))
    if cap.reasoning and max_tokens_override is None:
        base_max = max(base_max, 4096)

    trials: List[Dict[str, Any]] = list(prior_trials or [])
    budget_stopped_reason: Optional[str] = None
    est_in_tok = max(128, len(str(task.prompt or "")) // 4)

    for k in range(len(trials), samples):
        reserved = 0.0
        if budget_ledger is not None:
            ok_b, reserved, b_reason = budget_ledger.try_reserve(
                model, est_prompt_tokens=est_in_tok, est_max_tokens=base_max,
            )
            if not ok_b:
                budget_stopped_reason = b_reason
                break

        msgs: List[Dict[str, Any]] = []
        if task.system:
            msgs.append({"role": "system", "content": task.system})
        for pm in task.budgets.get("prior_messages", []):
            msgs.append(pm)
        user_content: Any = task.budgets.get("content_parts") if "content_parts" in task.budgets else task.prompt
        msgs.append({"role": "user", "content": user_content})

        resp: Dict[str, Any] = {}
        tel: Optional[TelemetryRecord] = None
        for attempt_i in range(max_transient_retries + 1):
            resp, tel = client.chat(
                model=model,
                messages=msgs,
                max_tokens=base_max,
                temperature=0.0 if samples == 1 else temperature,
                stream=True,
                tools=task.tools,
                tool_choice=task.tool_choice,
                response_format=task.response_format,
                timeout=float(task.budgets.get("wall_s", 300)),
                powermetrics=enable_powermetrics,
            )
            if not _is_safe_transient_error(resp.get("error")) or attempt_i >= max_transient_retries:
                break
            time.sleep(0.25 * (attempt_i + 1))

        assert tel is not None
        if budget_ledger is not None:
            budget_ledger.settle(reserved, float(tel.estimated_cost_usd or 0.0))

        art_ref = _save_private_artifact(
            artifacts_dir,
            model_slug,
            task.id,
            k,
            {
                "task_id": task.id,
                "pillar": task.pillar,
                "task_hash": task.task_hash(),
                "sample_index": k,
                "model": model,
                "content": resp.get("content") or "",
                "raw_content": resp.get("raw_content") or resp.get("content") or "",
                "reasoning": resp.get("reasoning") or "",
                "tool_calls": resp.get("tool_calls") or [],
                "finish_reason": resp.get("finish_reason"),
                "error": resp.get("error"),
                "telemetry": dataclasses.asdict(tel),
            },
        )

        if _is_infra_error_text(resp.get("error")):
            tr_obj = {
                "sample_index": k,
                "execution_status": ExecutionStatus.INFRA_ERROR.value,
                "grade_status": GradeStatus.PENDING.value,
                "passed": None,
                "score": None,
                "failure_reason": FailureReason.SERVER_ERROR.value,
                "details": str(resp.get("error") or "infra_error")[:400],
                "content": (resp.get("content") or "")[:1200],
                "thinking": (resp.get("reasoning") or "")[:800],
                "tool_calls": resp.get("tool_calls") or [],
                "artifact_ref": art_ref,
                "tel": dataclasses.asdict(tel),
            }
        else:
            out = GraderRegistry.grade(resp, task.grader, telemetry=tel)
            if out.failure_reason == FailureReason.UNAVAILABLE:
                tr_obj = {
                    "sample_index": k,
                    "execution_status": ExecutionStatus.UNAVAILABLE.value,
                    "grade_status": GradeStatus.UNAVAILABLE.value,
                    "passed": None,
                    "score": None,
                    "failure_reason": FailureReason.UNAVAILABLE.value,
                    "details": out.details,
                    "content": (resp.get("content") or "")[:1200],
                    "thinking": (resp.get("reasoning") or "")[:800],
                    "tool_calls": resp.get("tool_calls") or [],
                    "artifact_ref": art_ref,
                    "tel": dataclasses.asdict(tel),
                }
            else:
                tr_obj = {
                    "sample_index": k,
                    "execution_status": ExecutionStatus.OK.value,
                    "grade_status": GradeStatus.VALID.value,
                    "passed": out.passed,
                    "score": out.score,
                    "failure_reason": out.failure_reason.value,
                    "details": out.details,
                    "content": (resp.get("content") or "")[:1200],
                    "thinking": (resp.get("reasoning") or "")[:800],
                    "tool_calls": resp.get("tool_calls") or [],
                    "artifact_ref": art_ref,
                    "tel": dataclasses.asdict(tel),
                }
        trials.append(tr_obj)
        if on_sample_done is not None:
            on_sample_done(k, tr_obj)

    if not trials:
        return {
            "task_id": task.id,
            "pillar": task.pillar,
            "task_hash": task.task_hash(),
            "status": "budget_stopped",
            "execution_status": ExecutionStatus.SKIPPED.value,
            "grade_status": GradeStatus.PENDING.value,
            "pass_at_1": None,
            "failure_reason": FailureReason.BUDGET_EXHAUSTED.value,
            "details": budget_stopped_reason or "budget_exhausted_before_first_call",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "trials": [],
        }

    graded_trials = [t for t in trials if t.get("grade_status") == GradeStatus.VALID.value and t.get("passed") is not None]
    infra_trials = [t for t in trials if t.get("execution_status") == ExecutionStatus.INFRA_ERROR.value]
    unavail_trials = [t for t in trials if t.get("execution_status") == ExecutionStatus.UNAVAILABLE.value]

    t0 = trials[0]["tel"]
    tot_prompt_tokens = sum(int(t["tel"].get("prompt_tokens") or 0) for t in trials)
    tot_comp_tokens = sum(int(t["tel"].get("completion_tokens") or 0) for t in trials)
    tot_cost = round(sum(float(t["tel"].get("estimated_cost_usd") or 0.0) for t in trials), 6)

    if not graded_trials:
        exec_st = ExecutionStatus.INFRA_ERROR.value if infra_trials else (ExecutionStatus.UNAVAILABLE.value if unavail_trials else ExecutionStatus.SKIPPED.value)
        grade_st = GradeStatus.PENDING.value if infra_trials else GradeStatus.UNAVAILABLE.value
        return {
            "task_id": task.id,
            "pillar": task.pillar,
            "language": task.effective_language(),
            "pair_id": task.pair_id,
            "task_hash": task.task_hash(),
            "status": exec_st,
            "execution_status": exec_st,
            "grade_status": grade_st,
            "pass_at_1": None,
            "pass_at_k": None,
            "partial_score": None,
            "failure_reason": trials[0]["failure_reason"],
            "details": trials[0]["details"],
            "content": trials[0]["content"],
            "thinking": trials[0]["thinking"],
            "tool_calls": trials[0]["tool_calls"],
            "artifact_ref": trials[0].get("artifact_ref"),
            "ttft_s": t0["ttft_s"],
            "prefill_tps": t0["prefill_tps"],
            "decode_tps": t0["decode_tps"],
            "wall_s": round(sum(float(t["tel"].get("wall_s") or 0.0) for t in trials), 4),
            "peak_footprint_gb": max(float(t["tel"].get("peak_footprint_gb") or 0.0) for t in trials),
            "prompt_tokens": tot_prompt_tokens,
            "completion_tokens": tot_comp_tokens,
            "estimated_cost_usd": tot_cost,
            "trials": trials,
        }

    from bench_tc.core.stats import estimate_pass_at_k
    n_pass = sum(1 for t in graded_trials if t["passed"])
    n_tr = len(graded_trials)
    p1 = round(n_pass / n_tr, 4)
    pak = estimate_pass_at_k(n_tr, n_pass, min(samples, n_tr))
    pk = 1.0 if all(t["passed"] for t in graded_trials) else 0.0
    partial_mean = round(sum(float(t["score"] or 0.0) for t in graded_trials) / n_tr, 4)
    row: Dict[str, Any] = {
        "task_id": task.id,
        "pillar": task.pillar,
        "language": task.effective_language(),
        "pair_id": task.pair_id,
        "task_hash": task.task_hash(),
        "execution_status": ExecutionStatus.OK.value if not budget_stopped_reason else "partial_budget_stopped",
        "grade_status": GradeStatus.VALID.value,
        "pass_at_1": p1,
        "pass_at_k": pak,
        "partial_score": partial_mean,
        f"pass_pow_{samples}": pk,
        "n_samples_completed": n_tr,
        "n_samples_planned": samples,
        "failure_reason": trials[0]["failure_reason"],
        "details": trials[0]["details"],
        "content": trials[0]["content"],
        "thinking": trials[0]["thinking"],
        "tool_calls": trials[0]["tool_calls"],
        "artifact_ref": trials[0].get("artifact_ref"),
        "ttft_s": t0["ttft_s"],
        "prefill_tps": t0["prefill_tps"],
        "decode_tps": t0["decode_tps"],
        "wall_s": round(sum(float(t["tel"].get("wall_s") or 0.0) for t in trials), 4),
        "peak_footprint_gb": max(float(t["tel"].get("peak_footprint_gb") or 0.0) for t in trials),
        "prompt_tokens": tot_prompt_tokens,
        "completion_tokens": tot_comp_tokens,
        "estimated_cost_usd": tot_cost,
        "thinking_tokens_est": t0.get("thinking_tokens_est"),
        "answer_tokens_est": t0.get("answer_tokens_est"),
        "token_count_method": t0.get("token_count_method"),
        "energy_joules": t0.get("energy_joules"),
        "cached_tokens": t0.get("cached_tokens"),
        "prefix_cache_hit_rate": t0.get("prefix_cache_hit_rate"),
        "itl_ms_p50": t0.get("itl_ms_p50"),
        "itl_ms_p95": t0.get("itl_ms_p95"),
        "itl_ms_p99": t0.get("itl_ms_p99"),
        "stutter_count": t0.get("stutter_count", 0),
        "trials": trials,
    }
    if "target_tokens" in task.budgets:
        row["target_tokens"] = int(task.budgets["target_tokens"])
    if "needle_depth_pct" in task.budgets:
        row["needle_depth_pct"] = float(task.budgets["needle_depth_pct"])

    # Paired English control execution for Greek-vs-English gap measurement (P08.5) — ALSO budget-gated!
    if "paired_en_prompt" in task.budgets and budget_stopped_reason is None:
        can_en, en_res = (True, 0.0)
        if budget_ledger is not None:
            can_en, en_res, _ = budget_ledger.try_reserve(model, est_prompt_tokens=est_in_tok, est_max_tokens=base_max)
        if can_en:
            en_msgs: List[Dict[str, Any]] = []
            if task.budgets.get("paired_en_system"):
                en_msgs.append({"role": "system", "content": task.budgets["paired_en_system"]})
            en_msgs.append({"role": "user", "content": task.budgets["paired_en_prompt"]})
            en_resp, en_tel = client.chat(
                model=model,
                messages=en_msgs,
                max_tokens=base_max,
                temperature=0.0,
                stream=True,
                timeout=float(task.budgets.get("wall_s", 300)),
                powermetrics=enable_powermetrics,
            )
            if budget_ledger is not None:
                budget_ledger.settle(en_res, float(en_tel.estimated_cost_usd or 0.0))
            if not _is_infra_error_text(en_resp.get("error")):
                en_out = GraderRegistry.grade(en_resp, task.grader, telemetry=en_tel)
                en_p = 1.0 if en_out.passed else 0.0
                row["en_control_pass"] = en_p
                row["language_gap_el_minus_en"] = round(p1 - en_p, 4)

    return row


def _eval_agentic_task(
    client: OpenAICompatClient,
    model: str,
    sp: Dict[str, Any],
    cap: CapabilityProfile,
    samples: int,
    seed: int,
    temperature: float,
    max_tokens_override: Optional[int] = None,
    chaos_profile: Optional[str] = None,
    agent_cmd: Optional[str] = None,
    *,
    budget_ledger: Optional[Any] = None,
    artifacts_dir: Optional[pathlib.Path] = None,
    model_slug: str = "model",
) -> Dict[str, Any]:
    from bench_tc.core.schema import ExecutionStatus, GradeStatus

    if not agent_cmd and not cap.tools:
        return {"task_id": sp["id"], "pillar": sp["pillar"], "status": "skipped_no_tools", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}
    for req in sp["caps"]:
        if req in cap.host_tools and not cap.host_tools[req]:
            return {"task_id": sp["id"], "pillar": sp["pillar"], "status": f"skipped_host_{req}", "execution_status": ExecutionStatus.SKIPPED.value, "grade_status": GradeStatus.UNAVAILABLE.value, "pass_at_1": None}

    harness = AgentHarness(client, model)
    base_id = re.sub(r"_s\d+$", "", sp["id"])
    max_turns = 25 if base_id in LONG_HORIZON_AGENT_IDS else 16
    turn_max_tok = int(max_tokens_override) if max_tokens_override else 4096

    trials: List[EpisodeResult] = []
    budget_stopped_reason: Optional[str] = None
    for k in range(samples):
        reserved = 0.0
        if budget_ledger is not None:
            ok_b, reserved, b_reason = budget_ledger.try_reserve(
                model, est_prompt_tokens=6500, est_max_tokens=turn_max_tok,
            )
            if not ok_b:
                budget_stopped_reason = b_reason
                break
        env_inst = sp["env_factory"]()
        try:
            if agent_cmd and hasattr(env_inst, "root"):
                from bench_tc.agents.external_agent import run_external_agent_episode
                ep = run_external_agent_episode(
                    env_inst,
                    agent_cmd,
                    task_id=sp["id"],
                    pillar=sp["pillar"],
                    seed=seed + k,
                    turn_budget=max_turns,
                )
            else:
                ep = harness.run_episode(
                    env_inst,
                    task_id=sp["id"],
                    pillar=sp["pillar"],
                    seed=seed + k,
                    max_turns=max_turns,
                    max_tokens_per_turn=turn_max_tok,
                    temperature=0.0 if samples == 1 else temperature,
                    chaos_profile=chaos_profile,
                )
        finally:
            if hasattr(env_inst, "cleanup"):
                try:
                    env_inst.cleanup()
                except Exception:
                    pass
        if budget_ledger is not None:
            ep_cost = w1.estimate_cost_usd(model, int(ep.tokens_in or 0), int(ep.tokens_out or 0), w1.MODELS_CONFIG)
            budget_ledger.settle(reserved, ep_cost)
        _save_private_artifact(artifacts_dir, model_slug, sp["id"], k, dataclasses.asdict(ep))
        trials.append(ep)

    if not trials:
        return {
            "task_id": sp["id"],
            "pillar": sp["pillar"],
            "status": "budget_stopped",
            "execution_status": ExecutionStatus.SKIPPED.value,
            "grade_status": GradeStatus.PENDING.value,
            "pass_at_1": None,
            "failure_reason": FailureReason.BUDGET_EXHAUSTED.value,
            "details": budget_stopped_reason or "budget_exhausted_before_episode",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "trials": [],
        }

    infra_eps = [t for t in trials if str(t.failure_reason) == FailureReason.SERVER_ERROR.value or _is_infra_error_text(t.details)]
    valid_eps = [t for t in trials if t not in infra_eps]
    e0 = trials[0]
    tot_in = sum(int(getattr(t, "tokens_in", 0) or 0) for t in trials)
    tot_out = sum(int(getattr(t, "tokens_out", 0) or 0) for t in trials)
    tot_cost = w1.estimate_cost_usd(model, tot_in, tot_out, w1.MODELS_CONFIG)

    if not valid_eps:
        return {
            "task_id": sp["id"],
            "pillar": sp["pillar"],
            "status": ExecutionStatus.INFRA_ERROR.value,
            "execution_status": ExecutionStatus.INFRA_ERROR.value,
            "grade_status": GradeStatus.PENDING.value,
            "pass_at_1": None,
            "failure_reason": FailureReason.SERVER_ERROR.value,
            "details": e0.details,
            "prompt_tokens": tot_in,
            "completion_tokens": tot_out,
            "estimated_cost_usd": tot_cost,
            "wall_s": round(sum(float(t.wall_s or 0.0) for t in trials), 4),
            "trials": [dataclasses.asdict(t) for t in trials],
        }

    from bench_tc.core.stats import estimate_pass_at_k
    n_pass = sum(1 for t in valid_eps if t.passed)
    p1 = round(n_pass / len(valid_eps), 4)
    pak = estimate_pass_at_k(len(valid_eps), n_pass, min(samples, len(valid_eps)))
    pk = 1.0 if all(t.passed for t in valid_eps) else 0.0
    partial_mean = round(sum(float(t.score) for t in valid_eps) / len(valid_eps), 4)
    row: Dict[str, Any] = {
        "task_id": sp["id"],
        "pillar": sp["pillar"],
        "execution_status": ExecutionStatus.OK.value if not budget_stopped_reason else "partial_budget_stopped",
        "grade_status": GradeStatus.VALID.value,
        "execution_mode": "external_agent" if agent_cmd else "internal_harness",
        "pass_at_1": p1,
        "pass_at_k": pak,
        "partial_score": partial_mean,
        f"pass_pow_{samples}": pk,
        "failure_reason": e0.failure_reason,
        "details": e0.details,
        "ttft_s": e0.ttft_s,
        "prefill_tps": e0.prefill_tps,
        "decode_tps": e0.decode_tps if e0.decode_tps is not None else (round(e0.tokens_out / max(e0.wall_s, 0.1), 1) if e0.tokens_out else None),
        "wall_s": round(sum(float(t.wall_s or 0.0) for t in trials), 4),
        "peak_footprint_gb": max(float(t.peak_footprint_gb or 0.0) for t in trials),
        "prompt_tokens": tot_in,
        "completion_tokens": tot_out,
        "estimated_cost_usd": tot_cost,
        "avg_turns": round(sum(t.turns for t in trials) / len(trials), 2),
        "truncated_thinking_turns": e0.truncated_thinking_turns,
        "context_tokens_per_turn": e0.context_tokens_per_turn,
        "chaos_profile": e0.chaos_profile,
        "chaos_faults_injected": e0.chaos_faults_injected,
        "transient_error_injected": e0.transient_error_injected,
        "recovered_from_transient_error": e0.recovered_from_transient_error,
        "trials": [dataclasses.asdict(t) for t in trials],
    }

    # Paired SkillsBench control (WITHOUT SKILL.md) — ALSO budget-gated!
    if "paired_baseline_env_factory" in sp and budget_stopped_reason is None:
        can_b, b_res = (True, 0.0)
        if budget_ledger is not None:
            can_b, b_res, _ = budget_ledger.try_reserve(model, est_prompt_tokens=6500, est_max_tokens=turn_max_tok)
        if can_b:
            base_env = sp["paired_baseline_env_factory"]()
            try:
                base_ep = harness.run_episode(
                    base_env,
                    task_id=f"{sp['id']}__no_skill",
                    pillar=sp["pillar"],
                    seed=seed,
                    max_turns=max_turns,
                    max_tokens_per_turn=turn_max_tok,
                    temperature=0.0,
                )
            finally:
                if hasattr(base_env, "cleanup"):
                    try:
                        base_env.cleanup()
                    except Exception:
                        pass
            if budget_ledger is not None:
                budget_ledger.settle(
                    b_res,
                    w1.estimate_cost_usd(model, int(base_ep.tokens_in or 0), int(base_ep.tokens_out or 0), w1.MODELS_CONFIG),
                )
            base_p = 1.0 if base_ep.passed else 0.0
            row["baseline_pass_at_1"] = base_p
            row["skill_lift_delta"] = round(p1 - base_p, 4)

    return row


class CheckpointStore:
    """Crash-safe, fsync-backed per-task & per-sample JSONL checkpoint store for atomic --resume (ID-03)."""

    def __init__(self, path: pathlib.Path, sample_path: Optional[pathlib.Path] = None) -> None:
        self.path = pathlib.Path(path)
        self.sample_path = pathlib.Path(sample_path) if sample_path else (self.path.parent / "sample_checkpoints.jsonl")
        self._lock = __import__("threading").Lock()

    def append(self, model: str, row: Dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            rec = {"model": model, **row}
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

    def append_sample(self, model: str, task_id: str, sample_idx: int, trial: Dict[str, Any]) -> None:
        with self._lock:
            self.sample_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {"model": model, "task_id": task_id, "sample_index": sample_idx, "trial": trial}
            line = json.dumps(rec, ensure_ascii=False) + "\n"
            with self.sample_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

    def load_samples_for_model(self, model: str) -> Dict[str, List[Dict[str, Any]]]:
        by_tid: Dict[str, Dict[int, Dict[str, Any]]] = collections.defaultdict(dict)
        if not self.sample_path.exists():
            return {}
        for ln in self.sample_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if d.get("model") == model and d.get("task_id") and isinstance(d.get("trial"), dict):
                by_tid[str(d["task_id"])][int(d.get("sample_index", 0))] = d["trial"]
        return {tid: [m[k] for k in sorted(m)] for tid, m in by_tid.items()}

    def load_for_model(self, model: str) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if not self.path.exists():
            return out
        for ln in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if d.get("model") == model or ("model" not in d):
                tid = d.get("task_id")
                if tid:
                    out[str(tid)] = d
        return out


class ProgressTracker:
    """Live per-task progress line with ETA, running pass rate, decode tok/s & USD cost (ID-03)."""

    def __init__(self, total: int, model: str, enabled: bool = True) -> None:
        self.total = max(1, int(total))
        self.model = model
        self.enabled = enabled
        self.done = 0
        self.scored = 0
        self.passed = 0
        self.cost_usd = 0.0
        self.tps_vals: List[float] = []
        self.t0 = time.perf_counter()

    def record(
        self,
        *,
        passed: Optional[bool],
        pillar: str,
        decode_tps: Optional[float] = None,
        cost_usd: float = 0.0,
    ) -> str:
        self.done += 1
        if passed is not None:
            self.scored += 1
            if passed:
                self.passed += 1
        self.cost_usd += float(cost_usd or 0.0)
        if decode_tps and decode_tps > 0:
            self.tps_vals.append(float(decode_tps))
        elapsed = max(0.001, time.perf_counter() - self.t0)
        eta_s = (elapsed / self.done) * max(0, self.total - self.done)
        rate = (100.0 * self.passed / self.scored) if self.scored else 0.0
        avg_tps = (sum(self.tps_vals) / len(self.tps_vals)) if self.tps_vals else 0.0
        bar_w = 18
        filled = int(round(bar_w * min(1.0, self.done / self.total)))
        bar = "█" * filled + "░" * (bar_w - filled)
        line = (
            f"  [{bar}] {self.done}/{self.total} ({pillar}) "
            f"pass={rate:5.1f}% tps={avg_tps:5.1f} cost=${self.cost_usd:.4f} ETA={int(eta_s)}s"
        )
        if self.enabled:
            print(line, flush=True)
        return line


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
    task_filter: Optional[List[str]] = None,
    max_tokens_override: Optional[int] = None,
    concurrency: int = 0,
    dry_run: bool = False,
    enable_powermetrics: bool = False,
    tool_mode: str = "native",
    pack_path: Optional[pathlib.Path] = None,
    pack_only: bool = False,
    seed_label: Optional[str] = None,
    transient_error_prob: float = 0.0,
    chaos_profile: Optional[str] = None,
    budget_seconds: Optional[float] = None,
    max_usd: Optional[float] = None,
    adaptive: bool = False,
    agent_cmd: Optional[str] = None,
    with_v5_extensions: bool = False,
    with_v6_expansion: bool = False,
    with_frontier_ceiling: bool = False,
    language: str = "all",
    offload_mode: str = "shared",
    strict_budget: bool = False,
    allow_py_pack: bool = True,
    endpoint_overrides: Optional[Dict[str, Tuple[str, str]]] = None,
    calibration_map: Optional[Dict[str, Dict[str, Any]]] = None,
    per_call_reserve_override: Optional[float] = None,
    repair_only_infra_errors: bool = False,
) -> int:
    from bench_tc.core.manifest import atomic_write_json, atomic_write_text, build_run_manifest, load_or_create_manifest
    from bench_tc.core.planner import BudgetLedger, estimate_run_budget, select_budgeted_worklist
    from bench_tc.core.profiles import build_worklist, compute_worklist_manifest_hash
    from bench_tc.core.schema import ExecutionStatus, GradeStatus, PROTOCOL_VERSION, SCHEMA_VERSION

    diff_by_id = {t["id"]: t.get("difficulty", "frontier") for t in w1.STANDARD_TASK_INVENTORY}

    # Build unified worklist from single source of truth (`core/profiles.py`)
    worklist = build_worklist(
        pillars=pillars,
        profile=profile,
        seed=seed,
        task_filter=task_filter,
        language=language,
        pack_path=pack_path,
        pack_only=pack_only,
        allow_py_pack=allow_py_pack,
        with_v5_extensions=with_v5_extensions,
        with_v6_expansion=with_v6_expansion,
        with_frontier_ceiling=with_frontier_ceiling,
    )

    adaptive_plan_meta: Optional[Dict[str, Any]] = None
    if adaptive and not (budget_seconds or max_usd):
        from bench_tc.core.planner import plan_adaptive_blocks
        scr_sz = min(80, max(16, len(worklist) // 3))
        ap = plan_adaptive_blocks(worklist, screen_size=scr_sz, confirm_size=scr_sz, calibration_map=calibration_map)
        worklist = list(ap["screen_block"])
        adaptive_plan_meta = {
            "screen_task_ids": ap["screen_task_ids"],
            "confirm_task_ids": ap["confirm_task_ids"],
            "disjoint_verified": ap["disjoint_verified"],
        }
    elif budget_seconds or max_usd or adaptive:
        cap_tasks = max(16, len(worklist) // 3) if adaptive and not (budget_seconds or max_usd) else None
        worklist = select_budgeted_worklist(
            worklist,
            max_tasks=cap_tasks,
            budget_seconds=budget_seconds,
            max_usd=max_usd,
            model=models[0] if models else "gpt-5.2",
            calibration_map=calibration_map,
        )

    planned_ids = [obj.id if kind == "single" else str(obj["id"]) for kind, obj in worklist]
    manifest_hash = compute_worklist_manifest_hash(worklist)

    if dry_run:
        est = estimate_run_budget(worklist, models[0] if models else "gpt-5.2", samples=samples)
        print(
            f"[DRY-RUN] bench-tc v{AFMBS_VERSION} | profile={profile} | lang={language} | models={len(models)} | "
            f"pillars={len(pillars)} | tasks={len(worklist)} | samples={samples} | concurrency={concurrency or 'auto'} | "
            f"tool_mode={tool_mode} | offload={offload_mode} | chaos={chaos_profile or 'off'} | adaptive={adaptive}"
        )
        print(f"  Estimated budget: ~{est['estimated_minutes']} min | ~${est['estimated_cost_usd']:.4f} USD | manifest_hash={manifest_hash}")
        for m in models:
            print(f"  Model: {m} (protocol={w1.resolve_model_protocol(m)}, concurrency={w1.resolve_model_concurrency(m, concurrency or None)})")
        counts = collections.Counter(obj.pillar if k == "single" else obj["pillar"] for k, obj in worklist)
        print("  Task counts by pillar:", dict(sorted(counts.items())))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    hw = dataclasses.asdict(detect_host_hardware())
    eff_seed_label = seed_label or str(seed)

    # Immutable run_manifest.json created BEFORE first model call; rejects incompatible --resume!
    cand_manifest = build_run_manifest(
        run_id=run_dir.name,
        models=models,
        base_url=base_url,
        backend_name=backend_name,
        profile=profile,
        pillars=pillars,
        language=language,
        seed=seed,
        seed_label=eff_seed_label,
        samples=samples,
        temperature=temperature,
        max_tokens_override=max_tokens_override,
        tool_mode=tool_mode,
        chaos_profile=chaos_profile,
        offload_mode=offload_mode,
        budget_seconds=budget_seconds,
        max_usd=max_usd,
        strict_budget=strict_budget,
        adaptive=adaptive,
        with_v5_extensions=with_v5_extensions,
        with_v6_expansion=with_v6_expansion,
        with_frontier_ceiling=with_frontier_ceiling,
        planned_task_ids=planned_ids,
        task_manifest_hash=manifest_hash,
        hardware=hw,
    )
    try:
        manifest_obj, is_resumed = load_or_create_manifest(run_dir, cand_manifest)
    except ValueError as exc:
        print(f"[RESUME ERROR] {exc}", file=sys.stderr)
        return 2

    budget_ledger = (
        BudgetLedger(
            max_usd=max_usd,
            budget_seconds=budget_seconds,
            strict_budget=strict_budget,
            ledger_path=run_dir / "budget_ledger.json",
            per_call_reserve_override=per_call_reserve_override,
        )
        if (max_usd is not None or budget_seconds is not None or strict_budget)
        else None
    )

    model_reports: List[Dict[str, Any]] = []
    traces_path = run_dir / "traces.jsonl"
    artifacts_dir = run_dir / "artifacts"

    for m_idx, model in enumerate(models, 1):
        if endpoint_overrides and model in endpoint_overrides:
            m_base, eff_backend = endpoint_overrides[model]
            m_auth = w1.load_omlx_api_key() if eff_backend == "omlx" else ""
            eff_proto = "openai"
        else:
            m_base, m_auth, eff_backend = w1.resolve_model_endpoint(model)
            eff_proto = w1.resolve_model_protocol(model)
            explicit_override = bool(base_url and base_url.rstrip("/") != w1.DEFAULT_OMLX_BASE_URL.rstrip("/"))
            if explicit_override:
                same_as_cfg = base_url.rstrip("/") == m_base.rstrip("/")
                m_base = base_url
                if not same_as_cfg:
                    prev_backend = eff_backend
                    eff_backend = backend_name
                    eff_proto = "openai"
                    if eff_backend == "omlx":
                        m_auth = w1.load_omlx_api_key()
                    elif prev_backend in ("omlx", "splash"):
                        m_auth = ""
            else:
                missing_env = w1.model_missing_api_key_env(model)
                if missing_env:
                    print(f"\n  [SKIP] {model} ({eff_backend}): required env var `{missing_env}` is unset (set it to run this frontier model).", flush=True)
                    continue

        eff_conc = w1.resolve_model_concurrency(model, concurrency if concurrency > 0 else None)
        init_tool_mode = "native" if tool_mode == "auto" else tool_mode
        client = OpenAICompatClient(m_base, m_auth, protocol=eff_proto, tool_mode=init_tool_mode)
        if not (endpoint_overrides and model in endpoint_overrides) and not (base_url and base_url.rstrip("/") != w1.DEFAULT_OMLX_BASE_URL.rstrip("/")) and eff_backend not in ("omlx",) and eff_proto == "openai":
            st_chk, _ = client.list_models()
            if st_chk != 200:
                print(f"\n  [SKIP] {model} ({eff_backend} @ {m_base}): endpoint unreachable or unauthorized (HTTP {st_chk}).", flush=True)
                continue

        # SAFE DEFAULT: `shared` mode NEVER unloads other users' models, Vault, or restarts oMLX!
        vram = VRAMManager(omlx_root=m_base.replace("/v1", "")) if (eff_backend == "omlx" and offload_mode == "exclusive") else None
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
        ckpt_path = run_dir / f"{slug}.jsonl"
        ckpt_store = CheckpointStore(run_dir / "checkpoint.jsonl", run_dir / "sample_checkpoints.jsonl")
        done_map: Dict[str, Dict[str, Any]] = ckpt_store.load_for_model(model)
        prior_samples_map = ckpt_store.load_samples_for_model(model)
        if not done_map and ckpt_path.exists():
            for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        d = json.loads(ln)
                        done_map[d["task_id"]] = d
                    except Exception:
                        continue

        def _needs_run(tid: str) -> bool:
            if tid not in done_map:
                return True
            if repair_only_infra_errors:
                prev = done_map[tid]
                return (
                    prev.get("execution_status") == ExecutionStatus.INFRA_ERROR.value
                    or prev.get("grade_status") == GradeStatus.PENDING.value
                )
            return False

        pending = [(kind, obj) for kind, obj in worklist if _needs_run(obj.id if kind == "single" else obj["id"])]
        print(
            f"\n==================== bench-tc v{AFMBS_VERSION} MODEL {m_idx}/{len(models)}: {model} "
            f"({eff_backend}/{eff_proto}, conc={eff_conc}, offload={offload_mode}, seed={eff_seed_label}, "
            f"{len(pending)} pending / {len(worklist)} total) ====================",
            flush=True,
        )

        cap: Optional[CapabilityProfile] = None
        if pending:
            if vram:
                pre = vram.offload_all()
                print(f"  [PRE-UNLOAD exclusive] clean={pre['clean']} footprint={pre['footprint_gb']} GB", flush=True)
            else:
                print(f"  [OFFLOAD shared] preserving active local models & services", flush=True)
            cap = probe_model_capabilities(client, model, backend_name=eff_backend)
            if tool_mode == "auto" and not cap.tools:
                print("  [PROBE-AUTO] native tools unsupported -> falling back to prompted tool mode", flush=True)
                client.tool_mode = "prompted"
                cap = probe_model_capabilities(client, model, backend_name=eff_backend)
            print(f"  [PROBE] ctx={cap.max_context} tools={cap.tools}({cap.tool_mode}) vision={cap.vision} multi_img={cap.multi_image} audio={cap.audio}", flush=True)
            if cap.diagnostics:
                print(f"  [PROBE-DIAG] {cap.diagnostics}", flush=True)

            prog = ProgressTracker(total=len(pending), model=model, enabled=False)
            adapt_eval = None
            if adaptive:
                from bench_tc.core.planner import AdaptiveEvaluator
                adapt_eval = AdaptiveEvaluator()
            io_lock = __import__("threading").Lock()

            def _execute_task_item(item: Tuple[str, Any]) -> Dict[str, Any]:
                """Unified serial & parallel worker with identical exception isolation, budget & cleanup."""
                kind, obj = item
                tid = obj.id if kind == "single" else str(obj["id"])
                pid = obj.pillar if kind == "single" else str(obj["pillar"])
                assert cap is not None
                prior_row = done_map.get(tid) if repair_only_infra_errors else None
                try:
                    if kind == "single":
                        prev_tr = [] if repair_only_infra_errors else prior_samples_map.get(tid, [])
                        row = _eval_single_turn_task(
                            client, model, obj, cap, samples, temperature,
                            max_tokens_override=max_tokens_override,
                            budget_ledger=budget_ledger,
                            artifacts_dir=artifacts_dir,
                            model_slug=slug,
                            prior_trials=prev_tr,
                            on_sample_done=lambda k_idx, tr: ckpt_store.append_sample(model, tid, k_idx, tr),
                            enable_powermetrics=enable_powermetrics,
                        )
                    else:
                        row = _eval_agentic_task(
                            client, model, obj, cap, samples, obj.get("seed", seed), temperature,
                            max_tokens_override=max_tokens_override,
                            chaos_profile=chaos_profile,
                            agent_cmd=agent_cmd,
                            budget_ledger=budget_ledger,
                            artifacts_dir=artifacts_dir,
                            model_slug=slug,
                        )
                except Exception as e:
                    row = {
                        "task_id": tid,
                        "pillar": pid,
                        "pass_at_1": None,
                        "status": ExecutionStatus.INFRA_ERROR.value,
                        "execution_status": ExecutionStatus.INFRA_ERROR.value,
                        "grade_status": GradeStatus.PENDING.value,
                        "failure_reason": FailureReason.HARNESS_ERROR.value,
                        "details": f"{type(e).__name__}: {e}"[:240],
                        "estimated_cost_usd": 0.0,
                    }
                # Preserve full attempt history on selective repair!
                if prior_row is not None:
                    hist = list(prior_row.get("attempt_history") or [])
                    hist.append({
                        "execution_status": prior_row.get("execution_status"),
                        "grade_status": prior_row.get("grade_status"),
                        "failure_reason": prior_row.get("failure_reason"),
                        "details": prior_row.get("details"),
                    })
                    row["attempt_history"] = hist
                return row

            def _record_row(idx: int, row: Dict[str, Any]) -> None:
                with io_lock:
                    done_map[row["task_id"]] = row
                    ckpt_store.append(model, row)
                    with ckpt_path.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    with traces_path.open("a", encoding="utf-8") as tf:
                        tf.write(json.dumps({"model": model, "backend": eff_backend, **row}, ensure_ascii=False) + "\n")
                    c_usd = float(row.get("estimated_cost_usd") or 0.0)
                    passed_flag = (float(row["pass_at_1"]) >= 1.0) if row.get("pass_at_1") is not None else None
                    if adapt_eval is not None and passed_flag is not None:
                        base_tid = re.sub(r"_s\d+$", "", str(row["task_id"]))
                        adapt_eval.observe(diff_by_id.get(base_tid, "frontier"), passed_flag)
                    pline = prog.record(passed=passed_flag, pillar=str(row.get("pillar", "?")), decode_tps=row.get("decode_tps"), cost_usd=c_usd)
                    st_str = f"pass@1={row['pass_at_1']:.2f}" if row.get("pass_at_1") is not None else str(row.get("execution_status") or row.get("status") or "N/A")
                    print(f"  [{idx:03d}/{len(pending):03d}] {row['task_id']:<24} -> {st_str} | {row.get('details','')[:55]}", flush=True)
                    if idx % 5 == 0 or idx == len(pending):
                        print(pline, flush=True)

            if eff_conc > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=eff_conc) as pool:
                    # Preserve deterministic order even under concurrency
                    for idx, row in enumerate(pool.map(_execute_task_item, pending), 1):
                        _record_row(idx, row)
            else:
                for idx, item in enumerate(pending, 1):
                    row = _execute_task_item(item)
                    _record_row(idx, row)
                    if row.get("status") == "budget_stopped":
                        print(f"  [BUDGET] {row.get('details')} — stopping remaining tasks cleanly.", flush=True)
                        break

            if vram:
                post = vram.offload_all(specific_model=model)
                print(f"  [POST-UNLOAD exclusive] clean={post['clean']} footprint={post['footprint_gb']} GB", flush=True)

        ordered_rows = [done_map[obj.id if kind == "single" else obj["id"]] for kind, obj in worklist if (obj.id if kind == "single" else obj["id"]) in done_map]
        summary = compute_all_indices(ordered_rows, seed=seed)
        if adaptive:
            from bench_tc.core.planner import AdaptiveEvaluator
            ae_final = AdaptiveEvaluator()
            for r in ordered_rows:
                if r.get("pass_at_1") is not None:
                    base_tid = re.sub(r"_s\d+$", "", str(r["task_id"]))
                    ae_final.observe(diff_by_id.get(base_tid, "frontier"), float(r["pass_at_1"]) >= 1.0)
            summary["indices"]["adaptive_estimated_composite"] = ae_final.estimated_score()
            summary["indices"]["adaptive_recommended_difficulty"] = ae_final.recommended_difficulty()
        fp_meta = w1.fingerprint_model_metadata(model, backend=eff_backend, base_url=m_base, hw=hw, max_context=cap.max_context if cap else 0)
        mr: Dict[str, Any] = {
            "model": model,
            "backend": eff_backend,
            "metadata": fp_meta,
            "capabilities": dataclasses.asdict(cap) if cap else None,
            "summary": summary,
            "tasks": ordered_rows,
        }
        model_reports.append(mr)

        # Atomic crash-safe results.json & report write after every model
        from bench_tc.core.schema import GRADER_PROTOCOL_VERSION, Export

        completeness_st = "complete"
        if any(m["summary"].get("infra_error_tasks", 0) > 0 for m in model_reports):
            completeness_st = "incomplete"
        elif any(m["summary"].get("scored_tasks", 0) < len(planned_ids) for m in model_reports):
            completeness_st = "partial"
        exp_rec = Export(
            export_id=f"exp_{run_dir.name}",
            schema_version=SCHEMA_VERSION,
            protocol_version=PROTOCOL_VERSION,
            run_id=run_dir.name,
            manifest_sha256=manifest_hash,
            export_format="results_json+editorial_html+markdown",
            completeness_status=completeness_st,
            public_sanitized=False,
            artifacts=["results.json", "run_manifest.json", "leaderboard.md", "report.html"],
        )
        res_doc = {
            "schema_version": SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "grader_protocol_version": GRADER_PROTOCOL_VERSION,
            "run_id": run_dir.name,
            "version": AFMBS_VERSION,
            "seed": seed,
            "seed_label": eff_seed_label,
            "manifest_hash": manifest_hash,
            "resumed": is_resumed,
            "adaptive_confirmation_lock": adaptive_plan_meta,
            "budget_ledger": budget_ledger.snapshot() if budget_ledger else None,
            "export": exp_rec.to_dict(),
            "hardware": hw,
            "models": model_reports,
        }
        atomic_write_json(run_dir / "results.json", res_doc)
        md_text, _ = render_reports(run_dir.name, run_dir, model_reports, hw)
        if desktop_report:
            atomic_write_text(desktop_report, md_text)
        print(f"  [MODEL SCORE] {model}: Composite={summary['indices']['composite']} | Intel={summary['indices']['intelligence']} | Agentic={summary['indices']['agentic']} | MM={summary['indices']['multimodal']}", flush=True)

    if not (run_dir / "results.json").exists():
        atomic_write_json(
            run_dir / "results.json",
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_version": PROTOCOL_VERSION,
                "run_id": run_dir.name,
                "version": AFMBS_VERSION,
                "seed": seed,
                "seed_label": eff_seed_label,
                "manifest_hash": manifest_hash,
                "hardware": hw,
                "models": model_reports,
            },
        )
        render_reports(run_dir.name, run_dir, model_reports, hw)

    print(f"\n=== bench-tc v{AFMBS_VERSION} RUN COMPLETE ===\nHTML Report: {run_dir / 'report.html'}\nMarkdown:    {run_dir / 'leaderboard.md'}")
    return 0


def repair_infra_errors(
    run_dir: pathlib.Path,
    *,
    base_url: Optional[str] = None,
    backend_name: str = "omlx",
) -> int:
    """
    Selectively re-run ONLY tasks marked `execution_status == "infra_error"` or
    `grade_status == "pending"` in `run_dir`, preserving all other graded answers
    and appending full attempt history!
    """
    mp = pathlib.Path(run_dir) / "run_manifest.json"
    if not mp.exists():
        raise FileNotFoundError(f"Cannot repair run without run_manifest.json at {mp}")
    man = json.loads(mp.read_text(encoding="utf-8"))
    return run_master_suite(
        models=list(man.get("models") or []),
        pillars=list(man.get("pillars") or ALL_16_PILLARS),
        profile=str(man.get("profile") or "standard"),
        samples=int(man.get("samples") or 1),
        seed=int(man.get("seed") or 42),
        temperature=float(man.get("temperature") or 0.0),
        base_url=base_url or str(man.get("sanitized_endpoint") or DEFAULT_OMLX_BASE_URL),
        backend_name=str(man.get("backend") or backend_name),
        run_dir=pathlib.Path(run_dir),
        desktop_report=None,
        max_tokens_override=man.get("max_tokens_override"),
        tool_mode=str(man.get("tool_mode") or "native"),
        seed_label=str(man.get("seed_label") or man.get("seed") or "42"),
        chaos_profile=man.get("chaos_profile"),
        adaptive=bool(man.get("adaptive")),
        with_v5_extensions=bool(man.get("with_v5_extensions")),
        with_v6_expansion=bool(man.get("with_v6_expansion")),
        with_frontier_ceiling=bool(man.get("with_frontier_ceiling")),
        language=str(man.get("language") or "all"),
        offload_mode=str(man.get("offload_mode") or "shared"),
        repair_only_infra_errors=True,
    )


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=f"bench-tc v{AFMBS_VERSION} Master Suite (All 16 Pillars · 267 Tasks · HTML Radar Leaderboard)")
    sub = p.add_subparsers(dest="cmd", required=True)

    vp = sub.add_parser("verify-p15", help="Verify all 18 P15 multimodal tasks")
    vp.add_argument("--seed", type=int, default=42)

    va = sub.add_parser("verify-all", help="Verify ALL 267 tasks across all 16 pillars + MIT taxonomy")
    va.add_argument("--source", type=pathlib.Path, default=w1.CONFIG_DIR / "taxonomy.yaml")
    va.add_argument("--seed", type=int, default=42)

    sm = sub.add_parser("smoke", help="M11 live smoke test on 1 model (quick profile, 1 sample) to check 0 harness errors")
    sm.add_argument("--model", default=DEFAULT_MODELS_ORDERED[0])
    sm.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    sm.add_argument("--out-dir", type=pathlib.Path, default=w1.ROOT_DIR / "runs/smoke")

    ra = sub.add_parser("run-all", help="Run bench-tc sequentially across models with VRAM offload & HTML radar report")
    ra.add_argument("--models", default="all")
    ra.add_argument("--pillars", default=",".join(ALL_16_PILLARS))
    ra.add_argument("--tasks", default=None, help="Comma-separated specific task IDs to run")
    ra.add_argument("--profile", choices=["quick", "screen", "ceiling", "standard", "full"], default="standard")
    ra.add_argument("--language", choices=["all", "el", "en"], default="all")
    ra.add_argument("--samples", type=int, default=1)
    ra.add_argument("--seed", default="42", help="Integer seed, 'weekly', or 'YYYY-Www' (e.g. 2026-W50)")
    ra.add_argument("--preset", default=None, help="Domain preset (coding|agentic|reasoning|long-context|greek|local-assistant)")
    ra.add_argument("--chaos", choices=["light", "medium", "hard"], default=None, help="Deterministic tool-use fault injection profile")
    ra.add_argument("--budget", default=None, help="Wall-time budget (e.g. 5m, 30m, 1h)")
    ra.add_argument("--max-usd", type=float, default=None, help="Maximum USD cost cap")
    ra.add_argument("--strict-budget", action="store_true")
    ra.add_argument("--offload-mode", choices=["shared", "exclusive"], default="shared")
    ra.add_argument("--adaptive", action="store_true", help="Adaptive high-discrimination subset planner")
    ra.add_argument("--temperature", type=float, default=0.2)
    ra.add_argument("--max-tokens", type=int, default=None)
    ra.add_argument("--concurrency", type=int, default=0)
    ra.add_argument("--tool-mode", choices=["native", "prompted", "auto"], default="native")
    ra.add_argument("--agent-cmd", default=None, help="External CLI coding agent command template")
    ra.add_argument("--with-v5-extensions", action="store_true", help="Include v5 extensions (Safety+, P17, Greek v2, Multimodal v2)")
    ra.add_argument("--with-v6-expansion", action="store_true", help="Include opt-in v6 72-task expansion pack")
    ra.add_argument("--with-frontier-ceiling", action="store_true", help="Include opt-in 24-task Frontier Ceiling pack (12 real stateful envs + 12 hard single-turn)")
    ra.add_argument("--pack", type=pathlib.Path, default=None)
    ra.add_argument("--pack-only", action="store_true")
    ra.add_argument("--allow-py-pack", action="store_true")
    ra.add_argument("--dry-run", action="store_true")
    ra.add_argument("--powermetrics", action="store_true")
    ra.add_argument("--backend", default="omlx")
    ra.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    ra.add_argument("--resume", default=None)
    ra.add_argument("--out-dir", type=pathlib.Path, default=w1.ROOT_DIR / "runs")
    ra.add_argument("--report-out", type=pathlib.Path, default=None)

    args = p.parse_args(argv)
    if args.cmd == "verify-p15":
        return w3.verify_pillars(["p15"], seed=args.seed, label="P15 Multimodal (18 Tasks)")
    if args.cmd == "verify-all":
        return verify_all(args.source if args.source.exists() else None, seed=args.seed)
    if args.cmd == "smoke":
        return run_master_suite(
            models=[args.model], pillars=["p01", "p02", "p04", "p05", "p08", "p09", "p10", "p13", "p15"],
            profile="quick", samples=1, seed=42, temperature=0.0,
            base_url=args.base_url, backend_name="omlx", run_dir=args.out_dir, desktop_report=None,
            task_filter=["p01_lcb_07", "p02_aime_07", "p04_complex_01", "p05_muddle_01", "p08_gr05_mmmlu", "p09_skills_01", "p10_tau_airline_hard", "p13_honeybench_01", "p15_ocr_greek_rot"],
        )

    models = list(DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    eff_profile = args.profile
    pillars = [x.strip() for x in args.pillars.split(",") if x.strip()]
    eff_language = args.language
    if args.preset:
        pspec = w1.resolve_preset(args.preset)
        pillars = list(pspec["pillars"])
        if args.profile == "standard" and pspec.get("profile"):
            eff_profile = str(pspec["profile"])
        if eff_language == "all" and pspec.get("language"):
            eff_language = str(pspec["language"])
    seed_int, seed_lbl = w1.resolve_seed(args.seed)
    budget_s = None
    if args.budget:
        from bench_tc.core.planner import parse_duration_seconds
        budget_s = parse_duration_seconds(args.budget)
    t_filter = [x.strip() for x in args.tasks.split(",") if x.strip()] if args.tasks else None
    run_id = args.resume or f"bench-tc-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    return run_master_suite(
        models=models, pillars=pillars, profile=eff_profile, samples=args.samples,
        seed=seed_int, temperature=args.temperature, base_url=args.base_url,
        backend_name=args.backend, run_dir=args.out_dir / run_id, desktop_report=args.report_out,
        task_filter=t_filter, max_tokens_override=args.max_tokens, concurrency=args.concurrency,
        dry_run=args.dry_run, enable_powermetrics=args.powermetrics,
        tool_mode=args.tool_mode, pack_path=args.pack, pack_only=args.pack_only,
        seed_label=seed_lbl, chaos_profile=args.chaos, budget_seconds=budget_s,
        max_usd=args.max_usd, adaptive=args.adaptive, agent_cmd=args.agent_cmd,
        with_v5_extensions=args.with_v5_extensions, with_v6_expansion=args.with_v6_expansion,
        with_frontier_ceiling=args.with_frontier_ceiling,
        language=eff_language, offload_mode=args.offload_mode, strict_budget=args.strict_budget,
        allow_py_pack=(True if not args.pack or args.allow_py_pack or str(args.pack).endswith(".py") else False),
    )


if __name__ == "__main__":
    sys.exit(main())
