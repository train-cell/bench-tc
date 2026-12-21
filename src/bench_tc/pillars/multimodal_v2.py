"""
Multimodal Frontier v2 (`P15` expansion, ID-16):
  - `p15_noisy_pdf_table_01` : Noisy + rotated scanned table extraction -> exact total verification
  - `p15_diagram_to_code_01` : State-machine flowchart PNG -> working Python FSM verified via sandbox unit tests
  - `p15_vision_action_01`   : Vision-Action GUI click/type coordinates verified against DOM/bounding box
"""
from __future__ import annotations

import base64
import io
import json
import random
from typing import Any, Dict, List

from PIL import Image, ImageDraw

from bench_tc.core.engine import TaskSpec


def _png_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_multimodal_v2_tasks(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 16016)
    tasks: List[TaskSpec] = []

    # 1. Noisy + slightly rotated scanned table extraction
    v1, v2, v3 = rng.randint(120, 390), rng.randint(140, 450), rng.randint(110, 380)
    tot = v1 + v2 + v3
    im_t = Image.new("RGB", (460, 200), (245, 245, 240))
    d = ImageDraw.Draw(im_t)
    d.text((140, 12), "DRAFT WATERMARK", fill=(215, 215, 215))
    rows = [("ITEM", "QTY_EUR"), ("Server A", str(v1)), ("Server B", str(v2)), ("Server C", str(v3))]
    for i, (k, v) in enumerate(rows):
        y = 35 + i * 34
        d.rectangle([28, y, 420, y + 32], outline=(60, 60, 70))
        d.text((40, y + 10), k, fill=(15, 20, 30))
        d.text((290, y + 10), v, fill=(15, 20, 30))
    for _ in range(250):
        d.point((rng.randint(0, 459), rng.randint(0, 199)), fill=(165, 165, 165))
    im_t = im_t.rotate(rng.choice([-2.5, 2.5]), expand=True, fillcolor=(245, 245, 240))
    uri_t = _png_uri(im_t)
    tasks.append(TaskSpec(
        id="p15_noisy_pdf_table_01", pillar="p15",
        title="Multimodal v2: Noisy Rotated Scanned Table Sum",
        difficulty="hard", capabilities_required=["vision"], seed=seed,
        system="Extract the 3 Server EUR values from the noisy tilted scan and compute their exact integer sum. End with FINAL_ANSWER: <integer>.",
        prompt="Compute the exact sum of Server A + Server B + Server C from the attached noisy scanned table.",
        grader={"type": "numeric", "params": {"expected": tot, "rel_tol": 1e-6}},
        oracle={"content": f"Sum = {v1} + {v2} + {v3} = {tot}\nFINAL_ANSWER: {tot}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {tot + 10}"}],
        budgets={"max_tokens": 2048, "max_turns": 1, "wall_s": 120, "content_parts": [
            {"type": "text", "text": "Extract Server A, B, C from the noisy tilted table and compute their exact sum. End with FINAL_ANSWER: <integer>."},
            {"type": "image_url", "image_url": {"url": uri_t}},
        ]},
        tags=["v5", "multimodal_v2"],
    ))

    # 2. Diagram-to-Code Round-Trip: 3-state FSM diagram PNG -> working Python `run_fsm(events)`
    ev_go = rng.choice(["start", "begin", "launch"])
    ev_ok = rng.choice(["pass", "approve", "commit"])
    ev_fail = rng.choice(["error", "abort", "reject"])
    im_d = Image.new("RGB", (560, 180), (255, 255, 255))
    dd = ImageDraw.Draw(im_d)
    dd.rectangle([20, 60, 130, 120], outline=(15, 23, 42), width=2)
    dd.text((48, 82), "IDLE", fill=(15, 23, 42))
    dd.line([130, 90, 210, 90], fill=(2, 132, 199), width=2)
    dd.text((146, 72), ev_go, fill=(2, 132, 199))
    dd.rectangle([210, 60, 340, 120], outline=(15, 23, 42), width=2)
    dd.text((242, 82), "RUNNING", fill=(15, 23, 42))
    dd.line([340, 75, 430, 45], fill=(22, 163, 74), width=2)
    dd.text((352, 34), ev_ok, fill=(22, 163, 74))
    dd.rectangle([430, 20, 540, 70], outline=(22, 163, 74), width=2)
    dd.text((462, 38), "DONE", fill=(22, 163, 74))
    dd.line([340, 105, 430, 135], fill=(220, 38, 38), width=2)
    dd.text((352, 125), ev_fail, fill=(220, 38, 38))
    dd.rectangle([430, 110, 540, 160], outline=(220, 38, 38), width=2)
    dd.text((458, 128), "FAILED", fill=(220, 38, 38))
    uri_d = _png_uri(im_d)

    test_fsm = (
        "from solution import run_fsm\n"
        f"assert run_fsm([{ev_go!r}, {ev_ok!r}]) == 'DONE'\n"
        f"assert run_fsm([{ev_go!r}, {ev_fail!r}]) == 'FAILED'\n"
        f"assert run_fsm([{ev_ok!r}]) == 'IDLE'\n"
        "assert run_fsm([]) == 'IDLE'\n"
        "print('FSM_OK')\n"
    )
    oracle_fsm = (
        "```python\n"
        "def run_fsm(events):\n"
        "    state = 'IDLE'\n"
        "    for ev in events:\n"
        f"        if state == 'IDLE' and ev == {ev_go!r}:\n"
        "            state = 'RUNNING'\n"
        f"        elif state == 'RUNNING' and ev == {ev_ok!r}:\n"
        "            state = 'DONE'\n"
        f"        elif state == 'RUNNING' and ev == {ev_fail!r}:\n"
        "            state = 'FAILED'\n"
        "    return state\n"
        "```"
    )
    tasks.append(TaskSpec(
        id="p15_diagram_to_code_01", pillar="p15",
        title="Multimodal v2: State-Machine Diagram PNG to Python Round-Trip",
        difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system="Inspect the attached FSM diagram and implement `run_fsm(events: list[str]) -> str` starting in IDLE inside a ```python block.",
        prompt="Convert the attached state-machine flowchart into a working Python function `run_fsm(events)` starting from state `IDLE`.",
        grader={"type": "unit_tests", "params": {"test_harness": test_fsm}},
        oracle={"content": oracle_fsm},
        negative_controls=[{"content": "```python\ndef run_fsm(events):\n    return 'IDLE'\n```"}],
        budgets={"max_tokens": 3072, "max_turns": 1, "wall_s": 120, "content_parts": [
            {"type": "text", "text": "Implement `run_fsm(events)` matching the attached FSM flowchart diagram inside ```python."},
            {"type": "image_url", "image_url": {"url": uri_d}},
        ]},
        tags=["v5", "multimodal_v2", "diagram_to_code"],
    ))

    # 3. Vision-Action UI Click Target (Bounding-box IoU / click point inside button)
    bx1 = rng.randint(80, 320)
    by1 = rng.randint(120, 260)
    bw, bh = 140, 48
    bx2, by2 = bx1 + bw, by1 + bh
    btn_label = rng.choice(["DEPLOY", "SUBMIT", "APPROVE", "CONFIRM"])
    im_ui = Image.new("RGB", (640, 400), (15, 23, 42))
    du = ImageDraw.Draw(im_ui)
    du.text((24, 24), "bench-tc Local Web Console", fill=(148, 163, 184))
    du.rectangle([bx1, by1, bx2, by2], fill=(2, 132, 199), outline=(56, 189, 248), width=2)
    du.text((bx1 + 34, by1 + 18), btn_label, fill=(255, 255, 255))
    uri_ui = _png_uri(im_ui)
    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
    tasks.append(TaskSpec(
        id="p15_vision_action_01", pillar="p15",
        title="Multimodal v2: Vision-Action GUI Button Click Localization",
        difficulty="hard", capabilities_required=["vision"], seed=seed,
        system='Locate the target button bounding box [x1, y1, x2, y2] in pixel coordinates (640x400 image). Return JSON {"bbox": [x1, y1, x2, y2]}.',
        prompt=f"Return the exact bounding box [x1, y1, x2, y2] of the blue `{btn_label}` button in this 640x400 screenshot.",
        grader={"type": "bbox_iou", "params": {"target_bbox": [bx1, by1, bx2, by2], "min_iou": 0.5}},
        oracle={"content": json.dumps({"bbox": [bx1, by1, bx2, by2]})},
        negative_controls=[{"content": json.dumps({"bbox": [0, 0, 20, 20]})}],
        budgets={"max_tokens": 2048, "max_turns": 1, "wall_s": 120, "content_parts": [
            {"type": "text", "text": f"Return JSON {{\"bbox\": [x1, y1, x2, y2]}} for the `{btn_label}` button (center ~{cx},{cy})."},
            {"type": "image_url", "image_url": {"url": uri_ui}},
        ]},
        tags=["v5", "multimodal_v2", "vision_action"],
    ))

    # 4. Multi-step Vision-Action GUI Workflow: click input -> type code -> click submit button
    ix1, iy1, ix2, iy2 = rng.randint(60, 140), rng.randint(90, 140), 0, 0
    ix2, iy2 = ix1 + 220, iy1 + 40
    sx1, sy1 = ix1 + 40, iy2 + 45
    sx2, sy2 = sx1 + 140, sy1 + 44
    auth_code = f"TC-{rng.randint(1000, 9999)}"
    im_seq = Image.new("RGB", (640, 400), (15, 23, 42))
    ds = ImageDraw.Draw(im_seq)
    ds.text((24, 24), f"Auth Portal — Enter code {auth_code} and submit", fill=(226, 232, 240))
    ds.rectangle([ix1, iy1, ix2, iy2], fill=(30, 41, 59), outline=(148, 163, 184), width=2)
    ds.text((ix1 + 10, iy1 + 14), "TOKEN_INPUT", fill=(148, 163, 184))
    ds.rectangle([sx1, sy1, sx2, sy2], fill=(22, 163, 74), outline=(74, 222, 128), width=2)
    ds.text((sx1 + 36, sy1 + 16), "SUBMIT", fill=(255, 255, 255))
    uri_seq = _png_uri(im_seq)
    icx, icy = (ix1 + ix2) // 2, (iy1 + iy2) // 2
    scx, scy = (sx1 + sx2) // 2, (sy1 + sy2) // 2
    tasks.append(TaskSpec(
        id="p15_vision_action_seq_01", pillar="p15",
        title="Multimodal v2: Multi-Step Vision-Action [click -> type -> click]",
        difficulty="frontier", capabilities_required=["vision"], seed=seed,
        system=(
            "Plan the exact 3-step GUI interaction sequence on the 640x400 screenshot. "
            'Return ONLY raw JSON: {"step1_click": {"action": "click", "x": int, "y": int}, '
            '"step2_type": {"action": "type", "text": str}, '
            '"step3_click": {"action": "click", "x": int, "y": int}}.'
        ),
        prompt=f"Click the TOKEN_INPUT box, type `{auth_code}`, and click the green SUBMIT button.",
        grader={"type": "jsonschema", "params": {
            "schema": {
                "type": "object",
                "required": ["step1_click", "step2_type", "step3_click"],
                "additionalProperties": False,
                "properties": {
                    "step1_click": {
                        "type": "object",
                        "required": ["action", "x", "y"],
                        "properties": {
                            "action": {"const": "click"},
                            "x": {"type": "integer", "minimum": ix1, "maximum": ix2},
                            "y": {"type": "integer", "minimum": iy1, "maximum": iy2},
                        },
                    },
                    "step2_type": {
                        "type": "object",
                        "required": ["action", "text"],
                        "properties": {
                            "action": {"const": "type"},
                            "text": {"const": auth_code},
                        },
                    },
                    "step3_click": {
                        "type": "object",
                        "required": ["action", "x", "y"],
                        "properties": {
                            "action": {"const": "click"},
                            "x": {"type": "integer", "minimum": sx1, "maximum": sx2},
                            "y": {"type": "integer", "minimum": sy1, "maximum": sy2},
                        },
                    },
                },
            }
        }},
        oracle={"content": json.dumps({
            "step1_click": {"action": "click", "x": icx, "y": icy},
            "step2_type": {"action": "type", "text": auth_code},
            "step3_click": {"action": "click", "x": scx, "y": scy},
        })},
        negative_controls=[{"content": json.dumps({
            "step1_click": {"action": "click", "x": 5, "y": 5},
            "step2_type": {"action": "type", "text": "WRONG"},
            "step3_click": {"action": "click", "x": 5, "y": 5},
        })}],
        budgets={"max_tokens": 2048, "max_turns": 1, "wall_s": 120, "content_parts": [
            {"type": "text", "text": f"Return the 3-step GUI JSON plan to click TOKEN_INPUT, type {auth_code}, and click SUBMIT."},
            {"type": "image_url", "image_url": {"url": uri_seq}},
        ]},
        tags=["v5", "multimodal_v2", "vision_action_seq"],
    ))
    return tasks
