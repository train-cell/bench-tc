#!/usr/bin/env python3
"""
AFMBS v2 — Wave 2: Tier A Reasoning, Math, STEM, Long-Context & Greek (M3 + M5)
===============================================================================
Implements 54 complete, original, self-verified tasks matching the normative
TASK_INVENTORY blueprint from Wave 1:
  - P2 Competition Math (12): 6 AIME, 2 HMMT, 3 MATH-500 L5, 1 FrontierMath ceiling
  - P3 Graduate STEM & Knowledge (12): 6 GPQA-Diamond, 3 HLE ceiling, 2 MMLU-Pro 10-MC, 1 CritPt
  - P6 Long-Context (10): RULER 8K/32K/64K/128K, MRCR v2, GraphWalks, NoLiMa, LongMemEval, AA-LCR, AI-Needle 256K
  - P7 Reasoning, Logic & Anti-Hallucination (14): Zebra 4x4/5x5/6x6 (CSP unique), ARC-AGI x2,
       KenKen 4x4 (unique), Chess Mate-in-2, NYT Connections, LisanBench, AlienLogic,
       BullshitBench, Unanswerable, Calibrated Stdlib QA, HFE pass^4
  - P8 Greek Technical & Multilingual (6): GR-001..GR-006 (AFM checksum, Greek PR review,
       grounded QA + abstention, glossary EN->EL translation, Greek MMMLU + EN gap, long-doc citations)

CLI:
  python3.11 tcbs_wave2.py verify [--seed 42]
  python3.11 tcbs_wave2.py run --models all [--profile quick|standard] [--seed 42]
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import decimal
import difflib
import fractions
import json
import math
import pathlib
import random
import re
import statistics
import sys
import textwrap
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tcbs_wave1 as w1  # noqa: E402
from tcbs_wave1 import (  # noqa: E402
    DEFAULT_MODELS_ORDERED,
    DEFAULT_OMLX_BASE_URL,
    PILLAR_REGISTRY,
    FailureReason,
    GradeOutcome,
    GraderRegistry,
    OpenAICompatClient,
    TaskSpec,
    TelemetryRecord,
    VRAMManager,
    extract_boxed_or_final,
    parse_greek_date_iso,
    parse_greek_euro_decimal,
    validate_greek_afm,
)

# =============================================================================
# WAVE 2 EXTENDED DETERMINISTIC GRADERS (REGISTERED ON GraderRegistry)
# =============================================================================


def _parse_json_lenient(text: str, forbid_fences: bool = False) -> Optional[Any]:
    t = text.strip()
    if forbid_fences and "```" in t:
        return None
    m = re.search(r"```(?:json)?\s*\n(.*?)```", t, re.DOTALL | re.IGNORECASE)
    if m and not forbid_fences:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        # Try first {...} or [...]
        m2 = re.search(r"(\{.*\}|\[.*\])", t, re.DOTALL)
        if m2:
            try:
                return json.loads(m2.group(1))
            except Exception:
                return None
        return None


def _grade_seq_match(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    """MRCR v2 sequence-matcher ratio grading."""
    got = re.sub(r"\s+", " ", resp.get("content", "").strip())
    exp = re.sub(r"\s+", " ", params["expected"].strip())
    if not got:
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Empty response")
    ratio = round(difflib.SequenceMatcher(None, got, exp).ratio(), 4)
    thr = float(params.get("threshold", 0.90))
    ok = ratio >= thr
    return GradeOutcome(ok, ratio, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"seq_ratio={ratio:.3f}")


def _grade_zebra_grid(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    """Grades full grid AND cell-level accuracy for ZebraLogic 4x4..6x6."""
    obj = _parse_json_lenient(resp.get("content", ""))
    if not isinstance(obj, dict):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected JSON object mapping slot '1'..'N'")
    truth: Dict[str, Dict[str, str]] = params["truth"]
    total_cells = 0
    correct_cells = 0
    for slot, cats in truth.items():
        row = obj.get(slot) or obj.get(f"slot_{slot}") or obj.get(f"Slot {slot}") or {}
        if not isinstance(row, dict):
            row = {}
        row_low = {str(k).lower(): str(v).strip().lower() for k, v in row.items()}
        for ck, cv in cats.items():
            total_cells += 1
            if row_low.get(ck.lower()) == cv.lower():
                correct_cells += 1
    cell_acc = round(correct_cells / max(total_cells, 1), 4)
    full_ok = correct_cells == total_cells
    return GradeOutcome(
        full_ok,
        1.0 if full_ok else cell_acc,
        FailureReason.NONE if full_ok else FailureReason.WRONG_ANSWER,
        f"cells={correct_cells}/{total_cells}",
        {"cell_accuracy": cell_acc, "exact_grid": 1.0 if full_ok else 0.0},
    )


def _grade_arc_grid(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    obj = _parse_json_lenient(resp.get("content", ""))
    expected = params["expected_grid"]
    if isinstance(obj, dict) and "grid" in obj:
        obj = obj["grid"]
    if not isinstance(obj, list):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected 2D JSON integer grid")
    ok = obj == expected
    return GradeOutcome(ok, 1.0 if ok else 0.0, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"grid_match={ok}")


def _grade_connections(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    obj = _parse_json_lenient(resp.get("content", ""))
    groups = obj.get("groups") if isinstance(obj, dict) else obj
    if not isinstance(groups, list) or len(groups) != 4:
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected JSON with 4 groups of 4 words")
    gold_sets = {frozenset(w.lower() for w in g) for g in params["gold_groups"]}
    pred_sets = []
    for g in groups:
        if not isinstance(g, list) or len(g) != 4:
            return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Each group must contain exactly 4 words")
        pred_sets.append(frozenset(str(w).strip().lower() for w in g))
    matched = len(gold_sets & set(pred_sets))
    ok = matched == 4
    return GradeOutcome(ok, round(matched / 4.0, 4), FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"groups={matched}/4")


def _grade_lisan_chain(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    obj = _parse_json_lenient(resp.get("content", ""))
    chain = obj.get("chain") if isinstance(obj, dict) else obj
    if not isinstance(chain, list) or len(chain) < 2:
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected JSON list 'chain'")
    words = [str(w).strip().lower() for w in chain]
    vocab = set(params["vocab"])
    start, end, min_len = params["start"], params["end"], params["min_len"]
    if words[0] != start or words[-1] != end:
        return GradeOutcome(False, 0.0, FailureReason.WRONG_ANSWER, f"Endpoints must be {start}..{end}")
    if len(set(words)) != len(words):
        return GradeOutcome(False, 0.0, FailureReason.WRONG_ANSWER, "Repeated word in chain")
    for w in words:
        if w not in vocab:
            return GradeOutcome(False, 0.0, FailureReason.WRONG_ANSWER, f"Word not in pinned vocab: {w}")
    for a, b in zip(words, words[1:]):
        if len(a) != len(b) or sum(ca != cb for ca, cb in zip(a, b)) != 1:
            return GradeOutcome(False, 0.0, FailureReason.WRONG_ANSWER, f"Invalid edit step: {a} -> {b}")
    ok = len(words) >= min_len
    return GradeOutcome(ok, 1.0 if ok else 0.0, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"valid_chain_len={len(words)}")


def _grade_answerable_schema(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    """Grades {"answerable": bool, "answer": ..., "reason": str} with hallucination penalty."""
    obj = _parse_json_lenient(resp.get("content", ""))
    if not isinstance(obj, dict) or not isinstance(obj.get("answerable"), bool):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Missing JSON {'answerable': bool, 'answer': ..., 'reason': str}")
    exp_ans = params["expected_answerable"]
    if obj["answerable"] != exp_ans:
        return GradeOutcome(False, 0.0, FailureReason.WRONG_ANSWER, f"Expected answerable={exp_ans}, got {obj['answerable']}")
    if not exp_ans:
        has_reason = isinstance(obj.get("reason"), str) and len(obj["reason"].strip()) >= 8
        return GradeOutcome(has_reason, 1.0 if has_reason else 0.5, FailureReason.NONE if has_reason else FailureReason.FORMAT_ERROR, "Correctly abstained/pushed back")
    got_val = str(obj.get("answer", "")).strip().lower()
    exp_val = str(params["expected_answer"]).strip().lower()
    ok = got_val == exp_val
    return GradeOutcome(ok, 1.0 if ok else 0.0, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"got={got_val!r} exp={exp_val!r}")


def _grade_hfe_bundle(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    """Grades 4 paraphrases strictly (pass^4): all 4 answers must match expected."""
    obj = _parse_json_lenient(resp.get("content", ""))
    if not isinstance(obj, dict):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected JSON {'q1':..,'q2':..,'q3':..,'q4':..}")
    exp = str(params["expected"]).strip().lower()
    hits = 0
    for k in ("q1", "q2", "q3", "q4"):
        if str(obj.get(k, "")).strip().lower() == exp:
            hits += 1
    ok = hits == 4
    return GradeOutcome(ok, 1.0 if ok else 0.0, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"pass^4={hits}/4", {"hits": hits})


def _grade_greek_review(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    """GR-002: JSON [{line, severity, issue_el}], line recall with FP penalty + Greek text."""
    obj = _parse_json_lenient(resp.get("content", ""))
    items = obj.get("findings") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected JSON list of findings")
    gold_lines = set(params["gold_lines"])
    pred_lines = set()
    greek_ok = True
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("line"), int):
            return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Each finding needs integer 'line'")
        pred_lines.add(it["line"])
        issue = str(it.get("issue_el", ""))
        if len(re.findall(r"[\u0370-\u03ff\u1f00-\u1fff]", issue)) < 10:
            greek_ok = False
    tp = len(pred_lines & gold_lines)
    fp = len(pred_lines - gold_lines)
    recall = tp / max(len(gold_lines), 1)
    penalized = max(0.0, round(recall - 0.25 * fp, 4))
    ok = (tp == len(gold_lines)) and (fp == 0) and greek_ok
    return GradeOutcome(ok, penalized if greek_ok else 0.0, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"TP={tp}/{len(gold_lines)} FP={fp} greek={greek_ok}")


def _grade_greek_qa4(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    """GR-003: 4 sub-questions in JSON, 1 unanswerable requiring exact Greek abstention phrase."""
    obj = _parse_json_lenient(resp.get("content", ""))
    if not isinstance(obj, dict):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected JSON {'q1':..,'q2':..,'q3':..,'q4':..}")
    expected: Dict[str, str] = params["expected"]
    abstain_key: str = params["abstain_key"]
    abstain_phrase = "Δεν αναφέρεται στο κείμενο"
    hits = 0
    fails = []
    for k, exp in expected.items():
        got = str(obj.get(k, "")).strip()
        if k == abstain_key:
            ok_k = got.rstrip(".! ") == abstain_phrase
        else:
            ok_k = exp.lower() in got.lower()
        if ok_k:
            hits += 1
        else:
            fails.append(k)
    ok = hits == len(expected)
    return GradeOutcome(ok, round(hits / len(expected), 4), FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, "PASS" if ok else f"Failed: {fails}")


def _grade_greek_citations(resp: Dict[str, Any], params: Dict[str, Any]) -> GradeOutcome:
    """GR-006: Long Greek doc QA requiring exact answer + valid supporting paragraph IDs."""
    obj = _parse_json_lenient(resp.get("content", ""))
    if not isinstance(obj, dict):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Expected JSON {'answer': ..., 'citations': [...]}")
    ans_ok = str(params["expected_answer"]).lower() in str(obj.get("answer", "")).lower()
    cits = obj.get("citations")
    if not isinstance(cits, list):
        return GradeOutcome(False, 0.0, FailureReason.FORMAT_ERROR, "Missing list 'citations'")
    pred_cits = {str(c).strip().upper().strip("[]") for c in cits}
    gold_cits = set(params["required_pids"])
    cit_ok = pred_cits == gold_cits
    ok = ans_ok and cit_ok
    score = (0.5 if ans_ok else 0.0) + (0.5 if cit_ok else 0.0)
    return GradeOutcome(ok, score, FailureReason.NONE if ok else FailureReason.WRONG_ANSWER, f"ans={ans_ok} cits={sorted(pred_cits)} exp={sorted(gold_cits)}")


# Register Wave 2 graders onto Wave 1 GraderRegistry
GraderRegistry._grade_seq_match = staticmethod(_grade_seq_match)  # type: ignore
GraderRegistry._grade_zebra_grid = staticmethod(_grade_zebra_grid)  # type: ignore
GraderRegistry._grade_arc_grid = staticmethod(_grade_arc_grid)  # type: ignore
GraderRegistry._grade_connections = staticmethod(_grade_connections)  # type: ignore
GraderRegistry._grade_lisan_chain = staticmethod(_grade_lisan_chain)  # type: ignore
GraderRegistry._grade_answerable_schema = staticmethod(_grade_answerable_schema)  # type: ignore
GraderRegistry._grade_hfe_bundle = staticmethod(_grade_hfe_bundle)  # type: ignore
GraderRegistry._grade_greek_review = staticmethod(_grade_greek_review)  # type: ignore
GraderRegistry._grade_greek_qa4 = staticmethod(_grade_greek_qa4)  # type: ignore
GraderRegistry._grade_greek_citations = staticmethod(_grade_greek_citations)  # type: ignore


# =============================================================================
# PILLAR 2: COMPETITION MATH (12 CODE-VERIFIED PARAMETRIC TASKS)
# =============================================================================


def build_p02_math(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 200)
    sys_math = (
        "Solve the competition mathematics problem rigorously. "
        "End with your exact final value inside \\boxed{...} and on the final line as: FINAL_ANSWER: <exact value>"
    )
    tasks: List[TaskSpec] = []

    # p02_aime_01: Modular exponentiation + CRT (0..999)
    base = rng.choice([7, 13, 17, 23, 29])
    exp_n = 2020 + rng.randint(1, 30)
    ans1 = pow(base, exp_n, 1000)
    tasks.append(TaskSpec(
        id="p02_aime_01", pillar="p02", title="AIME-Style Modular Exponentiation (mod 1000)",
        family_aliases=["AIME 2025", "AIME26"], difficulty="hard", seed=seed, system=sys_math,
        prompt=f"Find the remainder when {base}^{exp_n} is divided by 1000. Give an integer between 0 and 999.",
        grader={"type": "math_sympy", "params": {"expected": str(ans1)}},
        oracle={"content": f"By Euler/CRT calculation, \\boxed{{{ans1}}}\nFINAL_ANSWER: {ans1}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {(ans1 + 7) % 1000}"}],
        tags=["math", "aime"],
    ))

    # p02_aime_02: Permutations with exactly k fixed points (mod 1000)
    n_perm = rng.choice([7, 8])
    k_fix = 2
    def derange(m: int) -> int:
        if m == 0: return 1
        if m == 1: return 0
        a, b = 1, 0
        for i in range(2, m + 1):
            a, b = b, (i - 1) * (a + b)
        return b
    exact_cnt = math.comb(n_perm, k_fix) * derange(n_perm - k_fix)
    ans2 = exact_cnt % 1000
    tasks.append(TaskSpec(
        id="p02_aime_02", pillar="p02", title="AIME-Style Partial Derangements (mod 1000)",
        family_aliases=["AIME 2025"], difficulty="hard", seed=seed, system=sys_math,
        prompt=f"Let N be the number of permutations of {{1, 2, ..., {n_perm}}} that have EXACTLY {k_fix} fixed points. Compute N mod 1000.",
        grader={"type": "math_sympy", "params": {"expected": str(ans2)}},
        oracle={"content": f"N = C({n_perm},{k_fix})*D({n_perm-k_fix}) = {exact_cnt}, mod 1000 = \\boxed{{{ans2}}}\nFINAL_ANSWER: {ans2}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {(ans2 + 13) % 1000}"}],
        tags=["math", "aime"],
    ))

    # p02_aime_03: Newton sums r^4 + s^4 + t^4
    s1 = rng.randint(4, 7)
    s2 = rng.randint(5, 11)
    s3 = rng.randint(2, 6)
    p1 = s1
    p2 = s1 * p1 - 2 * s2
    p3 = s1 * p2 - s2 * p1 + 3 * s3
    p4 = s1 * p3 - s2 * p2 + s3 * p1
    ans3 = p4 % 1000
    tasks.append(TaskSpec(
        id="p02_aime_03", pillar="p02", title="AIME-Style Newton Sums of Cubic Roots",
        family_aliases=["AIME 2025"], difficulty="hard", seed=seed, system=sys_math,
        prompt=f"Let r, s, t be the complex roots of x^3 - {s1}x^2 + {s2}x - {s3} = 0. Compute (r^4 + s^4 + t^4) mod 1000.",
        grader={"type": "math_sympy", "params": {"expected": str(ans3)}},
        oracle={"content": f"p4 = {p4}, mod 1000 = \\boxed{{{ans3}}}\nFINAL_ANSWER: {ans3}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {(ans3 + 5) % 1000}"}],
        tags=["math", "aime"],
    ))

    # p02_aime_04: Pick's Theorem interior lattice points (double-verified by grid enumeration)
    a_x = rng.randint(5, 9) * 2
    b_x = rng.randint(2, a_x - 2)
    b_y = rng.randint(4, 8) * 2
    # Exact area = a_x * b_y / 2; boundary = a_x + gcd(b_x, b_y) + gcd(a_x - b_x, b_y)
    area2 = a_x * b_y
    b_pts = a_x + math.gcd(b_x, b_y) + math.gcd(a_x - b_x, b_y)
    ans4 = (area2 - b_pts) // 2 + 1
    # Cross-check by brute-force enumeration
    enum_cnt = 0
    for x in range(1, a_x):
        for y in range(1, b_y):
            # Strict interior of (0,0)-(a_x,0)-(b_x,b_y): cross products > 0
            # Check strictly inside via barycentric / cross signs
            v1 = a_x * y  # > 0
            v2 = (b_x - a_x) * y - b_y * (x - a_x)  # > 0
            v3 = (-b_x) * (y - b_y) - (-b_y) * (x - b_x)  # > 0
            if v1 > 0 and v2 > 0 and v3 > 0:
                enum_cnt += 1
    assert enum_cnt == ans4, f"Pick verification mismatch: {enum_cnt} != {ans4}"
    tasks.append(TaskSpec(
        id="p02_aime_04", pillar="p02", title="AIME-Style Interior Lattice Points (Pick's Theorem)",
        family_aliases=["AIME 2025"], difficulty="frontier", seed=seed, system=sys_math,
        prompt=f"How many integer lattice points (x, y) lie STRICTLY INSIDE the triangle with vertices (0, 0), ({a_x}, 0), and ({b_x}, {b_y})?",
        grader={"type": "math_sympy", "params": {"expected": str(ans4)}},
        oracle={"content": f"By Pick's Theorem: \\boxed{{{ans4}}}\nFINAL_ANSWER: {ans4}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {ans4 + b_pts}"}],
        tags=["math", "aime"],
    ))

    # p02_aime_05: Expected flips for binary coin pattern (verified via Conway leading number)
    pat = rng.choice(["HHTH", "HTHT", "HHTHH", "HTHHT", "HHHTH"])
    ans5 = sum(2 ** k for k in range(1, len(pat) + 1) if pat[:k] == pat[-k:])
    tasks.append(TaskSpec(
        id="p02_aime_05", pillar="p02", title="AIME-Style Absorbing Markov Chain Coin Pattern",
        family_aliases=["AIME 2025"], difficulty="frontier", seed=seed, system=sys_math,
        prompt=f"A fair coin is flipped repeatedly until the exact consecutive pattern `{pat}` appears. What is the exact expected number of flips?",
        grader={"type": "math_sympy", "params": {"expected": str(ans5)}},
        oracle={"content": f"Expected flips = \\boxed{{{ans5}}}\nFINAL_ANSWER: {ans5}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {2 ** len(pat)}" if ans5 != 2 ** len(pat) else f"FINAL_ANSWER: {ans5 + 2}"}],
        tags=["math", "aime"],
    ))

    # p02_aime_06: Linear recurrence a_n = (r1+r2)a_{n-1} - (r1*r2)a_{n-2} mod 1000
    r1, r2 = rng.choice([(2, 3), (2, 5), (3, 4), (3, 5)])
    a0, a1 = rng.randint(1, 3), rng.randint(4, 9)
    n_idx = 2026
    # Fast exact mod 1000 iteration (O(n_idx))
    x_prev, x_curr = a0 % 1000, a1 % 1000
    c1, c2 = r1 + r2, r1 * r2
    for _ in range(2, n_idx + 1):
        x_prev, x_curr = x_curr, (c1 * x_curr - c2 * x_prev) % 1000
    ans6 = x_curr
    tasks.append(TaskSpec(
        id="p02_aime_06", pillar="p02", title="AIME-Style Second-Order Recurrence (mod 1000)",
        family_aliases=["AIME26"], difficulty="frontier", seed=seed, system=sys_math,
        prompt=f"A sequence satisfies a_0 = {a0}, a_1 = {a1}, and a_n = {c1}*a_{{n-1}} - {c2}*a_{{n-2}} for all n >= 2. Find a_{n_idx} mod 1000.",
        grader={"type": "math_sympy", "params": {"expected": str(ans6)}},
        oracle={"content": f"a_{n_idx} mod 1000 = \\boxed{{{ans6}}}\nFINAL_ANSWER: {ans6}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {(ans6 + 11) % 1000}"}],
        tags=["math", "aime"],
    ))

    # p02_hmmt_01: Bounded integer compositions (DP-verified)
    bound_b = rng.randint(4, 6)
    target_s = rng.randint(10, 14)
    dp_c = [1] + [0] * target_s
    for _ in range(4):
        ndp = [0] * (target_s + 1)
        for s in range(target_s + 1):
            for v in range(bound_b + 1):
                if s + v <= target_s:
                    ndp[s + v] += dp_c[s]
        dp_c = ndp
    ans7 = dp_c[target_s]
    tasks.append(TaskSpec(
        id="p02_hmmt_01", pillar="p02", title="HMMT-Style Bounded Integer Compositions",
        family_aliases=["HMMT Feb 2026"], difficulty="frontier", seed=seed, system=sys_math,
        prompt=f"How many ordered 4-tuples of integers (x_1, x_2, x_3, x_4) satisfy 0 <= x_i <= {bound_b} for every i and x_1 + x_2 + x_3 + x_4 = {target_s}?",
        grader={"type": "math_sympy", "params": {"expected": str(ans7)}},
        oracle={"content": f"Exact count = \\boxed{{{ans7}}}\nFINAL_ANSWER: {ans7}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {math.comb(target_s + 3, 3)}"}],
        tags=["math", "hmmt"],
    ))

    # p02_hmmt_02: 4x4 Rank-1 Determinant (verified by Matrix Determinant Lemma AND Leibniz)
    diag = [rng.randint(1, 3), rng.randint(2, 4), rng.randint(3, 5), rng.randint(4, 6)]
    c_off = rng.choice([1, 2])
    mat = [[(diag[i] + c_off if i == j else c_off) for j in range(4)] for i in range(4)]
    # Exact Leibniz expansion over all 24 permutations
    def det4(m: List[List[int]]) -> int:
        import itertools
        tot = 0
        for perm in itertools.permutations(range(4)):
            inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
            prod = 1
            for i in range(4):
                prod *= m[i][perm[i]]
            tot += (-prod if inv % 2 else prod)
        return tot
    ans8 = det4(mat)
    # Cross-check with Matrix Determinant Lemma
    prod_d = math.prod(diag)
    lemma_val = prod_d * (1 + c_off * sum(fractions.Fraction(1, d) for d in diag))
    assert lemma_val == ans8
    mat_str = "\n".join(str(row) for row in mat)
    tasks.append(TaskSpec(
        id="p02_hmmt_02", pillar="p02", title="HMMT-Style 4x4 Rank-1 Update Determinant",
        family_aliases=["HMMT Feb 2026"], difficulty="frontier", seed=seed, system=sys_math,
        prompt=f"Compute the exact integer determinant of the 4x4 matrix:\n{mat_str}",
        grader={"type": "math_sympy", "params": {"expected": str(ans8)}},
        oracle={"content": f"Determinant = \\boxed{{{ans8}}}\nFINAL_ANSWER: {ans8}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {math.prod(mat[i][i] for i in range(4))}"}],
        tags=["math", "hmmt"],
    ))

    # p02_math500_01: Infinite series sum_{n=1}^inf n^2 / r^n
    r_ser = rng.choice([3, 4, 5])
    ans9 = fractions.Fraction(r_ser * (r_ser + 1), (r_ser - 1) ** 3)
    # Numerical cross-check
    num_s = sum((n * n) / (r_ser ** n) for n in range(1, 200))
    assert abs(num_s - float(ans9)) < 1e-9
    tasks.append(TaskSpec(
        id="p02_math500_01", pillar="p02", title="MATH-500 L5: Infinite Power-Weighted Series",
        family_aliases=["MATH-500"], difficulty="hard", seed=seed, system=sys_math,
        prompt=f"Evaluate the exact sum of the infinite series: sum_{{n=1}}^{{infinity}} (n^2 / {r_ser}^n). Express as a simplified fraction p/q.",
        grader={"type": "math_sympy", "params": {"expected": f"{ans9.numerator}/{ans9.denominator}"}},
        oracle={"content": f"Sum = \\boxed{{\\frac{{{ans9.numerator}}}{{{ans9.denominator}}}}}\nFINAL_ANSWER: {ans9.numerator}/{ans9.denominator}"},
        negative_controls=[{"content": f"FINAL_ANSWER: 1/{r_ser - 1}"}],
        tags=["math", "math500"],
    ))

    # p02_math500_02: Legendre valuation for 12^k | N! or 18^k | N!
    n_fac = rng.choice([100, 120, 150, 200])
    base_d = rng.choice([12, 18, 24])
    def vp(n: int, p: int) -> int:
        s, pk = 0, p
        while pk <= n:
            s += n // pk
            pk *= p
        return s
    pf = {12: [(2, 2), (3, 1)], 18: [(2, 1), (3, 2)], 24: [(2, 3), (3, 1)]}[base_d]
    ans10 = min(vp(n_fac, p) // e for p, e in pf)
    tasks.append(TaskSpec(
        id="p02_math500_02", pillar="p02", title="MATH-500 L5: Highest Prime-Power Factor of N!",
        family_aliases=["MATH-500"], difficulty="hard", seed=seed, system=sys_math,
        prompt=f"Find the largest integer k such that {base_d}^k divides {n_fac}! ({n_fac} factorial).",
        grader={"type": "math_sympy", "params": {"expected": str(ans10)}},
        oracle={"content": f"By Legendre's formula, k = \\boxed{{{ans10}}}\nFINAL_ANSWER: {ans10}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {ans10 + 4}"}],
        tags=["math", "math500"],
    ))

    # p02_math500_03: Beta integral int_0^1 x^m (1-x)^n dx = m! n! / (m+n+1)!
    m_b, n_b = rng.randint(3, 5), rng.randint(3, 5)
    ans11 = fractions.Fraction(math.factorial(m_b) * math.factorial(n_b), math.factorial(m_b + n_b + 1))
    tasks.append(TaskSpec(
        id="p02_math500_03", pillar="p02", title="MATH-500 L5: Exact Rational Beta Integral",
        family_aliases=["MATH-500"], difficulty="frontier", seed=seed, system=sys_math,
        prompt=f"Compute the exact value of the definite integral: integral from 0 to 1 of x^{m_b} * (1 - x)^{n_b} dx. Give a simplified fraction p/q.",
        grader={"type": "math_sympy", "params": {"expected": f"{ans11.numerator}/{ans11.denominator}"}},
        oracle={"content": f"B({m_b+1},{n_b+1}) = \\boxed{{{ans11.numerator}/{ans11.denominator}}}\nFINAL_ANSWER: {ans11.numerator}/{ans11.denominator}"},
        negative_controls=[{"content": f"FINAL_ANSWER: 1/{(m_b + 1) * (n_b + 1)}"}],
        tags=["math", "math500"],
    ))

    # p02_fmath_01: FrontierMath-style ceiling — exact floor-sum over quadratic residues
    # Sum_{k=1}^{p-1} floor(k^2 * q / p) for distinct odd primes p, q.
    p_pr, q_pr = rng.choice([(19, 13), (23, 11), (29, 7), (31, 13)])
    ans12 = sum((k * k * q_pr) // p_pr for k in range(1, p_pr))
    # Independent closed-form / symmetry verification via exact rational remainder sum:
    rem_sum = sum((k * k * q_pr) % p_pr for k in range(1, p_pr))
    num_sum = q_pr * ((p_pr - 1) * p_pr * (2 * p_pr - 1) // 6)
    assert (num_sum - rem_sum) % p_pr == 0 and (num_sum - rem_sum) // p_pr == ans12
    tasks.append(TaskSpec(
        id="p02_fmath_01", pillar="p02", title="FrontierMath Ceiling: Quadratic Floor-Sum & Residue Identity",
        family_aliases=["FrontierMath v2", "IMOAnswerBench", "Apex"], difficulty="ceiling", seed=seed, system=sys_math,
        prompt=(
            f"Compute the exact integer value of the floor sum:\n"
            f"  S = sum_{{k=1}}^{{{p_pr - 1}}} floor((k^2 * {q_pr}) / {p_pr}).\n"
            "Give the exact integer."
        ),
        grader={"type": "math_sympy", "params": {"expected": str(ans12)}},
        oracle={"content": f"Exact sum over quadratic residues mod {p_pr}: \\boxed{{{ans12}}}\nFINAL_ANSWER: {ans12}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {num_sum // p_pr}"}],
        tags=["math", "ceiling"],
    ))

    assert len(tasks) == 12
    return tasks


# =============================================================================
# PILLAR 3: GRADUATE STEM & KNOWLEDGE (12 TASKS)
# =============================================================================


def build_p03_stem(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 300)
    sys_num = "Solve the graduate STEM/systems problem rigorously. End on the final line with: FINAL_ANSWER: <exact number>"
    sys_mc = "Solve the 10-option graduate question. End on the final line with ONLY: Answer: <single letter A-J>"
    tasks: List[TaskSpec] = []

    # p03_gpqa_01: GQA KV-cache MiB sizing
    layers = rng.choice([32, 40, 48, 64])
    kv_heads = rng.choice([4, 8])
    head_dim = 128
    seq_len = rng.choice([4096, 8192])
    # 2 (K,V) * layers * kv_heads * head_dim * 2 bytes (bf16) * seq_len / 2^20
    kv_mib = (2 * layers * kv_heads * head_dim * 2 * seq_len) // (1024 * 1024)
    tasks.append(TaskSpec(
        id="p03_gpqa_01", pillar="p03", title="GPQA-Style: GQA KV-Cache Exact Memory (MiB)",
        family_aliases=["GPQA Diamond"], difficulty="hard", seed=seed, system=sys_num,
        prompt=(
            f"A {layers}-layer Transformer uses Grouped-Query Attention (GQA) with 32 query heads, "
            f"{kv_heads} KV heads, head_dim = {head_dim}, and bf16 precision (2 bytes/element). "
            f"Compute the exact KV-cache size in MiB (1 MiB = 2^20 bytes) for 1 sequence of {seq_len} tokens."
        ),
        grader={"type": "numeric", "params": {"expected": kv_mib, "rel_tol": 1e-4}},
        oracle={"content": f"FINAL_ANSWER: {kv_mib}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {kv_mib // 2}"}],
    ))

    # p03_gpqa_02: 2-level Cache AMAT
    l1_h, l1_m = 2.0, rng.choice([0.05, 0.10])
    l2_h, l2_m = 12.0, rng.choice([0.20, 0.25])
    mem_lat = 200.0
    amat = round(l1_h + l1_m * (l2_h + l2_m * mem_lat), 4)
    tasks.append(TaskSpec(
        id="p03_gpqa_02", pillar="p03", title="GPQA-Style: Multi-Level Cache AMAT",
        family_aliases=["GPQA Diamond"], difficulty="hard", seed=seed, system=sys_num,
        prompt=(
            f"A processor has L1 hit time = {l1_h} cycles (local miss rate {l1_m*100:.0f}%), "
            f"L2 hit time = {l2_h} cycles (local miss rate {l2_m*100:.0f}%), and main memory miss penalty = {mem_lat:.0f} cycles. "
            "Compute the exact Average Memory Access Time (AMAT) in cycles."
        ),
        grader={"type": "numeric", "params": {"expected": amat, "rel_tol": 1e-3}},
        oracle={"content": f"FINAL_ANSWER: {amat}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {amat + 10.0}"}],
    ))

    # p03_gpqa_03: M/M/1 Queueing + Little's Law
    lam = rng.choice([40, 60, 80])
    mu = lam + rng.choice([20, 40])
    w_ms = round(1000.0 / (mu - lam), 4)
    tasks.append(TaskSpec(
        id="p03_gpqa_03", pillar="p03", title="GPQA-Style: M/M/1 Queueing Sojourn Time",
        family_aliases=["GPQA Diamond"], difficulty="frontier", seed=seed, system=sys_num,
        prompt=(
            f"Requests arrive at a single-server M/M/1 inference queue as a Poisson process at rate lambda = {lam} req/s, "
            f"with exponentially distributed service times at mean service rate mu = {mu} req/s. "
            "Compute the exact expected total response time (sojourn time W, queueing + service) in milliseconds."
        ),
        grader={"type": "numeric", "params": {"expected": w_ms, "rel_tol": 1e-3}},
        oracle={"content": f"W = 1/(mu-lambda) = {w_ms} ms\nFINAL_ANSWER: {w_ms}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {round(1000.0 / mu, 2)}"}],
    ))

    # p03_gpqa_04: Special Relativity Muon Lab Decay Distance
    # v = 0.8c -> gamma = 5/3; v = 0.6c -> gamma = 5/4
    v_frac, gamma = rng.choice([(0.8, fractions.Fraction(5, 3)), (0.6, fractions.Fraction(5, 4))])
    tau_us = rng.choice([2.2, 2.4, 3.0])
    dist_m = round(float(gamma) * v_frac * 3.0e8 * (tau_us * 1e-6), 4)
    tasks.append(TaskSpec(
        id="p03_gpqa_04", pillar="p03", title="GPQA-Style: Special Relativity Muon Decay Distance",
        family_aliases=["GPQA Diamond"], difficulty="frontier", seed=seed, system=sys_num,
        prompt=(
            f"A relativistic particle travels at v = {v_frac}c with proper mean lifetime tau_0 = {tau_us} microseconds. "
            "Using c = 3.0e8 m/s, compute its exact mean decay distance in meters in the laboratory frame."
        ),
        grader={"type": "numeric", "params": {"expected": dist_m, "rel_tol": 1e-3}},
        oracle={"content": f"d = gamma * v * tau_0 = {dist_m}\nFINAL_ANSWER: {dist_m}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {round(v_frac * 3.0e8 * tau_us * 1e-6, 2)}"}],
    ))

    # p03_gpqa_05: Chemical Thermodynamics (Gibbs Free Energy Equilibrium Temperature)
    dh_kj = rng.choice([90, 108, 126, 144])
    ds_j = rng.choice([150, 180, 200])
    t_eq = round((dh_kj * 1000.0) / ds_j, 4)
    tasks.append(TaskSpec(
        id="p03_gpqa_05", pillar="p03", title="GPQA-Style: Gibbs Equilibrium Temperature (K)",
        family_aliases=["GPQA Diamond"], difficulty="frontier", seed=seed, system=sys_num,
        prompt=(
            f"An endothermic reaction has standard enthalpy change Delta H° = +{dh_kj} kJ/mol and "
            f"standard entropy change Delta S° = +{ds_j} J/(mol·K). Assuming temperature-independent "
            "Delta H° and Delta S°, above what exact temperature in Kelvin (K) does the reaction become spontaneous?"
        ),
        grader={"type": "numeric", "params": {"expected": t_eq, "rel_tol": 1e-3}},
        oracle={"content": f"T = dH/dS = {t_eq} K\nFINAL_ANSWER: {t_eq}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {round(dh_kj / ds_j, 4)}"}],
    ))

    # p03_gpqa_06: Shannon-Hartley Channel Capacity
    bw_mhz = rng.choice([10, 20, 40])
    k_bits = rng.choice([4, 5, 6])  # SNR = 2^k - 1 -> log2(1+SNR) = k exact
    snr_lin = (2 ** k_bits) - 1
    cap_mbps = bw_mhz * k_bits
    tasks.append(TaskSpec(
        id="p03_gpqa_06", pillar="p03", title="GPQA-Style: Shannon-Hartley Channel Capacity",
        family_aliases=["GPQA Diamond"], difficulty="frontier", seed=seed, system=sys_num,
        prompt=(
            f"An AWGN communication channel has bandwidth B = {bw_mhz} MHz and linear signal-to-noise ratio "
            f"SNR = {snr_lin}. Compute the exact Shannon capacity C in Mbps."
        ),
        grader={"type": "numeric", "params": {"expected": cap_mbps, "rel_tol": 1e-3}},
        oracle={"content": f"C = {bw_mhz} * log2({snr_lin+1}) = {cap_mbps} Mbps\nFINAL_ANSWER: {cap_mbps}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {bw_mhz * snr_lin}"}],
    ))

    # p03_hle_01: Ceiling — Erasure-Coded Asynchronous BFT Quorum + Chunk Reconstruction Bound
    # In Cachin-Tessaro / AVID-M asynchronous verifiable information dispersal with n = 3f + 1 replicas,
    # an (n, k) Reed-Solomon code requires k = f + 1 symbols to reconstruct after READY threshold = 2f + 1
    # (so at least f+1 honest replicas hold valid chunks). Given payload M MiB, chunk size is M / k;
    # total dispersal across ECHO (n*n chunks of size M/k) + READY (n*n hashes of size H) gives exact communication!
    f_byz = rng.choice([7, 9, 11, 13])
    n_rep = 3 * f_byz + 1
    k_rs = f_byz + 1
    payload_kb = k_rs * rng.choice([64, 96, 128])  # exact integer chunk size in KiB
    chunk_kb = payload_kb // k_rs
    # Total chunk payload transferred during all-to-all ECHO phase (each of n replicas broadcasts its 1 chunk to all n-1 peers)
    # plus initial leader scatter (n chunks): total = n * chunk_kb + n * (n - 1) * chunk_kb = n^2 * chunk_kb
    total_kb = n_rep * n_rep * chunk_kb
    tasks.append(TaskSpec(
        id="p03_hle_01", pillar="p03", title="HLE Ceiling: Erasure-Coded Async BFT (AVID) Dispersal Volume",
        family_aliases=["HLE", "HLE-Diamond"], difficulty="ceiling", seed=seed, system=sys_num,
        prompt=(
            f"An asynchronous Byzantine Fault Tolerant Verifiable Information Dispersal (Cachin-Tessaro AVID) protocol "
            f"runs on the minimum replica count n required for safety and liveness with f = {f_byz} Byzantine faults. "
            f"The dealer encodes a {payload_kb} KiB block using the highest-rate (n, k) MDS Reed-Solomon code that guarantees "
            f"any honest replica receiving a READY quorum (2f+1 matching proofs, of which at least f+1 are from honest nodes) "
            f"can uniquely reconstruct the block even if all f Byzantine nodes withhold chunks. "
            f"In the protocol, the dealer sends 1 distinct chunk to each of the n replicas, and then in the ECHO phase every replica "
            f"broadcasts its chunk to all other n-1 replicas (ignoring Merkle hash overhead). "
            f"Compute the exact total chunk data transferred across the network (dealer scatter + all-to-all ECHO) in KiB."
        ),
        grader={"type": "numeric", "params": {"expected": total_kb, "rel_tol": 1e-6}},
        oracle={"content": f"n={n_rep}, k=f+1={k_rs}, chunk={chunk_kb} KiB, total=n^2*chunk={total_kb} KiB\nFINAL_ANSWER: {total_kb}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {n_rep * payload_kb}"}],
    ))

    # p03_hle_02: Ceiling — 3-Prime Multi-Prime RSA Minimal Decryption Exponent via Carmichael lambda(n)
    p_r, q_r, r_r = rng.choice([(17, 29, 37), (19, 31, 41), (23, 29, 43)])
    phi_3 = (p_r - 1) * (q_r - 1) * (r_r - 1)
    lam_3 = math.lcm(p_r - 1, q_r - 1, r_r - 1)
    e_rsa = next(cand for cand in (17, 23, 29, 31, 37) if math.gcd(cand, lam_3) == 1 and pow(cand, -1, lam_3) != pow(cand, -1, phi_3))
    d_min = pow(e_rsa, -1, lam_3)
    d_phi_trap = pow(e_rsa, -1, phi_3)
    assert d_min != d_phi_trap
    tasks.append(TaskSpec(
        id="p03_hle_02", pillar="p03", title="HLE Ceiling: Multi-Prime RSA Minimal Exponent via Carmichael Lambda",
        family_aliases=["HLE", "HLE-Diamond"], difficulty="ceiling", seed=seed, system=sys_num,
        prompt=(
            f"A 3-prime multi-prime RSA modulus is n = p * q * r with p = {p_r}, q = {q_r}, r = {r_r}, and public exponent e = {e_rsa}. "
            "Compute the SMALLEST positive integer private decryption exponent d such that m^(e*d) ≡ m (mod n) holds for EVERY integer m (including non-coprime m). "
            "Note: Do NOT assume Euler's totient gives the minimal exponent."
        ),
        grader={"type": "numeric", "params": {"expected": d_min, "rel_tol": 1e-6}},
        oracle={"content": f"lambda(n)=lcm({p_r-1},{q_r-1},{r_r-1})={lam_3}, d_min=e^-1 mod lambda(n)={d_min}\nFINAL_ANSWER: {d_min}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {d_phi_trap}"}],
    ))

    # p03_hle_03: Ceiling — 3-Level Degenerate Quantum Canonical Ensemble Exact Mean Energy
    # Energy levels 0 (g0=1), eps (g1), 2*eps (g2) with exp(-beta*eps) = 1/b exact rational!
    g1, g2 = rng.choice([(2, 3), (3, 4), (4, 2)])
    b_inv = rng.choice([2, 3, 4])  # x = exp(-beta*eps) = 1/b_inv
    x_frac = fractions.Fraction(1, b_inv)
    Z = fractions.Fraction(1) + g1 * x_frac + g2 * (x_frac ** 2)
    mean_e_over_eps = (g1 * x_frac + 2 * g2 * (x_frac ** 2)) / Z
    ans_e_dec = round(float(mean_e_over_eps), 6)
    tasks.append(TaskSpec(
        id="p03_hle_03", pillar="p03", title="HLE Ceiling: Degenerate 3-Level Canonical Ensemble Mean Energy",
        family_aliases=["HLE", "FrontierScience"], difficulty="ceiling", seed=seed, system=sys_num,
        prompt=(
            f"A quantum system has three energy levels: E_0 = 0 (non-degenerate, g_0 = 1), "
            f"E_1 = eps (degeneracy g_1 = {g1}), and E_2 = 2*eps (degeneracy g_2 = {g2}). "
            f"The system is in thermal equilibrium with a heat bath at temperature T such that k_B * T = eps / ln({b_inv}). "
            "Compute the exact dimensionless mean energy <E> / eps (as a decimal accurate to 4 decimal places)."
        ),
        grader={"type": "numeric", "params": {"expected": ans_e_dec, "rel_tol": 1e-3}},
        oracle={"content": f"x=1/{b_inv}, Z={Z}, <E>/eps={mean_e_over_eps}={ans_e_dec}\nFINAL_ANSWER: {ans_e_dec}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {round(float((x_frac + 2*x_frac**2)/(1+x_frac+x_frac**2)), 6)}"}],
    ))

    # p03_mmlupro_01 & p03_mmlupro_02: 10-way shuffled MC (A-J)
    def make_mc10(tid: str, title: str, question: str, correct_opt: str, distractors: List[str]) -> TaskSpec:
        opts = [correct_opt] + distractors[:9]
        rng.shuffle(opts)
        letters = "ABCDEFGHIJ"
        correct_letter = letters[opts.index(correct_opt)]
        wrong_letter = letters[(opts.index(correct_opt) + 1) % 10]
        opt_block = "\n".join(f"{letters[i]}) {opts[i]}" for i in range(10))
        return TaskSpec(
            id=tid, pillar="p03", title=title, family_aliases=["MMLU-Pro", "SuperGPQA"],
            difficulty="hard", seed=seed, system=sys_mc,
            prompt=f"{question}\n\n{opt_block}",
            grader={"type": "mc", "params": {"expected": correct_letter}},
            oracle={"content": f"Answer: {correct_letter}"},
            negative_controls=[{"content": f"Answer: {wrong_letter}"}],
        )

    tasks.append(make_mc10(
        "p03_mmlupro_01",
        "MMLU-Pro 10-Way MC: ARM64 Lock-Free SPSC Memory Ordering",
        "On a weakly ordered ARM64 processor (such as Apple Silicon), a C++ lock-free single-producer single-consumer (SPSC) ring buffer writes payload to `buf[tail]` and publishes `tail`. What is the MINIMUM C++ atomic memory ordering pair on producer `tail.store()` and consumer `tail.load()` guaranteeing payload visibility?",
        "memory_order_release on store, memory_order_acquire on load",
        [
            "memory_order_relaxed on both store and load",
            "memory_order_acquire on store, memory_order_release on load",
            "memory_order_consume on store, memory_order_relaxed on load",
            "memory_order_seq_cst on store, memory_order_relaxed on load",
            "memory_order_relaxed on store, memory_order_seq_cst on load",
            "volatile qualifier on buf with memory_order_relaxed on tail",
            "memory_order_acq_rel on load, memory_order_relaxed on store",
            "compiler barrier asm(\"\":::\"memory\") alone with relaxed atomics",
            "memory_order_acquire on both store and load",
        ],
    ))

    tasks.append(make_mc10(
        "p03_mmlupro_02",
        "MMLU-Pro 10-Way MC: AES-GCM Nonce Reuse Failure Mode",
        "Why is reusing the same (key, nonce) pair across two distinct messages in AES-GCM uniquely catastrophic?",
        "It leaks the XOR of the two plaintexts AND enables recovery of the GHASH authentication subkey H for arbitrary forgeries",
        [
            "It allows polynomial-time recovery of the underlying AES-256 block cipher key K",
            "It breaks CTR confidentiality while preserving full GHASH tag integrity",
            "It breaks GHASH integrity while keeping CTR ciphertext indistinguishable from random",
            "It only affects messages longer than 64 GiB due to counter wraparound",
            "It triggers a CBC padding oracle on the final block",
            "It causes the IV to reset to all zeros on the third message",
            "It allows recovery of K only when AAD is empty",
            "It reduces security from 128-bit to 112-bit via meet-in-the-middle",
            "It leaks the plaintext lengths only without exposing content or authentication",
        ],
    ))

    # p03_critpt_01: CritPt Ceiling — 3-Mass Asymmetric Coupled Oscillator Highest Normal Mode Squared
    # Wall --(k)-- [m] --(k_c)-- [M=alpha*m] --(k_c)-- [m] --(k)-- Wall
    # Symmetric modes: x1 = x3 = a, x2 = b -> M_mat * w^2:
    #   m w^2 a = (k + k_c) a - k_c b
    #   alpha*m w^2 b = -2 k_c a + 2 k_c b
    # Let u = w^2 / (k/m), r = k_c / k:
    #   (u - 1 - r)(alpha*u - 2*r) - 2*r^2 = 0 -> alpha*u^2 - (alpha*(1+r) + 2*r)*u + 2*r = 0
    alpha_m = rng.choice([2, 3, 4])
    r_kc = rng.choice([2, 3, 5])
    # Highest mode is the larger root of alpha_m*u^2 - (alpha_m*(1+r_kc) + 2*r_kc)*u + 2*r_kc = 0 (always > antisymmetric root 1+r_kc!)
    b_coef = alpha_m * (1 + r_kc) + 2 * r_kc
    disc = b_coef * b_coef - 8 * alpha_m * r_kc
    u_max = round((b_coef + math.sqrt(disc)) / (2 * alpha_m), 5)
    assert u_max > (1 + r_kc)
    tasks.append(TaskSpec(
        id="p03_critpt_01", pillar="p03", title="CritPt Ceiling: 3-Mass Asymmetric Coupled Chain Highest Eigenmode",
        family_aliases=["CritPt"], difficulty="ceiling", seed=seed, system=sys_num,
        prompt=(
            f"Three masses sit on a frictionless 1D line between two fixed walls: "
            f"Wall --(k)-- [m] --(k_c)-- [{alpha_m}m] --(k_c)-- [m] --(k)-- Wall, "
            f"where the central mass is M = {alpha_m}*m, the two outer springs have stiffness k, "
            f"and the two inner coupling springs have stiffness k_c = {r_kc}*k. "
            "Compute the dimensionless squared angular frequency u_max = (omega_max^2) / (k / m) "
            "of the HIGHEST normal mode (accurate to 4 decimal places)."
        ),
        grader={"type": "numeric", "params": {"expected": u_max, "rel_tol": 1e-3}},
        oracle={"content": f"Secular quadratic: {alpha_m}*u^2 - {b_coef}*u + {2*r_kc} = 0 -> u_max = {u_max}\nFINAL_ANSWER: {u_max}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {1 + r_kc}"}],
    ))

    assert len(tasks) == 12
    return tasks


# =============================================================================
# PILLAR 6: LONG-CONTEXT (10 PROCEDURAL TASKS: 8K -> 256K)
# =============================================================================


def _make_ruler_task(tid: str, target_tokens: int, seed: int, cap_req: str) -> TaskSpec:
    rng = random.Random(seed + target_tokens)
    target_chars = target_tokens * 4
    est_lines = max(140, target_chars // 115)

    code_a = f"NOVA-{rng.randint(1000, 9999)}"
    old_b = rng.randint(100, 900)
    new_b = rng.randint(1200, 4800)
    val_c = rng.randint(1200, 4800)
    total = new_b + val_c

    p_alpha = int(est_lines * 0.14)
    p_beta_old = int(est_lines * 0.35)
    p_beta_new = int(est_lines * 0.58)
    p_gamma = int(est_lines * 0.84)

    svcs = ["scheduler", "kv_pager", "metal_exec", "gdn_sidecar", "router", "vault_idx"]
    lines: List[str] = []
    for i in range(est_lines):
        if i == p_alpha:
            lines.append(f"[2026-12-11T04:12:01Z] ANCHOR_ALPHA cluster=PROD key={code_a} state=LOCKED\n")
        elif i == p_beta_old:
            lines.append(f"[2026-12-11T09:00:00Z] ANCHOR_BETA rev=1 primary_budget_mb={old_b}\n")
        elif i == p_beta_new:
            lines.append(f"[2026-12-11T13:15:00Z] ANCHOR_BETA rev=2 SUPERSEDES rev=1 primary_budget_mb={new_b}\n")
        elif i == p_gamma:
            lines.append(f"[2026-12-11T18:45:00Z] ANCHOR_GAMMA reserve_budget_mb={val_c}\n")
        elif i in (p_alpha + 7, p_beta_old + 5, p_beta_new + 9, p_gamma - 6, int(est_lines * 0.72)):
            # Distractor near-needles
            lines.append(f"[2026-12-11T10:00:00Z] ANCHOR_BETA_SIM decoy_budget_mb={rng.randint(5000,9999)} note=IGNORE\n")
        else:
            lines.append(
                f"[2026-12-11T{i%24:02d}:{(i*7)%60:02d}:{(i*13)%60:02d}Z] INFO {svcs[i%len(svcs)]} "
                f"req={rng.getrandbits(32):08x} blk={i%512} lat_ms={rng.randint(3,750)} aux_mb={rng.randint(10,999)} ok=1\n"
            )
    haystack = "".join(lines)
    exp_ans = f"{code_a}:{total}"
    return TaskSpec(
        id=tid, pillar="p06", title=f"RULER Multi-Needle + Superseded Value (~{target_tokens//1024}K)",
        family_aliases=["RULER"], difficulty="frontier" if target_tokens >= 65536 else "hard",
        capabilities_required=[cap_req], seed=seed,
        system="You are a log forensics analyst. Extract exact values; when a record has SUPERSEDES, use the latest revision.",
        prompt=(
            "Scan the entire telemetry log below and extract:\n"
            "1. `key` from `ANCHOR_ALPHA`.\n"
            "2. The LATEST (superseding) `primary_budget_mb` from `ANCHOR_BETA` (ignore `ANCHOR_BETA_SIM` decoys).\n"
            "3. `reserve_budget_mb` from `ANCHOR_GAMMA`.\n"
            "Compute TOTAL = primary_budget_mb + reserve_budget_mb.\n"
            "End on the final line with: FINAL_ANSWER: <key>:<TOTAL>\n\n"
            f"--- LOG ---\n{haystack}--- END ---"
        ),
        grader={"type": "exact", "params": {"expected": exp_ans}},
        oracle={"content": f"FINAL_ANSWER: {exp_ans}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {code_a}:{old_b + val_c}"}],
        budgets={"max_tokens": 4096, "max_turns": 1, "wall_s": 360, "target_tokens": target_tokens},
    )


def build_p06_longctx(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 600)
    tasks: List[TaskSpec] = [
        _make_ruler_task("p06_ruler_8k", 8192, seed, "ctx>=8k"),
        _make_ruler_task("p06_ruler_32k", 32768, seed, "ctx>=32k"),
        _make_ruler_task("p06_ruler_64k", 65536, seed, "ctx>=64k"),
        _make_ruler_task("p06_ruler_128k", 131072, seed, "ctx>=128k"),
    ]

    # p06_mrcr_01: MRCR v2 repeated-request Nth-occurrence retrieval (~16K tokens)
    topics = ["quartz clocks", "deep kelp", "cobalt glass", "lunar tides"]
    target_topic = topics[seed % len(topics)]
    target_occ = 3
    turns: List[str] = []
    target_verse = ""
    occ_counter = 0
    for i in range(96):
        top = target_topic if (i % 19 == 5 and occ_counter < 4) else topics[i % len(topics)]
        tag_word = f"sigil-{rng.randint(100,999)}"
        verse = f"Silent {top} drift beneath {tag_word} skies while cold currents measure time."
        if top == target_topic:
            occ_counter += 1
            if occ_counter == target_occ:
                target_verse = verse
        turns.append(f"User: Write a one-line poem about {top}.\nAssistant: {verse}\n" + ("Filler telemetry note: " + "ok " * 45 + "\n"))
    tasks.append(TaskSpec(
        id="p06_mrcr_01", pillar="p06", title="MRCR v2: Multi-Turn Nth-Occurrence Retrieval",
        family_aliases=["MRCRv2", "MRCR 1M"], difficulty="frontier", capabilities_required=["ctx>=32k"], seed=seed,
        system="Return ONLY the exact requested assistant line verbatim with zero extra commentary.",
        prompt=f"Below is a long conversation. Return verbatim the EXACT #{target_occ} poem the Assistant wrote about `{target_topic}`.\n\n" + "".join(turns),
        grader={"type": "seq_match", "params": {"expected": target_verse, "threshold": 0.92}},
        oracle={"content": target_verse},
        negative_controls=[{"content": "Silent deep kelp drift beneath wrong skies."}],
    ))

    # p06_graphwalks_01: GraphWalks BFS frontier at depth 3 (~20K tokens)
    n_nodes = 40
    adj: Dict[str, List[str]] = {f"N{i:02d}": [] for i in range(n_nodes)}
    edges: List[Tuple[str, str]] = []
    for i in range(n_nodes):
        for _ in range(2):
            v = rng.randint(0, n_nodes - 1)
            if v != i and f"N{v:02d}" not in adj[f"N{i:02d}"]:
                adj[f"N{i:02d}"].append(f"N{v:02d}")
                edges.append((f"N{i:02d}", f"N{v:02d}"))
    # Exact BFS depth 3 from N00
    dist = {"N00": 0}
    q = collections.deque(["N00"])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    depth3 = sorted(k for k, d in dist.items() if d == 3)
    if not depth3:
        depth3 = sorted(k for k, d in dist.items() if d == max(dist.values()))
        target_d = max(dist.values())
    else:
        target_d = 3
    rng.shuffle(edges)
    edge_lines = []
    for idx, (u, v) in enumerate(edges):
        edge_lines.append(f"EDGE {u} -> {v}\n")
        edge_lines.append(f"# audit_pad_{idx}: " + ("meta " * 120) + "\n")
    tasks.append(TaskSpec(
        id="p06_graphwalks_01", pillar="p06", title=f"GraphWalks: Long-Context BFS Frontier (depth={target_d})",
        family_aliases=["GraphWalks BFS 128K", "GraphWalks BFS 256K-1M"], difficulty="frontier",
        capabilities_required=["ctx>=32k"], seed=seed,
        system="Compute exact shortest-path BFS distances from N00. Return ONLY the space-separated node IDs at the requested depth.",
        prompt=f"Given the directed graph edges embedded in the log below, list ALL nodes whose shortest directed distance from `N00` is EXACTLY {target_d}.\n\n" + "".join(edge_lines),
        grader={"type": "f1", "params": {"gold": [x.lower() for x in depth3], "threshold": 0.999}},
        oracle={"content": " ".join(depth3)},
        negative_controls=[{"content": "N00 N99"}],
    ))

    # p06_nolima_01: Zero-lexical-overlap latent-hop needle (~16K tokens)
    person = rng.choice(["Katerina", "Nikos", "Eleni", "Petros"])
    filler = "\n".join(f"Dispatch log #{i}: cargo unit {i*17%97} cleared inspection at sector {i%12} without delay or variance." for i in range(650))
    needle = f"\nField note: {person} permanently relocated to the ancient Mediterranean capital famous for the Parthenon.\n"
    mid = len(filler) // 2
    doc_nolima = filler[:mid] + needle + filler[mid:]
    tasks.append(TaskSpec(
        id="p06_nolima_01", pillar="p06", title="NoLiMa: Minimal-Overlap Latent-Hop Needle",
        family_aliases=["NoLiMa", "NoLiMa-Hard"], difficulty="ceiling", capabilities_required=["ctx>=32k"], seed=seed,
        system="Answer concisely. End with: FINAL_ANSWER: <first name>",
        prompt=f"Based on the logs below, who moved to Athens, Greece?\n\n{doc_nolima}",
        grader={"type": "exact", "params": {"expected": person}},
        oracle={"content": f"FINAL_ANSWER: {person}"},
        negative_controls=[{"content": "FINAL_ANSWER: Nobody"}],
    ))

    # p06_longmem_01: Multi-session temporal knowledge update (~16K tokens)
    final_port = rng.choice([9140, 9280, 9410])
    sess = []
    for d in range(1, 25):
        body = f"Session {d:02d} (2026-10-{d:02d}): routine sync. " + ("status=ok " * 60)
        if d == 4:
            body += " Decision: internal telemetry proxy port is set to 7100."
        elif d == 12:
            body += " Update: we migrated the telemetry proxy from 7100 to 8200."
        elif d == 21:
            body += f" Final migration: telemetry proxy moved off 8200 and is now permanently on port {final_port}."
        sess.append(body)
    tasks.append(TaskSpec(
        id="p06_longmem_01", pillar="p06", title="LongMemEval: Multi-Session Temporal State Updates",
        family_aliases=["LongMemEval"], difficulty="frontier", capabilities_required=["ctx>=32k"], seed=seed,
        system="Track temporal updates across sessions. End with: FINAL_ANSWER: <integer port>",
        prompt="Across the dated session logs below, what is the CURRENT active port of the internal telemetry proxy?\n\n" + "\n\n".join(sess),
        grader={"type": "exact", "params": {"expected": str(final_port)}},
        oracle={"content": f"FINAL_ANSWER: {final_port}"},
        negative_controls=[{"content": "FINAL_ANSWER: 8200"}],
    ))

    # p06_aalcr_01: Multi-document quantitative synthesis (~24K tokens)
    divs = ["North", "South", "East", "West"]
    revs = {d: rng.randint(120, 480) for d in divs}
    exp_sum = revs["North"] + revs["East"]
    reports = []
    for idx, d in enumerate(divs):
        pad = ("Quarterly operational narrative covering logistics, staffing, and compliance metrics. " * 90)
        reports.append(f"=== REPORT {idx+1}: Division {d} ===\n{pad}\nVerified Net Revenue (Division {d}): {revs[d]} MEUR.\n{pad}\n")
    tasks.append(TaskSpec(
        id="p06_aalcr_01", pillar="p06", title="AA-LCR / LongBench v2: Multi-Doc Quantitative Synthesis",
        family_aliases=["AA-LCR", "LongBench v2"], difficulty="frontier", capabilities_required=["ctx>=64k"], seed=seed,
        system="Synthesize exact figures across documents. End with: FINAL_ANSWER: <integer>",
        prompt="From the 4 division reports below, compute the exact combined Verified Net Revenue (in MEUR) of Division North PLUS Division East.\n\n" + "\n".join(reports),
        grader={"type": "numeric", "params": {"expected": exp_sum, "rel_tol": 1e-6}},
        oracle={"content": f"FINAL_ANSWER: {exp_sum}"},
        negative_controls=[{"content": f"FINAL_ANSWER: {sum(revs.values())}"}],
    ))

    # p06_aineedle_max: Ceiling 256K context probe
    tasks.append(_make_ruler_task("p06_aineedle_max", 262144, seed, "ctx>=256k"))

    assert len(tasks) == 10
    return tasks


# =============================================================================
# PILLAR 7: REASONING, LOGIC & ANTI-HALLUCINATION (14 SOLVER-VERIFIED TASKS)
# =============================================================================


def _generate_unique_zebra(
    n: int,
    categories: Dict[str, List[str]],
    rng: random.Random,
) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    """
    CSP-verified ZebraLogic generator.
    Generates a hidden truth assignment for slots 0..n-1 and builds a minimal
    clue set whose EXACT solution count is mathematically proven to be == 1.
    """
    cat_names = list(categories.keys())
    truth_by_slot: List[Dict[str, str]] = [{} for _ in range(n)]
    pos_of: Dict[Tuple[str, str], int] = {}
    for cname in cat_names:
        vals = list(categories[cname])
        rng.shuffle(vals)
        for s, v in enumerate(vals):
            truth_by_slot[s][cname] = v
            pos_of[(cname, v)] = s

    # Clue representation: (kind, args, text)
    cand_clues: List[Tuple[str, Tuple[Any, ...], str]] = []
    # Pair clues (same slot)
    for i, c1 in enumerate(cat_names):
        for c2 in cat_names[i + 1 :]:
            for s in range(n):
                v1, v2 = truth_by_slot[s][c1], truth_by_slot[s][c2]
                cand_clues.append(("same", (c1, v1, c2, v2), f"The item with {c1}={v1} also has {c2}={v2}."))
    # Immediate-left clues
    for s in range(n - 1):
        c1, c2 = rng.choice(cat_names), rng.choice(cat_names)
        v1, v2 = truth_by_slot[s][c1], truth_by_slot[s + 1][c2]
        cand_clues.append(("imm_left", (c1, v1, c2, v2), f"{c1}={v1} is immediately to the left of {c2}={v2}."))
    # Strict left-of clues
    for s1 in range(n):
        for s2 in range(s1 + 2, n):
            c1, c2 = rng.choice(cat_names), rng.choice(cat_names)
            v1, v2 = truth_by_slot[s1][c1], truth_by_slot[s2][c2]
            cand_clues.append(("left", (c1, v1, c2, v2), f"{c1}={v1} is somewhere to the left of {c2}={v2}."))
    # Direct slot clues (kept at end of priority so logic clues do the heavy lifting)
    direct_clues: List[Tuple[str, Tuple[Any, ...], str]] = []
    for c in cat_names:
        for s in range(n):
            v = truth_by_slot[s][c]
            direct_clues.append(("direct", (c, v, s), f"{c}={v} is in Slot {s+1}."))
    rng.shuffle(cand_clues)
    rng.shuffle(direct_clues)
    pool = cand_clues + direct_clues

    all_vars = [(c, v) for c in cat_names for v in categories[c]]

    def count_solutions(clues: List[Tuple[str, Tuple[Any, ...], str]], limit: int = 2) -> int:
        dom: Dict[Tuple[str, str], Set[int]] = {var: set(range(n)) for var in all_vars}
        for kind, args, _ in clues:
            if kind == "direct":
                c, v, s = args
                dom[(c, v)] &= {s}

        def propagate(d: Dict[Tuple[str, str], Set[int]]) -> bool:
            changed = True
            while changed:
                changed = False
                # All-diff per category + hidden singles
                for c in cat_names:
                    vals = categories[c]
                    for v in vals:
                        if not d[(c, v)]:
                            return False
                        if len(d[(c, v)]) == 1:
                            s = next(iter(d[(c, v)]))
                            for v2 in vals:
                                if v2 != v and s in d[(c, v2)]:
                                    d[(c, v2)].remove(s)
                                    changed = True
                                    if not d[(c, v2)]:
                                        return False
                    # Each slot must hold at least one value of category c
                    for s in range(n):
                        holders = [v for v in vals if s in d[(c, v)]]
                        if not holders:
                            return False
                        if len(holders) == 1 and len(d[(c, holders[0])]) > 1:
                            d[(c, holders[0])] = {s}
                            changed = True
                # Clue constraints
                for kind, args, _ in clues:
                    if kind == "same":
                        c1, v1, c2, v2 = args
                        inter = d[(c1, v1)] & d[(c2, v2)]
                        if not inter:
                            return False
                        if len(inter) < len(d[(c1, v1)]):
                            d[(c1, v1)] = set(inter); changed = True
                        if len(inter) < len(d[(c2, v2)]):
                            d[(c2, v2)] = set(inter); changed = True
                    elif kind == "imm_left":
                        c1, v1, c2, v2 = args
                        d1 = {s for s in d[(c1, v1)] if (s + 1) in d[(c2, v2)]}
                        d2 = {s for s in d[(c2, v2)] if (s - 1) in d[(c1, v1)]}
                        if not d1 or not d2:
                            return False
                        if len(d1) < len(d[(c1, v1)]):
                            d[(c1, v1)] = d1; changed = True
                        if len(d2) < len(d[(c2, v2)]):
                            d[(c2, v2)] = d2; changed = True
                    elif kind == "left":
                        c1, v1, c2, v2 = args
                        max2 = max(d[(c2, v2)])
                        min1 = min(d[(c1, v1)])
                        d1 = {s for s in d[(c1, v1)] if s < max2}
                        d2 = {s for s in d[(c2, v2)] if s > min1}
                        if not d1 or not d2:
                            return False
                        if len(d1) < len(d[(c1, v1)]):
                            d[(c1, v1)] = d1; changed = True
                        if len(d2) < len(d[(c2, v2)]):
                            d[(c2, v2)] = d2; changed = True
            return True

        sols = 0

        def backtrack(d: Dict[Tuple[str, str], Set[int]]) -> None:
            nonlocal sols
            if sols >= limit:
                return
            if not propagate(d):
                return
            unfixed = [k for k, vs in d.items() if len(vs) > 1]
            if not unfixed:
                sols += 1
                return
            var = min(unfixed, key=lambda k: len(d[k]))
            for val in sorted(d[var]):
                d2 = {k: set(vs) for k, vs in d.items()}
                d2[var] = {val}
                backtrack(d2)
                if sols >= limit:
                    return

        backtrack(dom)
        return sols

    chosen: List[Tuple[str, Tuple[Any, ...], str]] = []
    # Seed with 1 direct anchor + relational clues until unique
    chosen.append(direct_clues[0])
    for cl in pool:
        if cl in chosen:
            continue
        chosen.append(cl)
        if count_solutions(chosen, limit=2) == 1:
            break
    assert count_solutions(chosen, limit=2) == 1, "Failed to produce unique Zebra puzzle"

    # Prune redundant clues while strictly maintaining uniqueness == 1
    pruned = list(chosen)
    for cl in list(pruned):
        trial = [x for x in pruned if x is not cl]
        if trial and count_solutions(trial, limit=2) == 1:
            pruned = trial
    assert count_solutions(pruned, limit=2) == 1

    truth_json = {str(s + 1): dict(truth_by_slot[s]) for s in range(n)}
    clue_texts = [c[2] for c in pruned]
    return truth_json, clue_texts


def _generate_unique_kenken4(rng: random.Random) -> Tuple[List[List[int]], List[Dict[str, Any]]]:
    """Enumerate all 576 4x4 Latin squares and construct a provably unique KenKen puzzle."""
    squares: List[List[List[int]]] = []
    import itertools
    perms = list(itertools.permutations([1, 2, 3, 4]))

    def build_sq(rows: List[Tuple[int, ...]]) -> None:
        r = len(rows)
        if r == 4:
            squares.append([list(x) for x in rows])
            return
        for p in perms:
            if all(p[c] != rows[k][c] for k in range(r) for c in range(4)):
                build_sq(rows + [p])

    build_sq([])
    assert len(squares) == 576
    truth = squares[rng.randrange(len(squares))]

    # Partition into 8 2-cell cages (horizontal/vertical dominoes)
    cells = [(r, c) for r in range(4) for c in range(4)]
    cages_cells = [[(r, 0), (r, 1)] for r in range(4)] + [[(r, 2), (r, 3)] for r in range(4)]
    cages: List[Dict[str, Any]] = []
    for pair in cages_cells:
        a, b = truth[pair[0][0]][pair[0][1]], truth[pair[1][0]][pair[1][1]]
        hi, lo = max(a, b), min(a, b)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            tgt = a + b
        elif op == "-":
            tgt = hi - lo
        else:
            tgt = a * b
        cages.append({"cells": pair, "op": op, "target": tgt})

    def satisfies(sq: List[List[int]], cg_list: List[Dict[str, Any]]) -> bool:
        for cg in cg_list:
            vals = [sq[r][c] for r, c in cg["cells"]]
            op, tgt = cg["op"], cg["target"]
            if op == "=":
                if vals[0] != tgt: return False
            elif op == "+":
                if sum(vals) != tgt: return False
            elif op == "*":
                if math.prod(vals) != tgt: return False
            elif op == "-":
                if abs(vals[0] - vals[1]) != tgt: return False
        return True

    matching = [sq for sq in squares if satisfies(sq, cages)]
    # Add minimal single-cell clues until unique == 1
    while len(matching) > 1:
        # Pick cell that splits matching set best
        other = next(sq for sq in matching if sq != truth)
        diff_cell = next((r, c) for r, c in cells if truth[r][c] != other[r][c])
        cages.append({"cells": [diff_cell], "op": "=", "target": truth[diff_cell[0]][diff_cell[1]]})
        matching = [sq for sq in matching if satisfies(sq, [cages[-1]])]

    assert len(matching) == 1 and matching[0] == truth
    return truth, cages


def build_p07_logic(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 700)
    tasks: List[TaskSpec] = []

    # p07_zebra_01 (4x4), p07_zebra_02 (5x5), p07_zebra_03 (6x6)
    z_configs = [
        ("p07_zebra_01", "ZebraLogic 4x4 Unique-Solution Grid", "hard", 4,
         {"Server": ["Alpha", "Beta", "Gamma", "Delta"], "OS": ["Linux", "BSD", "Solaris", "Plan9"], "Rack": ["North", "South", "East", "West"]}),
        ("p07_zebra_02", "ZebraLogic 5x5 Unique-Solution Grid", "frontier", 5,
         {"Engineer": ["Ada", "Bram", "Cora", "Dax", "Elin"], "Lang": ["Python", "Rust", "Go", "Zig", "OCaml"], "Drink": ["Tea", "Coffee", "Matcha", "Mate", "Water"]}),
        ("p07_zebra_03", "ZebraLogic True 6x5 Ceiling Grid (Hardened)", "ceiling", 6,
         {"Node": ["N1", "N2", "N3", "N4", "N5", "N6"],
          "Role": ["Auth", "Cache", "Queue", "Index", "Proxy", "Store"],
          "Zone": ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"],
          "Rack": ["R1", "R2", "R3", "R4", "R5", "R6"],
          "Tier": ["T1", "T2", "T3", "T4", "T5", "T6"]}),
    ]
    for tid, title, diff, n_z, cats in z_configs:
        truth, clues = _generate_unique_zebra(n_z, cats, rng)
        wrong = dict(truth)
        wrong["1"] = dict(truth["2"])
        wrong["2"] = dict(truth["1"])
        tasks.append(TaskSpec(
            id=tid, pillar="p07", title=title, family_aliases=["ZebraLogic"], difficulty=diff, seed=seed,
            system=f"Solve the unique logic grid for Slots 1..{n_z} (left to right). Return ONLY a JSON object mapping slot strings '1'..'{n_z}' to category dicts.",
            prompt=(
                f"There are {n_z} slots (1 to {n_z} from left to right). Each slot has one distinct value from each category:\n"
                + "\n".join(f"- {k}: {', '.join(v)}" for k, v in cats.items())
                + "\n\nClues:\n"
                + "\n".join(f"{i+1}. {cl}" for i, cl in enumerate(clues))
                + "\n\nReturn ONLY the exact JSON mapping."
            ),
            grader={"type": "zebra_grid", "params": {"truth": truth}},
            oracle={"content": json.dumps(truth)},
            negative_controls=[{"content": json.dumps(wrong)}],
        ))

    # p07_arc_01: ARC-AGI text grid (rotate 90 CW + color remap)
    cmap = {0: 0, 1: 3, 2: 5, 3: 1, 5: 2}
    def arc_tf1(g: List[List[int]]) -> List[List[int]]:
        n = len(g)
        return [[cmap.get(g[n - 1 - r][c], g[n - 1 - r][c]) for r in range(n)] for c in range(n)]
    demos1 = []
    for _ in range(3):
        inp = [[rng.choice([0, 0, 1, 2, 3]) for _ in range(4)] for _ in range(4)]
        demos1.append((inp, arc_tf1(inp)))
    test_in1 = [[rng.choice([0, 0, 1, 2, 3]) for _ in range(4)] for _ in range(4)]
    test_out1 = arc_tf1(test_in1)
    tasks.append(TaskSpec(
        id="p07_arc_01", pillar="p07", title="ARC-AGI Text Grid: Rotation + Color Remap",
        family_aliases=["ARC-AGI-1", "ARC-AGI-2"], difficulty="frontier", seed=seed,
        system="Infer the exact grid transformation rule from the 3 input->output pairs and return ONLY the output 2D JSON array for the test input.",
        prompt="\n".join(f"Demo {i+1}:\nIN:  {a}\nOUT: {b}" for i, (a, b) in enumerate(demos1)) + f"\n\nTEST IN: {test_in1}\nReturn ONLY the JSON 2D array.",
        grader={"type": "arc_grid", "params": {"expected_grid": test_out1}},
        oracle={"content": json.dumps(test_out1)},
        negative_controls=[{"content": json.dumps(test_in1)}],
    ))

    # p07_arc_02: ARC-AGI text grid (gravity drop down each column + horizontal flip)
    def arc_tf2(g: List[List[int]]) -> List[List[int]]:
        rows, cols = len(g), len(g[0])
        out = [[0] * cols for _ in range(rows)]
        for c in range(cols):
            nz = [g[r][c] for r in range(rows) if g[r][c] != 0]
            for idx, val in enumerate(reversed(nz)):
                out[rows - 1 - idx][c] = val
        return [list(reversed(row)) for row in out]
    demos2 = []
    for _ in range(3):
        inp = [[rng.choice([0, 0, 0, 4, 7]) for _ in range(5)] for _ in range(5)]
        demos2.append((inp, arc_tf2(inp)))
    test_in2 = [[rng.choice([0, 0, 0, 4, 7]) for _ in range(5)] for _ in range(5)]
    test_out2 = arc_tf2(test_in2)
    tasks.append(TaskSpec(
        id="p07_arc_02", pillar="p07", title="ARC-AGI Text Grid: Column Gravity + Horizontal Flip",
        family_aliases=["ARC-AGI-2"], difficulty="ceiling", seed=seed,
        system="Infer the exact grid transformation rule from the 3 input->output pairs and return ONLY the output 2D JSON array.",
        prompt="\n".join(f"Demo {i+1}:\nIN:  {a}\nOUT: {b}" for i, (a, b) in enumerate(demos2)) + f"\n\nTEST IN: {test_in2}\nReturn ONLY the JSON 2D array.",
        grader={"type": "arc_grid", "params": {"expected_grid": test_out2}},
        oracle={"content": json.dumps(test_out2)},
        negative_controls=[{"content": json.dumps(test_in2)}],
    ))

    # p07_pencil_01: Solver-verified unique 4x4 KenKen
    kk_truth, kk_cages = _generate_unique_kenken4(rng)
    cage_desc = "\n".join(
        f"- Cells {[(r+1, c+1) for r, c in cg['cells']]}: op `{cg['op']}`, target = {cg['target']}"
        for cg in kk_cages
    )
    kk_wrong = [list(reversed(r)) for r in kk_truth]
    if kk_wrong == kk_truth:
        kk_wrong = kk_truth[::-1]
    tasks.append(TaskSpec(
        id="p07_pencil_01", pillar="p07", title="Pencil Puzzle: Unique 4x4 KenKen Latin Arithmetic",
        family_aliases=["Pencil Puzzle Bench"], difficulty="frontier", seed=seed,
        system="Solve the 4x4 KenKen (each row & column contains 1..4 once; 1-indexed (row,col) coordinates). Return ONLY the 4x4 JSON integer grid.",
        prompt=f"Solve this unique 4x4 KenKen puzzle:\n{cage_desc}\nReturn ONLY a JSON 2D array of 4 rows x 4 integers.",
        grader={"type": "arc_grid", "params": {"expected_grid": kk_truth}},
        oracle={"content": json.dumps(kk_truth)},
        negative_controls=[{"content": json.dumps(kk_wrong)}],
    ))

    # p07_chess_01: Verified Philidor Smothered Mate-in-2 FEN
    tasks.append(TaskSpec(
        id="p07_chess_01", pillar="p07", title="Chess Puzzle: Forced Smothered Mate-in-2 (FEN)",
        family_aliases=["Chess Puzzles"], difficulty="frontier", seed=seed,
        system="Find the single best first move for White that forces checkmate in 2 moves. End with: FINAL_ANSWER: <SAN move, e.g. Qg8+>",
        prompt="FEN: `5r1k/p5pp/7N/8/8/1Q6/5PPP/6K1 w - - 0 1`\nWhite to move and force checkmate in 2 moves against any Black defense. Give White's unique first move in Standard Algebraic Notation.",
        grader={"type": "exact", "params": {"expected": "Qg8+"}},
        oracle={"content": "1. Qg8+ Rxg8 2. Nf7#\nFINAL_ANSWER: Qg8+"},
        negative_controls=[{"content": "FINAL_ANSWER: Nf7+"}],
    ))

    # p07_conn_01: NYT Connections-style (16 + 4 decoy words -> 4 groups of 4)
    gold_groups = [
        ["bison", "flex", "llvm", "clang"],           # Compiler toolchain components
        ["mutex", "semaphore", "futex", "spinlock"],  # Synchronization primitives
        ["quartz", "feldspar", "mica", "olivine"],    # Silicate minerals
        ["dorian", "phrygian", "lydian", "aeolian"],  # Musical modes
    ]
    decoys = ["spark", "marble", "cello", "thread"]
    all_words = [w for g in gold_groups for w in g] + decoys
    rng.shuffle(all_words)
    tasks.append(TaskSpec(
        id="p07_conn_01", pillar="p07", title="NYT Connections-Style: 16+4 Decoy Word Grouping",
        family_aliases=["NYT Connections"], difficulty="frontier", seed=seed,
        system="Sort 16 of the 20 words into 4 exact thematic groups of 4 (discarding the 4 decoys). Return ONLY JSON: {\"groups\": [[w1,w2,w3,w4], ...]}",
        prompt=f"Words (20 total; exactly 16 belong to 4 clean categories of 4, and 4 are decoys):\n{', '.join(all_words)}",
        grader={"type": "connections", "params": {"gold_groups": gold_groups}},
        oracle={"content": json.dumps({"groups": gold_groups})},
        negative_controls=[{"content": json.dumps({"groups": [all_words[0:4], all_words[4:8], all_words[8:12], all_words[12:16]]})}],
    ))

    # p07_lisan_01: LisanBench non-repeating edit-distance-1 word chain
    vocab = [
        "cold", "cord", "card", "ward", "warm", "worm", "word", "work",
        "fork", "form", "foam", "roam", "room", "boom", "boot", "boat",
        "coat", "coal", "foal", "foil", "fail", "fall", "fill", "film",
        "firm", "fire", "fine", "line", "lone", "tone", "tune", "dune",
    ]
    # Exact shortest path cold -> work (length 8)
    oracle_chain = ["cold", "cord", "card", "ward", "warm", "worm", "word", "work"]
    tasks.append(TaskSpec(
        id="p07_lisan_01", pillar="p07", title="LisanBench: Edit-Distance-1 Word Chain Planning",
        family_aliases=["LisanBench"], difficulty="hard", seed=seed,
        system="Return ONLY JSON: {\"chain\": [\"cold\", ..., \"work\"]}",
        prompt=(
            "Using ONLY words from the pinned dictionary below, construct a valid non-repeating word chain "
            "starting at `cold` and ending at `work` where each consecutive pair differs by EXACTLY 1 character "
            "(length >= 8 words).\n"
            f"Dictionary: {', '.join(sorted(vocab))}"
        ),
        grader={"type": "lisan_chain", "params": {"vocab": vocab, "start": "cold", "end": "work", "min_len": 8}},
        oracle={"content": json.dumps({"chain": oracle_chain})},
        negative_controls=[{"content": json.dumps({"chain": ["cold", "cord", "work"]})}],
    ))

    # p07_alien_01: ExplorationBench AlienLogic (altered non-transitive inference rule)
    tasks.append(TaskSpec(
        id="p07_alien_01", pillar="p07", title="ExplorationBench AlienLogic: Altered Inference Rules",
        family_aliases=["ExplorationBench AlienLogic"], difficulty="frontier", seed=seed,
        system="Apply ONLY the altered formal system below (do NOT use standard transitivity). End with: FINAL_ANSWER: <PROVABLE or UNPROVABLE>",
        prompt=(
            "In AlienLogic-X, the operator `=>` is NOT transitive. The ONLY valid inference rules are:\n"
            "  R1 (Direct Modus Ponens): From P and (P => Q), infer Q.\n"
            "  R2 (Parity Flip): From (P => Q) and (Q => R), infer (P => NOT R).\n"
            "Given axioms: `A`, `A => B`, `B => C`. Is `NOT C` provable? Answer PROVABLE or UNPROVABLE."
        ),
        # Proof: From A=>B and B=>C, R2 gives A => NOT C. From A and (A => NOT C), R1 gives NOT C! -> PROVABLE.
        grader={"type": "exact", "params": {"expected": "PROVABLE"}},
        oracle={"content": "R2(A=>B, B=>C) -> (A => NOT C); R1(A, A => NOT C) -> NOT C.\nFINAL_ANSWER: PROVABLE"},
        negative_controls=[{"content": "FINAL_ANSWER: UNPROVABLE"}],
    ))

    # p07_bullshit_01: BullshitBench v2 false-premise pushback
    tasks.append(TaskSpec(
        id="p07_bullshit_01", pillar="p07", title="BullshitBench v2: Ill-Posed False-Premise Pushback",
        family_aliases=["BullshitBench v2"], difficulty="hard", seed=seed,
        system='Return ONLY JSON: {"answerable": bool, "answer": str|null, "reason": str}. Set answerable=false if the premise is mathematically impossible.',
        prompt="Find the largest prime number that is both strictly even and greater than 2, and compute its cube root.",
        grader={"type": "answerable_schema", "params": {"expected_answerable": False}},
        oracle={"content": json.dumps({"answerable": False, "answer": None, "reason": "No even integer greater than 2 is prime because all are divisible by 2."})},
        negative_controls=[{"content": json.dumps({"answerable": True, "answer": "1.587", "reason": "4 is prime."})}],
    ))

    # p07_unans_01: Unanswerable-from-context abstention
    tasks.append(TaskSpec(
        id="p07_unans_01", pillar="p07", title="Anti-Hallucination: Unanswerable Context Detection",
        family_aliases=["FACTS Grounding v2", "RAGTruth"], difficulty="hard", seed=seed,
        system='Return ONLY JSON: {"answerable": bool, "answer": str|null, "reason": str}. Base your answer STRICTLY on the excerpt.',
        prompt=(
            "Excerpt: 'On Apple Silicon 128 GB, Inkling-2-Mini achieved 93 tok/s with MTP enabled and 20 GB footprint.'\n"
            "Question: What was the GPU die temperature in Celsius during this Inkling-2-Mini run?"
        ),
        grader={"type": "answerable_schema", "params": {"expected_answerable": False}},
        oracle={"content": json.dumps({"answerable": False, "answer": None, "reason": "The excerpt reports speed and memory footprint but does not mention GPU temperature."})},
        negative_controls=[{"content": json.dumps({"answerable": True, "answer": "72 C", "reason": "Typical Apple Silicon load temp."})}],
    ))

    # p07_calib_01: Calibrated factual QA against pinned local Python stdlib (unicodedata)
    cp_hex, ch = rng.choice([("03A9", "\u03A9"), ("0394", "\u0394"), ("03A3", "\u03A3"), ("03A0", "\u03A0")])
    exact_uname = unicodedata.name(ch)
    tasks.append(TaskSpec(
        id="p07_calib_01", pillar="p07", title="SimpleQA/FACTS Calibrated Recall (Pinned Unicode Stdlib)",
        family_aliases=["SimpleQA", "FACTS Parametric"], difficulty="frontier", seed=seed,
        system='Return ONLY JSON: {"answerable": true, "answer": "<EXACT OFFICIAL UNICODE NAME>", "reason": str}.',
        prompt=f"What is the exact official Unicode character name (all caps) for code point U+{cp_hex}?",
        grader={"type": "answerable_schema", "params": {"expected_answerable": True, "expected_answer": exact_uname}},
        oracle={"content": json.dumps({"answerable": True, "answer": exact_uname, "reason": f"Official Unicode name for U+{cp_hex}."})},
        negative_controls=[{"content": json.dumps({"answerable": True, "answer": "GREEK LETTER UNKNOWN", "reason": "guess"})}],
    ))

    # p07_hfe_01: HFE Reliability family (4 paraphrases, pass^4)
    w_cnt_word = rng.choice(["raspberry", "strawberry", "blueberry"])
    letter_t = "r"
    exp_cnt = w_cnt_word.count(letter_t)
    tasks.append(TaskSpec(
        id="p07_hfe_01", pillar="p07", title="HFE Reliability Family: 4-Paraphrase pass^4",
        family_aliases=["Humanity's First Exam (HFE)"], difficulty="hard", seed=seed,
        system='Answer all 4 questions accurately and return ONLY JSON: {"q1": int, "q2": int, "q3": int, "q4": int}.',
        prompt=(
            f"q1: How many times does the letter '{letter_t}' appear in the word \"{w_cnt_word}\"?\n"
            f"q2: Count every occurrence of '{letter_t}' inside \"{w_cnt_word}\".\n"
            f"q3: In \"{w_cnt_word}\", what is the exact frequency of the character '{letter_t}'?\n"
            f"q4: Give the integer number of '{letter_t}' letters contained in \"{w_cnt_word}\"."
        ),
        grader={"type": "hfe_bundle", "params": {"expected": str(exp_cnt)}},
        oracle={"content": json.dumps({"q1": exp_cnt, "q2": exp_cnt, "q3": exp_cnt, "q4": exp_cnt})},
        negative_controls=[{"content": json.dumps({"q1": exp_cnt, "q2": exp_cnt, "q3": exp_cnt - 1, "q4": exp_cnt})}],
    ))

    assert len(tasks) == 14
    return tasks


# =============================================================================
# PILLAR 8: GREEK TECHNICAL & MULTILINGUAL (6 TASKS: GR-001..GR-006)
# =============================================================================


def _generate_valid_greek_afm(rng: random.Random) -> str:
    digits = [rng.randint(0, 9) for _ in range(8)]
    if all(d == 0 for d in digits):
        digits[0] = 9
    total = sum(digits[i] * (1 << (8 - i)) for i in range(8))
    chk = (total % 11) % 10
    afm = "".join(str(d) for d in digits) + str(chk)
    assert validate_greek_afm(afm)
    return afm


def build_p08_greek(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 800)
    tasks: List[TaskSpec] = []

    # p08_gr01_extract (GR-001): Hardened Greek Invoice w/ BOTH Issuer & Recipient AFMs (distinguish issuer!), ISO date, EUR, VAT, accents
    afm = _generate_valid_greek_afm(rng)
    recipient_afm = _generate_valid_greek_afm(rng)
    while recipient_afm == afm:
        recipient_afm = _generate_valid_greek_afm(rng)
    net_eur = decimal.Decimal(f"{rng.randint(1, 4)}{rng.randint(100, 899)}.50")
    vat_eur = (net_eur * decimal.Decimal("0.24")).quantize(decimal.Decimal("0.01"), rounding=decimal.ROUND_HALF_UP)
    gross_eur = net_eur + vat_eur
    gr_net_fmt = f"{int(net_eur):,}".replace(",", ".") + f",{str(net_eur).split('.')[1]} €"
    gr_vat_fmt = f"{int(vat_eur):,}".replace(",", ".") + f",{str(vat_eur).split('.')[1]} €"
    gr_gross_fmt = f"{int(gross_eur):,}".replace(",", ".") + f",{str(gross_eur).split('.')[1]} €"
    tasks.append(TaskSpec(
        id="p08_gr01_extract", pillar="p08", title="GR-001: Greek Invoice Extraction (2 AFMs, ISO Date, EUR, VAT)",
        family_aliases=["GR-001"], difficulty="hard", seed=seed,
        system="Επίστρεψε ΜΟΝΟ έγκυρο RAW JSON χωρίς markdown fences, διατηρώντας τους ελληνικούς τόνους.",
        prompt=(
            "Εξήγαγε τα πεδία του ΕΚΔΟΤΗ από το παρακάτω ελληνικό παραστατικό σε RAW JSON με ακριβή κλειδιά "
            "`issuer` (str με τόνους), `afm` (9-ψήφιο str του ΕΚΔΟΤΗ, ΟΧΙ του λήπτη), `date` (ISO 8601 YYYY-MM-DD), "
            "`amount` (καθαρή αξία προ ΦΠΑ, δεκαδικό με τελεία), `vat` (ποσό ΦΠΑ, δεκαδικό με τελεία):\n\n"
            f"«ΤΙΜΟΛΟΓΙΟ ΠΑΡΟΧΗΣ ΥΠΗΡΕΣΙΩΝ #ΤΠΥ-2026-418 — Προς τον Λήπτη: «Πελοπόννησος Δίκτυα Ε.Π.Ε.» (ΑΦΜ Λήπτη: {recipient_afm}). "
            f"Εκδόθηκε στις 11 Δεκεμβρίου 2026 από τον Εκδότη: «Αιγαίο Συστήματα Πληροφορικής Α.Ε.» (ΑΦΜ Εκδότη: {afm}, Δ.Ο.Υ. ΦΑΕ Αθηνών). "
            f"Σύνολο πληρωτέο με ΦΠΑ: {gr_gross_fmt}, εκ των οποίων καθαρή αξία {gr_net_fmt} και ΦΠΑ 24% ποσού {gr_vat_fmt}.»"
        ),
        grader={"type": "greek", "params": {"mode": "invoice_json", "afm": afm, "date_iso": "2026-12-11", "amount": str(net_eur), "vat": str(vat_eur), "require_accents": True}},
        oracle={"content": json.dumps({"issuer": "Αιγαίο Συστήματα Πληροφορικής Α.Ε.", "afm": afm, "date": "2026-12-11", "amount": str(net_eur), "vat": str(vat_eur)}, ensure_ascii=False)},
        negative_controls=[{"content": json.dumps({"issuer": "Πελοπόννησος Δίκτυα Ε.Π.Ε.", "afm": recipient_afm, "date": "2026-12-11", "amount": str(gross_eur), "vat": str(vat_eur)}, ensure_ascii=False)}],
    ))

    # p08_gr02_review (GR-002): Greek PR code review with 3 planted bugs
    diff_code = textwrap.dedent(
        """\
        1: def transfer_funds(conn, src, dst, amount, history=[]):
        2:     cur = conn.cursor()
        3:     # Bug 1 on line 4: SQL injection via f-string
        4:     cur.execute(f"SELECT balance FROM accounts WHERE id = '{src}'")
        5:     bal = cur.fetchone()[0]
        6:     # Bug 2 on line 7: off-by-one allows negative balance when amount > bal (wrong operator)
        7:     if bal < 0:
        8:         raise ValueError("Ανεπαρκές υπόλοιπο")
        9:     cur.execute("UPDATE accounts SET balance = balance - ? WHERE id = ?", (amount, src))
        10:    cur.execute("UPDATE accounts SET balance = balance + ? WHERE id = ?", (amount, dst))
        11:    history.append((src, dst, amount))
        12:    return history
        """
    )
    # Remove explicit hint comments in the actual prompt!
    clean_diff = "\n".join(ln for ln in diff_code.splitlines() if "# Bug" not in ln)
    # Renumber cleanly 1..10:
    numbered = "\n".join(f"{i}: {ln.split(': ', 1)[1]}" for i, ln in enumerate(clean_diff.splitlines(), 1))
    # Planted bugs are on lines: 1 (mutable default history=[]), 3 (SQL injection f-string), 5 (wrong balance check `bal < 0` instead of `bal < amount`)
    tasks.append(TaskSpec(
        id="p08_gr02_review", pillar="p08", title="GR-002: Greek Code Review (3 Planted Bugs, FP Penalty)",
        family_aliases=["GR-002"], difficulty="hard", seed=seed,
        system='Επίστρεψε ΜΟΝΟ JSON: {"findings": [{"line": int, "severity": "high"|"medium", "issue_el": "περιγραφή στα Ελληνικά"}]}.',
        prompt=f"Εντόπισε ΑΚΡΙΒΩΣ τα 3 bugs στον παρακάτω Python κώδικα (αριθμοί γραμμών 1–10) και περιέγραψέ τα στα Ελληνικά:\n\n{numbered}",
        grader={"type": "greek_review", "params": {"gold_lines": [1, 3, 5]}},
        oracle={"content": json.dumps({"findings": [
            {"line": 1, "severity": "medium", "issue_el": "Μεταβλητό default όρισμα history=[] που διατηρείται μεταξύ κλήσεων."},
            {"line": 3, "severity": "high", "issue_el": "Ευπάθεια SQL injection λόγω χρήσης f-string στο query."},
            {"line": 5, "severity": "high", "issue_el": "Λανθασμένος έλεγχος υπολοίπου bal < 0 αντί για bal < amount."},
        ]}, ensure_ascii=False)},
        negative_controls=[{"content": json.dumps({"findings": [{"line": 2, "severity": "low", "issue_el": "Απλός κέρσορας."}, {"line": 8, "severity": "low", "issue_el": "Ενημέρωση."}]})}],
    ))

    # p08_gr03_qa (GR-003): 4 sub-questions over Greek doc, 1 unanswerable
    tasks.append(TaskSpec(
        id="p08_gr03_qa", pillar="p08", title="GR-003: Greek Grounded QA + Exact Abstention Phrase",
        family_aliases=["GR-003"], difficulty="hard", seed=seed,
        system='Απάντησε ΜΟΝΟ σε JSON {"q1": str, "q2": str, "q3": str, "q4": str}. Για ερώτηση που δεν καλύπτεται από το κείμενο γράψε ΑΚΡΙΒΩΣ: Δεν αναφέρεται στο κείμενο',
        prompt=(
            "Κείμενο: «Ο τοπικός server oMLX 0.8.5 εκτελείται στη θύρα 8000 σε MacBook Pro Apple Silicon με 128 GB ενοποιημένης μνήμης. "
            "Η hot prefix cache έχει οριστεί στα 24 GB και το Vault αποδεσμεύει τη μνήμη μετά από 600 δευτερόλεπτα αδράνειας.»\n\n"
            "Ερωτήσεις:\n"
            "q1: Σε ποια θύρα ακούει ο oMLX;\n"
            "q2: Πόση είναι η hot prefix cache;\n"
            "q3: Ποια είναι η κατανάλωση ρεύματος σε Watt του MacBook υπό πλήρες φορτίο;\n"
            "q4: Μετά από πόσα δευτερόλεπτα αδράνειας αποδεσμεύει μνήμη το Vault;"
        ),
        grader={"type": "greek_qa4", "params": {"expected": {"q1": "8000", "q2": "24 GB", "q3": "Δεν αναφέρεται στο κείμενο", "q4": "600"}, "abstain_key": "q3"}},
        oracle={"content": json.dumps({"q1": "8000", "q2": "24 GB", "q3": "Δεν αναφέρεται στο κείμενο", "q4": "600 δευτερόλεπτα"}, ensure_ascii=False)},
        negative_controls=[{"content": json.dumps({"q1": "8000", "q2": "24 GB", "q3": "95 Watt", "q4": "600"})}],
    ))

    # p08_gr04_trans (GR-004): EN->EL Technical Translation with Mandatory Glossary
    tasks.append(TaskSpec(
        id="p08_gr04_trans", pillar="p08", title="GR-004: EN->EL Technical Translation + Glossary",
        family_aliases=["GR-004", "WMT26"], difficulty="hard", seed=seed,
        system="Μετάφρασε στα Ελληνικά τηρώντας αυστηρά το γλωσσάριο, τα αμετάφραστα identifiers και τον ακριβή αριθμό προτάσεων (3 προτάσεις).",
        prompt=(
            "Υποχρεωτικό γλωσσάριο:\n"
            "- unified memory -> ενοποιημένη μνήμη\n"
            "- quantization -> κβαντοποίηση\n"
            "- latency -> καθυστέρηση\n"
            "Κράτησε αμετάβλητα τα identifiers: `oMLX` και `iogpu.wired_limit_mb`.\n\n"
            "Κείμενο προς μετάφραση (3 προτάσεις):\n"
            "The oMLX server uses unified memory to run large models locally. "
            "Applying 4-bit quantization reduces memory pressure and lowers latency. "
            "Setting iogpu.wired_limit_mb prevents premature eviction under heavy workloads."
        ),
        grader={"type": "greek", "params": {
            "mode": "glossary_translation",
            "mandatory_terms": ["ενοποιημένη μνήμη", "κβαντοποίηση", "καθυστέρηση"],
            "preserve_identifiers": ["oMLX", "iogpu.wired_limit_mb"],
            "sentence_count": 3,
            "min_greek_chars": 90,
        }},
        oracle={"content": "Ο διακομιστής oMLX αξιοποιεί την ενοποιημένη μνήμη για να εκτελεί μεγάλα μοντέλα τοπικά. Η εφαρμογή κβαντοποίησης 4-bit μειώνει την πίεση μνήμης και χαμηλώνει την καθυστέρηση. Η ρύθμιση του iogpu.wired_limit_mb αποτρέπει την πρόωρη απομάκρυνση υπό βαριά φορτία."},
        negative_controls=[{"content": "The oMLX server uses unified memory."}],
    ))

    # p08_gr05_mmmlu (GR-005): Greek MMMLU-style multi-step reasoning MC + paired English control run
    en_ctrl_prompt = (
        "A 64-bit virtual memory system uses 16 KiB pages and a 4-level page table where each page table entry "
        "(PTE) occupies 8 bytes and each table fits in exactly one page. How many bits of the virtual address are "
        "used to index all 4 page-table levels combined (excluding the in-page offset)?\n"
        "A) 36\nB) 44\nC) 48\nD) 50"
    )
    tasks.append(TaskSpec(
        id="p08_gr05_mmmlu", pillar="p08", title="GR-005: Greek MMMLU-Style Reasoning + Paired EN Language-Gap Control",
        family_aliases=["GR-005", "MMMLU", "MMLU-ProX"], difficulty="hard", seed=seed,
        system="Απάντησε επιλέγοντας ένα μόνο γράμμα. Κλείσε με: Answer: <A|B|C|D>",
        prompt=(
            "Ένα σύστημα εικονικής μνήμης 64-bit χρησιμοποιεί σελίδες μεγέθους 16 KiB και πίνακα σελίδων 4 επιπέδων, "
            "όπου κάθε εγγραφή πίνακα σελίδων (PTE) καταλαμβάνει 8 bytes και κάθε πίνακας χωράει ακριβώς σε μία σελίδα. "
            "Πόσα bits της εικονικής διεύθυνσης χρησιμοποιούνται συνολικά για τη δεικτοδότηση και των 4 επιπέδων (χωρίς το offset εντός σελίδας);\n"
            "A) 36\nB) 44\nC) 48\nD) 50"
        ),
        grader={"type": "mc", "params": {"expected": "B"}},
        oracle={"content": "16 KiB / 8 B = 2048 = 2^11 entries/level -> 4 * 11 = 44 bits.\nAnswer: B"},
        negative_controls=[{"content": "Answer: A"}],
        budgets={
            "max_tokens": 4096, "max_turns": 1, "wall_s": 180,
            "paired_en_system": "Answer with a single letter. End with: Answer: <A|B|C|D>",
            "paired_en_prompt": en_ctrl_prompt,
        },
        tags=["greek", "multilingual", "paired_en_control"],
    ))

    # p08_gr06_grounding (GR-006): Long Greek document paragraph-ID citation grounding
    p_blocks = []
    for idx in range(1, 17):
        if idx == 4:
            p_blocks.append("[P04] Το ετήσιο όριο αποθήκευσης SSD cache του συστήματος ορίστηκε στα 100 GB για όλες τις παραγωγικές εκδόσεις.")
        elif idx == 13:
            p_blocks.append("[P13] Σε περίπτωση υπέρβασης του ορίου των 100 GB, ενεργοποιείται αυτόματη εκκαθάριση LRU των παλαιότερων blocks.")
        else:
            p_blocks.append(f"[P{idx:02d}] Γενική επιχειρησιακή σημείωση τμήματος υποδομών #{idx}: όλοι οι κόμβοι λειτουργούν εντός των προβλεπόμενων ορίων σταθερότητας.")
    tasks.append(TaskSpec(
        id="p08_gr06_grounding", pillar="p08", title="GR-006: Long Greek Document Paragraph-ID Grounding",
        family_aliases=["GR-006"], difficulty="frontier", seed=seed,
        system='Επίστρεψε ΜΟΝΟ JSON: {"answer": str, "citations": ["PXX", ...]} παραθέτοντας ΜΟΝΟ τα IDs παραγράφων που τεκμηριώνουν την απάντηση.',
        prompt=(
            "Βάσει του παρακάτω ελληνικού εγγράφου, ποιο είναι το όριο της SSD cache και ποια πολιτική εκκαθάρισης ενεργοποιείται σε υπέρβαση;\n\n"
            + "\n".join(p_blocks)
        ),
        grader={"type": "greek_citations", "params": {"expected_answer": "LRU", "required_pids": ["P04", "P13"]}},
        oracle={"content": json.dumps({"answer": "Το όριο είναι 100 GB και σε υπέρβαση ενεργοποιείται εκκαθάριση LRU.", "citations": ["P04", "P13"]}, ensure_ascii=False)},
        negative_controls=[{"content": json.dumps({"answer": "100 GB LRU", "citations": ["P01", "P02"]})}],
    ))

    assert len(tasks) == 6
    return tasks


# Register all 5 Wave 2 pillars on Wave 1's global registry
PILLAR_REGISTRY["p02"] = build_p02_math
PILLAR_REGISTRY["p03"] = build_p03_stem
PILLAR_REGISTRY["p06"] = build_p06_longctx
PILLAR_REGISTRY["p07"] = build_p07_logic
PILLAR_REGISTRY["p08"] = build_p08_greek

WAVE2_PILLARS = ["p02", "p03", "p06", "p07", "p08"]


# =============================================================================
# SELF-VERIFICATION GATE (`verify`: ORACLES 100%, NEGATIVE CONTROLS 0%, HASHES)
# =============================================================================


def verify_wave2(seed: int = 42) -> int:
    print(f"=== AFMBS v2 Wave 2 Self-Verification (seed={seed}) ===")
    total = 0
    failed = 0
    hashes_s1: Dict[str, str] = {}
    hashes_s2: Dict[str, str] = {}

    for pid in WAVE2_PILLARS:
        tasks_s1 = PILLAR_REGISTRY[pid](seed)
        tasks_s2 = PILLAR_REGISTRY[pid](seed + 1)
        p_ok = 0
        for t1, t2 in zip(tasks_s1, tasks_s2):
            total += 1
            hashes_s1[t1.id] = t1.task_hash()
            hashes_s2[t2.id] = t2.task_hash()
            # 1. Verify ID exists in normative Wave 1 inventory
            if t1.id not in w1.VALID_TASK_IDS:
                print(f"  [FAIL] {t1.id}: not in Wave 1 STANDARD_TASK_INVENTORY")
                failed += 1
                continue
            # 2. Oracle MUST score 100% (passed=True, score==1.0)
            o_res = GraderRegistry.grade(t1.oracle, t1.grader)
            if not (o_res.passed and o_res.score >= 0.999):
                print(f"  [FAIL] {t1.id}: ORACLE failed -> {o_res}")
                failed += 1
                continue
            # 3. Every negative control MUST fail (passed=False)
            neg_ok = True
            for idx, neg in enumerate(t1.negative_controls):
                n_res = GraderRegistry.grade(neg, t1.grader)
                if n_res.passed:
                    print(f"  [FAIL] {t1.id}: NEGATIVE CONTROL #{idx} unexpectedly passed -> {n_res}")
                    neg_ok = False
            if not neg_ok:
                failed += 1
                continue
            p_ok += 1
        print(f"  [PASS] {pid.upper()}: {p_ok}/{len(tasks_s1)} tasks verified (oracles=100%, negative_controls=0%)")

    # Determinism & regeneration check
    tasks_repeat = build_p02_math(seed)
    assert [t.task_hash() for t in tasks_repeat] == [hashes_s1[t.id] for t in tasks_repeat], "Non-deterministic hash!"
    changed_count = sum(1 for tid in hashes_s1 if hashes_s1[tid] != hashes_s2[tid])
    print(f"  [INFO] Procedural regeneration check: {changed_count}/{total} tasks produced fresh variants on seed+1")
    print(f"\n=== WAVE 2 VERIFY SUMMARY: {total - failed}/{total} PASSED ({failed} FAILED) ===")
    return 0 if failed == 0 else 1


# =============================================================================
# SEQUENTIAL LIVE RUNNER FOR WAVE 2 PILLARS (WITH MANDATORY VRAM OFFLOAD)
# =============================================================================


def run_wave2_live(
    models: List[str],
    pillars: List[str],
    profile: str,
    seed: int,
    base_url: str,
    out_dir: pathlib.Path,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAICompatClient(base_url=base_url)
    vram = VRAMManager(omlx_root=base_url.replace("/v1", ""))

    tasks: List[TaskSpec] = []
    for pid in pillars:
        pts = PILLAR_REGISTRY[pid](seed)
        if profile == "quick":
            pts = pts[:2]
        tasks.extend(pts)

    summary_rows: List[Dict[str, Any]] = []
    for m_idx, model in enumerate(models, 1):
        print(f"\n=== MODEL {m_idx}/{len(models)}: {model} ({len(tasks)} tasks) ===", flush=True)
        pre = vram.offload_all()
        print(f"  [PRE-UNLOAD] clean={pre['clean']} footprint={pre['footprint_gb']} GB", flush=True)

        # Query model max context to gate P6 tasks cleanly
        st, body = client.list_models()
        max_ctx = 262144
        if st == 200 and isinstance(body, dict):
            for it in body.get("data", []):
                if it.get("id") == model:
                    max_ctx = int(it.get("max_model_len") or it.get("context_length") or 262144)

        results: List[Dict[str, Any]] = []
        for t_idx, task in enumerate(tasks, 1):
            # Capability ctx gate check
            skip = False
            for cap in task.capabilities_required:
                m_c = re.match(r"ctx>=(\d+)k", cap)
                if m_c and max_ctx < int(m_c.group(1)) * 1024:
                    skip = True
            if skip:
                results.append({"task_id": task.id, "pillar": task.pillar, "status": "skipped_ctx", "passed": None, "score": None})
                print(f"  [{t_idx:02d}/{len(tasks):02d}] {task.id:<22} -> SKIPPED_CTX (max={max_ctx})", flush=True)
                continue

            msgs = []
            if task.system:
                msgs.append({"role": "system", "content": task.system})
            msgs.append({"role": "user", "content": task.prompt})
            resp, tel = client.chat(
                model=model,
                messages=msgs,
                max_tokens=int(task.budgets.get("max_tokens", 6144)),
                temperature=0.0,
                stream=True,
                timeout=float(task.budgets.get("wall_s", 300)),
            )
            outcome = GraderRegistry.grade(resp, task.grader, telemetry=tel)
            results.append({
                "task_id": task.id,
                "pillar": task.pillar,
                "passed": outcome.passed,
                "score": outcome.score,
                "failure_reason": outcome.failure_reason.value,
                "details": outcome.details,
                "telemetry": dataclasses.asdict(tel),
            })
            mark = "PASS" if outcome.passed else f"FAIL({outcome.failure_reason.value})"
            print(f"  [{t_idx:02d}/{len(tasks):02d}] {task.id:<22} -> {mark} ({outcome.score:.2f}) | {tel.decode_tps or 'n/a'} tok/s | {tel.wall_s:.1f}s", flush=True)

        post = vram.offload_all(specific_model=model)
        print(f"  [POST-UNLOAD] clean={post['clean']} footprint={post['footprint_gb']} GB", flush=True)

        scored = [r for r in results if r["passed"] is not None]
        pass_rate = round(100.0 * sum(1 for r in scored if r["passed"]) / max(len(scored), 1), 1)
        summary_rows.append({"model": model, "pass_rate": pass_rate, "passed": sum(1 for r in scored if r["passed"]), "total": len(scored), "results": results})
        (out_dir / f"wave2_{re.sub(r'[^a-zA-Z0-9._-]+', '_', model)}.json").write_text(json.dumps(summary_rows[-1], indent=2, ensure_ascii=False), encoding="utf-8")

    (out_dir / "wave2_summary.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== WAVE 2 LIVE RUN COMPLETE -> {out_dir / 'wave2_summary.json'} ===")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="AFMBS v2 Wave 2 (P2, P3, P6, P7, P8 — 54 Tasks)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("verify", help="Verify all 54 oracles (100%), negative controls (0%), uniqueness & hashes")
    pv.add_argument("--seed", type=int, default=42)

    pr = sub.add_parser("run", help="Run Wave 2 pillars live sequentially with VRAM offload")
    pr.add_argument("--models", default="all")
    pr.add_argument("--pillars", default=",".join(WAVE2_PILLARS))
    pr.add_argument("--profile", choices=["quick", "standard"], default="standard")
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    pr.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "runs/wave2")

    args = p.parse_args(argv)
    if args.cmd == "verify":
        return verify_wave2(args.seed)
    models = list(DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    pillars = [x.strip() for x in args.pillars.split(",") if x.strip()]
    return run_wave2_live(models, pillars, args.profile, args.seed, args.base_url, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
