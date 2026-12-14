"""
Smart Time & Dollar Budget Planner + IRT-lite Adaptive Evaluator (ID-22).

Supports:
  - Human duration parsing (`5m`, `1h30m`, `90s`)
  - Pre-flight ETA & USD cost estimation per model
  - Stratified high-discrimination task selection within a time or dollar budget
  - AdaptiveEvaluator (IRT-lite) that dynamically promotes/demotes difficulty
    to estimate composite score in ~3x fewer tasks
"""
from __future__ import annotations

import collections
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench_tc.core import engine as w1


def parse_duration_seconds(spec: Any) -> float:
    """Parse duration strings like '5m', '1h30m', '90s', '2.5m' into seconds."""
    if isinstance(spec, (int, float)):
        return max(1.0, float(spec))
    s = str(spec or "").strip().lower()
    if not s:
        raise ValueError("Empty duration string")
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return max(1.0, float(s))
    total = 0.0
    matched = False
    for val_s, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|m|min|mins|s|sec|secs)", s):
        matched = True
        v = float(val_s)
        if unit.startswith("h"):
            total += v * 3600.0
        elif unit.startswith("m"):
            total += v * 60.0
        else:
            total += v
    if not matched or total <= 0:
        raise ValueError(f"Invalid duration '{spec}'. Examples: 90s, 5m, 1h30m.")
    return total


def estimate_run_budget(
    worklist: Sequence[Tuple[str, Any]],
    model: str,
    *,
    decode_tps: float = 55.0,
    ttft_s: float = 0.6,
    samples: int = 1,
) -> Dict[str, Any]:
    """Estimate wall seconds and USD cost for a worklist before running."""
    single_n = sum(1 for k, _ in worklist if k == "single")
    agent_n = sum(1 for k, _ in worklist if k == "agentic")
    # Conservative empirical averages: single ~900 out tokens / 1400 in tokens; agentic ~4 turns
    avg_single_in, avg_single_out = 1800, 750
    avg_agent_in, avg_agent_out = 6500, 1800
    tot_in = (single_n * avg_single_in + agent_n * avg_agent_in) * max(1, samples)
    tot_out = (single_n * avg_single_out + agent_n * avg_agent_out) * max(1, samples)

    sec_single = ttft_s + (avg_single_out / max(decode_tps, 5.0))
    sec_agent = 4.0 * ttft_s + (avg_agent_out / max(decode_tps, 5.0)) + 2.5
    est_s = (single_n * sec_single + agent_n * sec_agent) * max(1, samples)
    est_usd = w1.estimate_cost_usd(model, tot_in, tot_out, w1.MODELS_CONFIG)
    return {
        "tasks": len(worklist),
        "single_tasks": single_n,
        "agentic_tasks": agent_n,
        "estimated_seconds": round(est_s, 1),
        "estimated_minutes": round(est_s / 60.0, 2),
        "estimated_cost_usd": round(est_usd, 4),
        "avg_sec_per_task": round(est_s / max(len(worklist), 1), 2),
        "avg_usd_per_task": round(est_usd / max(len(worklist), 1), 6),
    }


def select_budgeted_worklist(
    worklist: Sequence[Tuple[str, Any]],
    *,
    max_tasks: Optional[int] = None,
    budget_seconds: Optional[float] = None,
    max_usd: Optional[float] = None,
    model: str = "gpt-5.2",
    decode_tps: float = 55.0,
    calibration_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Tuple[str, Any]]:
    """Select a stratified subset across all pillars prioritizing high-discrimination (U-L) tasks."""
    if not worklist:
        return []
    est = estimate_run_budget(worklist, model, decode_tps=decode_tps)
    cap = len(worklist)
    if max_tasks is not None:
        cap = min(cap, max(1, int(max_tasks)))
    if budget_seconds is not None and est["avg_sec_per_task"] > 0:
        cap = min(cap, max(1, int(budget_seconds // est["avg_sec_per_task"])))
    if max_usd is not None and est["avg_usd_per_task"] > 0:
        cap = min(cap, max(1, int(max_usd // est["avg_usd_per_task"])))
    if cap >= len(worklist):
        return list(worklist)

    cal = calibration_map or {}
    diff_rank = {"ceiling": 3, "frontier": 2, "hard": 1, "sanity": 0}

    def _item_id(it: Tuple[str, Any]) -> str:
        return it[1].id if it[0] == "single" else str(it[1]["id"])

    def _item_pillar(it: Tuple[str, Any]) -> str:
        return it[1].pillar if it[0] == "single" else str(it[1]["pillar"])

    def _item_priority(it: Tuple[str, Any]) -> Tuple[float, int, str]:
        tid = _item_id(it)
        disc = float((cal.get(tid) or {}).get("upper_minus_lower") or 0.0)
        diff = it[1].difficulty if it[0] == "single" else str(it[1].get("difficulty", "frontier"))
        return (-disc, -diff_rank.get(diff, 1), tid)

    by_pillar: Dict[str, List[Tuple[str, Any]]] = collections.defaultdict(list)
    for it in worklist:
        by_pillar[_item_pillar(it)].append(it)
    for pid in by_pillar:
        by_pillar[pid].sort(key=_item_priority)

    # Round-robin across pillars (ordered by best top priority) to preserve 16-pillar stratification
    selected: List[Tuple[str, Any]] = []
    pillar_order = sorted(by_pillar.keys(), key=lambda p: _item_priority(by_pillar[p][0]))
    while len(selected) < cap:
        progressed = False
        for pid in pillar_order:
            if by_pillar[pid] and len(selected) < cap:
                selected.append(by_pillar[pid].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


class AdaptiveEvaluator:
    """IRT-lite Computerized Adaptive Testing controller (ID-22)."""

    DIFF_LEVELS = ["sanity", "hard", "frontier", "ceiling"]
    DIFF_WEIGHT = {"sanity": 0.4, "hard": 0.7, "frontier": 1.0, "ceiling": 1.35}

    def __init__(self) -> None:
        self.observations: List[Tuple[str, bool]] = []
        self._theta = 0.0  # latent ability logit

    def observe(self, difficulty: str, passed: bool) -> None:
        d = difficulty if difficulty in self.DIFF_WEIGHT else "frontier"
        self.observations.append((d, bool(passed)))
        b = {"sanity": -1.2, "hard": -0.3, "frontier": 0.4, "ceiling": 1.2}[d]
        p = 1.0 / (1.0 + math.exp(-(self._theta - b)))
        step = 0.7 / math.sqrt(len(self.observations))
        self._theta += step * ((1.0 if passed else 0.0) - p)

    def recommended_difficulty(self) -> str:
        if not self.observations:
            return "hard"
        recent = self.observations[-5:]
        rate = sum(1 for _, ok in recent if ok) / len(recent)
        if rate >= 0.80:
            return "ceiling"
        if rate >= 0.55:
            return "frontier"
        if rate >= 0.25:
            return "hard"
        return "sanity"

    def estimated_score(self) -> float:
        """Estimate 0–100 composite score from difficulty-weighted IRT observations."""
        if not self.observations:
            return 0.0
        num = sum(self.DIFF_WEIGHT[d] * (1.0 if ok else 0.0) for d, ok in self.observations)
        den = sum(self.DIFF_WEIGHT[d] for d, _ in self.observations)
        raw = 100.0 * num / max(den, 1e-6)
        irt_prob = 100.0 / (1.0 + math.exp(-self._theta))
        return round(0.6 * raw + 0.4 * irt_prob, 2)
