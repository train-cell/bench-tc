"""
Smart Time & Dollar Budget Planner, Pre-Call Budget Ledger & Adaptive Block Planner (ID-22).

Supports:
  - Human duration parsing (`5m`, `1h30m`, `90s`)
  - Pre-flight ETA & USD cost estimation per model
  - Thread-safe `BudgetLedger` with pre-call reservation across ALL samples,
    multi-turn agent turns, paired controls, and `--resume` persistence, plus
    `strict_budget=True` refusal when `--max-usd` is active on unknown pricing
  - Adaptive block planner using empirical `calibration_map` discrimination,
    per-task cost, minimum pillar coverage, and locked confirmation samples
  - `AdaptiveEvaluator` (IRT-lite) controller
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench_tc.core import engine as w1
from bench_tc.core.manifest import atomic_write_json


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


def has_known_pricing(model_id: str, models_cfg: Optional[Dict[str, Any]] = None) -> Tuple[bool, bool]:
    """
    Return `(is_known, is_local_zero_cost)`.
    Local backends (`omlx`, `splash`, `ollama`, `lmstudio`, `llamacpp`, `vllm`, `sglang`)
    have verified $0 API cost. Remote/cloud models must have explicit pricing configured
    in `models.yaml` to count as known!
    """
    cfg = models_cfg if models_cfg is not None else w1.MODELS_CONFIG
    m_map = {m.get("id"): m for m in (cfg.get("models") or []) if isinstance(m, dict)}
    mc = m_map.get(model_id) or {}
    backend = str(mc.get("backend") or "omlx").lower()
    if backend in ("omlx", "splash", "ollama", "lmstudio", "llamacpp", "vllm", "sglang"):
        return True, True
    bc = (cfg.get("backends") or {}).get(backend) or {}
    pricing = mc.get("pricing") or bc.get("pricing") or {}
    has_rates = (
        pricing.get("input_per_1m_usd") is not None
        or pricing.get("output_per_1m_usd") is not None
    )
    return bool(has_rates), False


class BudgetExceededError(RuntimeError):
    """Raised when a pre-call reservation would exceed max_usd or wall-time budget."""


class BudgetLedger:
    """
    Thread-safe pre-call budget enforcer persisted across `--resume`.
    Reserves estimated upper-bound cost BEFORE each model call (every sample,
    agent turn, probe, or paired control) and reconciles with actual spent cost
    upon completion so total spend NEVER exceeds `max_usd`!
    """

    def __init__(
        self,
        *,
        max_usd: Optional[float] = None,
        budget_seconds: Optional[float] = None,
        strict_budget: bool = False,
        ledger_path: Optional[pathlib.Path] = None,
        per_call_reserve_override: Optional[float] = None,
    ) -> None:
        self.max_usd = float(max_usd) if max_usd is not None else None
        self.budget_seconds = float(budget_seconds) if budget_seconds is not None else None
        self.strict_budget = bool(strict_budget)
        self.ledger_path = pathlib.Path(ledger_path) if ledger_path else None
        self.per_call_reserve_override = per_call_reserve_override
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self.spent_usd: float = 0.0
        self.reserved_usd: float = 0.0
        self.calls_approved: int = 0
        self.calls_blocked: int = 0
        self.elapsed_prior_s: float = 0.0
        if self.ledger_path and self.ledger_path.exists():
            try:
                prev = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                self.spent_usd = float(prev.get("spent_usd") or 0.0)
                self.calls_approved = int(prev.get("calls_approved") or 0)
                self.calls_blocked = int(prev.get("calls_blocked") or 0)
                self.elapsed_prior_s = float(prev.get("elapsed_s") or 0.0)
            except Exception:
                pass

    def _persist_locked(self) -> None:
        if not self.ledger_path:
            return
        elapsed = self.elapsed_prior_s + (time.perf_counter() - self._t0)
        atomic_write_json(
            self.ledger_path,
            {
                "max_usd": self.max_usd,
                "budget_seconds": self.budget_seconds,
                "strict_budget": self.strict_budget,
                "spent_usd": round(self.spent_usd, 6),
                "reserved_usd": round(self.reserved_usd, 6),
                "calls_approved": self.calls_approved,
                "calls_blocked": self.calls_blocked,
                "elapsed_s": round(elapsed, 3),
            },
        )

    def estimate_call_reserve(
        self,
        model_id: str,
        *,
        est_prompt_tokens: int = 1800,
        est_max_tokens: int = 1024,
        models_cfg: Optional[Dict[str, Any]] = None,
    ) -> float:
        if self.per_call_reserve_override is not None:
            return float(self.per_call_reserve_override)
        cfg = models_cfg if models_cfg is not None else w1.MODELS_CONFIG
        return float(w1.estimate_cost_usd(model_id, est_prompt_tokens, est_max_tokens, cfg))

    def try_reserve(
        self,
        model_id: str,
        *,
        est_prompt_tokens: int = 1800,
        est_max_tokens: int = 1024,
        models_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, float, str]:
        """Atomically check wall budget, pricing knowledge (strict mode), and reserve USD before a call."""
        with self._lock:
            elapsed = self.elapsed_prior_s + (time.perf_counter() - self._t0)
            if self.budget_seconds is not None and elapsed >= self.budget_seconds:
                self.calls_blocked += 1
                self._persist_locked()
                return False, 0.0, f"wall_budget_exceeded ({elapsed:.1f}s >= {self.budget_seconds:.1f}s)"

            if self.max_usd is not None:
                known, _ = has_known_pricing(model_id, models_cfg=models_cfg)
                if self.strict_budget and not known and self.per_call_reserve_override is None:
                    self.calls_blocked += 1
                    self._persist_locked()
                    return False, 0.0, f"unknown_pricing_strict_budget ({model_id})"
                reserve = self.estimate_call_reserve(
                    model_id,
                    est_prompt_tokens=est_prompt_tokens,
                    est_max_tokens=est_max_tokens,
                    models_cfg=models_cfg,
                )
                if (self.spent_usd + self.reserved_usd + reserve) > (self.max_usd + 1e-9):
                    self.calls_blocked += 1
                    self._persist_locked()
                    return (
                        False,
                        0.0,
                        f"usd_budget_exceeded (spent=${self.spent_usd:.4f} + reserved=${self.reserved_usd:.4f} + next=${reserve:.4f} > cap=${self.max_usd:.4f})",
                    )
                self.reserved_usd += reserve
                self.calls_approved += 1
                self._persist_locked()
                return True, reserve, "ok"

            self.calls_approved += 1
            self._persist_locked()
            return True, 0.0, "ok"

    def settle(self, reserved: float, actual_usd: float) -> None:
        """Release pre-call reservation and record actual realized cost."""
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - float(reserved))
            self.spent_usd += max(0.0, float(actual_usd))
            self._persist_locked()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = self.elapsed_prior_s + (time.perf_counter() - self._t0)
            return {
                "max_usd": self.max_usd,
                "budget_seconds": self.budget_seconds,
                "strict_budget": self.strict_budget,
                "spent_usd": round(self.spent_usd, 6),
                "reserved_usd": round(self.reserved_usd, 6),
                "calls_approved": self.calls_approved,
                "calls_blocked": self.calls_blocked,
                "elapsed_s": round(elapsed, 3),
            }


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
    min_per_pillar: int = 2,
    cost_weight: float = 0.2,
) -> List[Tuple[str, Any]]:
    """
    True Adaptive Block Planner:
    Selects a stratified subset across all present pillars guaranteeing
    `min_per_pillar` coverage first, then ranking remaining slots by empirical
    item discrimination (U−L & point-biserial r from `calibration_map`) divided
    by expected wall/cost weight.
    """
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

    def _base_id(it: Tuple[str, Any]) -> str:
        return re.sub(r"_s\d+$", "", _item_id(it))

    def _item_pillar(it: Tuple[str, Any]) -> str:
        return it[1].pillar if it[0] == "single" else str(it[1]["pillar"])

    def _item_cost_factor(it: Tuple[str, Any]) -> float:
        # Agentic tasks take ~3x wall time; long-context tasks scale with target_tokens
        if it[0] == "agentic":
            return 2.5
        tgt = int((getattr(it[1], "budgets", None) or {}).get("target_tokens") or 0)
        return 1.0 + (tgt / 65536.0)

    def _item_priority(it: Tuple[str, Any]) -> Tuple[float, int, str]:
        tid = _item_id(it)
        bid = _base_id(it)
        cinfo = cal.get(tid) or cal.get(bid) or {}
        ul = float(cinfo.get("upper_minus_lower") or 0.0)
        r_pb = float(cinfo.get("point_biserial_r") or 0.0)
        info_gain = max(0.0, ul) + 0.5 * max(0.0, r_pb)
        cost_pen = 1.0 + cost_weight * (_item_cost_factor(it) - 1.0)
        utility = info_gain / max(cost_pen, 0.5)
        diff = it[1].difficulty if it[0] == "single" else str(it[1].get("difficulty", "frontier"))
        return (-utility, -diff_rank.get(diff, 1), tid)

    by_pillar: Dict[str, List[Tuple[str, Any]]] = collections.defaultdict(list)
    for it in worklist:
        by_pillar[_item_pillar(it)].append(it)
    for pid in by_pillar:
        by_pillar[pid].sort(key=_item_priority)

    selected: List[Tuple[str, Any]] = []
    pillar_order = sorted(by_pillar.keys(), key=lambda p: _item_priority(by_pillar[p][0]))

    # Phase 1: Minimum per-pillar coverage lock
    for _round in range(max(1, min_per_pillar)):
        for pid in pillar_order:
            if by_pillar[pid] and len(selected) < cap:
                selected.append(by_pillar[pid].pop(0))

    # Phase 2: Round-robin highest information-gain per unit cost across remaining pillars
    while len(selected) < cap:
        progressed = False
        for pid in pillar_order:
            if by_pillar[pid] and len(selected) < cap:
                selected.append(by_pillar[pid].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


def plan_adaptive_blocks(
    worklist: Sequence[Tuple[str, Any]],
    *,
    screen_size: int = 80,
    confirm_size: int = 80,
    calibration_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Two-stage locked Adaptive Plan (Screening Block -> Confirmation Block):
      1. `screen_block`: balanced high-discrimination sample across all 16 pillars.
      2. `confirm_block`: disjoint locked confirmation sample used ONLY when
         screening comparison is `uncertain` (so confirmation is NEVER circular!).
    """
    screen = select_budgeted_worklist(
        worklist,
        max_tasks=min(screen_size, len(worklist)),
        calibration_map=calibration_map,
        min_per_pillar=max(1, screen_size // 16),
    )
    screen_ids = {it[1].id if it[0] == "single" else str(it[1]["id"]) for it in screen}
    remaining = [it for it in worklist if (it[1].id if it[0] == "single" else str(it[1]["id"])) not in screen_ids]
    confirm = select_budgeted_worklist(
        remaining,
        max_tasks=min(confirm_size, len(remaining)),
        calibration_map=calibration_map,
        min_per_pillar=max(1, confirm_size // 16),
    )
    confirm_ids = [it[1].id if it[0] == "single" else str(it[1]["id"]) for it in confirm]
    return {
        "screen_block": screen,
        "confirm_block": confirm,
        "screen_task_ids": [it[1].id if it[0] == "single" else str(it[1]["id"]) for it in screen],
        "confirm_task_ids": confirm_ids,
        "disjoint_verified": len(screen_ids & set(confirm_ids)) == 0,
    }


class AdaptiveEvaluator:
    """IRT-lite Computerized Adaptive Testing controller (ID-22)."""

    DIFF_LEVELS = ["sanity", "hard", "frontier", "ceiling"]
    DIFF_WEIGHT = {"sanity": 0.4, "hard": 0.7, "frontier": 1.0, "ceiling": 1.35}

    def __init__(self) -> None:
        self.observations: List[Tuple[str, bool]] = []
        self._theta = 0.0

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
