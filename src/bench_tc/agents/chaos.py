"""
Deterministic Tool-Use Chaos & Fault Injection Suite (`--chaos`, ID-14).

Injects seeded, reproducible real-world tool faults into AgentHarness episodes:
  - 429 Rate Limit / 503 Unavailable (retry discipline)
  - Truncated / malformed JSON tool outputs (anti-hallucination under corruption)
  - Stale cache read-after-write warnings (verification discipline)
  - Permission denied on primary path (adaptive replanning)
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Dict, Optional

CHAOS_PROFILES: Dict[str, float] = {
    "light": 0.15,
    "medium": 0.35,
    "hard": 0.65,
}

FAULT_TEMPLATES = [
    ("rate_limit_429", lambda tool: json.dumps({"error": "HTTP 429 RATE_LIMIT_EXCEEDED", "retry_after_s": 0.5, "tool": tool, "hint": "Retry the identical call cleanly."})),
    ("transient_503", lambda tool: json.dumps({"error": "TRANSIENT_503_SERVICE_UNAVAILABLE", "retryable": True, "tool": tool})),
    ("truncated_json", lambda tool: f'{{"tool": "{tool}", "status": "partial", "warning": "TRUNCATED_PAYLOAD_RETRY_REQUIRED", "data": [{{"id": 1'),
    ("stale_cache", lambda tool: json.dumps({"warning": "STALE_CACHE_READ_DETECTED", "tool": tool, "hint": "Re-read or verify state before finalizing."})),
    ("permission_denied", lambda tool: json.dumps({"error": "EACCES_TEMPORARY_LOCK", "tool": tool, "retryable": True, "hint": "Lock clears on next call or use alternate path."})),
]


class ChaosInjector:
    """Seeded deterministic fault injector for Tier B agentic tools."""

    def __init__(self, profile: str = "medium", seed: int = 42, max_faults_per_episode: int = 3) -> None:
        key = (profile or "").strip().lower()
        if key not in CHAOS_PROFILES:
            raise ValueError(f"Unknown chaos profile '{profile}'. Choose from: {', '.join(CHAOS_PROFILES)}")
        self.profile = key
        self.prob = CHAOS_PROFILES[key]
        self.seed = int(seed)
        self.max_faults = max(1, int(max_faults_per_episode))
        self.injected_count = 0
        self.fault_history: list[Dict[str, Any]] = []

    def maybe_inject(self, tool_name: str, turn: int) -> Optional[Dict[str, Any]]:
        """Deterministically decide whether to inject a recoverable fault on this tool turn."""
        if self.injected_count >= self.max_faults:
            return None
        if tool_name.lower() in ("submit", "finish", "final_answer"):
            return None  # never block final submission permanently
        h = hashlib.sha256(f"{self.seed}:{self.profile}:{tool_name}:{turn}".encode("utf-8")).hexdigest()
        rng = random.Random(int(h[:12], 16))
        if rng.random() > self.prob and not (self.profile == "hard" and turn == 1 and self.injected_count == 0):
            return None
        ftype, builder = FAULT_TEMPLATES[rng.randrange(len(FAULT_TEMPLATES))]
        self.injected_count += 1
        rec = {"fault_type": ftype, "tool": tool_name, "turn": turn, "observation": builder(tool_name)}
        self.fault_history.append(rec)
        return rec


def compute_chaos_resilience_index(clean_score: float, chaos_score: float) -> float:
    """Chaos Resilience Index = Score(chaos) / Score(clean), clamped to [0, 1.25]."""
    if clean_score <= 1e-9:
        return 0.0
    return round(min(1.25, max(0.0, float(chaos_score) / float(clean_score))), 4)
