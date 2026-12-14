"""
Engine Micro-Profiler (`bench-tc micro-profile`, ID-09).

Extracts deep inference-engine & hardware behavior from saved task telemetry:
  - Inter-Token Latency (ITL) p50 / p95 / p99 & stutter rate
  - Cold-Cache vs Warm-Prefix TTFT speedup factor
  - Thermal Throttling Drift (last 15-25% decode tok/s vs first 15-25%)
  - Energy Efficiency (Joules per solved task)
"""
from __future__ import annotations

import json
import pathlib
import statistics
from typing import Any, Dict, List, Optional


def _med(vals: List[float]) -> Optional[float]:
    return round(float(statistics.median(vals)), 3) if vals else None


def compute_micro_profile(task_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [t for t in task_rows if t.get("pass_at_1") is not None]
    itl50 = [float(t["itl_ms_p50"]) for t in scored if t.get("itl_ms_p50") is not None]
    itl95 = [float(t["itl_ms_p95"]) for t in scored if t.get("itl_ms_p95") is not None]
    itl99 = [float(t["itl_ms_p99"]) for t in scored if t.get("itl_ms_p99") is not None]
    stutter_tasks = sum(1 for t in scored if int(t.get("stutter_count") or 0) > 0)
    stutter_rate = round(100.0 * stutter_tasks / max(len(scored), 1), 2)

    # Cold-cache vs warm-prefix TTFT
    cold_ttfts = [float(t["ttft_s"]) for t in scored if t.get("ttft_s") is not None and float(t.get("prefix_cache_hit_rate") or 0.0) < 0.05]
    warm_ttfts = [float(t["ttft_s"]) for t in scored if t.get("ttft_s") is not None and float(t.get("prefix_cache_hit_rate") or 0.0) >= 0.25]
    cold_med = _med(cold_ttfts)
    warm_med = _med(warm_ttfts)
    cache_speedup = round(cold_med / warm_med, 2) if (cold_med and warm_med and warm_med > 1e-4) else None

    # Thermal throttling drift: compare first slice vs last slice decode_tps
    tps_seq = [float(t["decode_tps"]) for t in scored if t.get("decode_tps") is not None and float(t["decode_tps"]) > 0]
    drift_pct: Optional[float] = None
    throttled = False
    if len(tps_seq) >= 6:
        k = max(2, len(tps_seq) // 4)
        early = sum(tps_seq[:k]) / k
        late = sum(tps_seq[-k:]) / k
        drift_pct = round(100.0 * (late - early) / max(early, 1e-6), 2)
        throttled = drift_pct <= -8.0

    # Energy efficiency: Joules per solved task
    energies = [float(t["energy_joules"]) for t in scored if t.get("energy_joules") is not None and float(t["energy_joules"]) > 0]
    solved_n = sum(1 for t in scored if float(t["pass_at_1"]) >= 1.0)
    tot_j = round(sum(energies), 2) if energies else None
    j_per_solved = round(tot_j / solved_n, 2) if (tot_j is not None and solved_n > 0) else None

    return {
        "scored_tasks": len(scored),
        "itl_ms_p50_median": _med(itl50),
        "itl_ms_p95_median": _med(itl95),
        "itl_ms_p99_median": _med(itl99),
        "stutter_task_rate_pct": stutter_rate,
        "cold_ttft_p50_s": cold_med,
        "warm_ttft_p50_s": warm_med,
        "prefix_cache_speedup_x": cache_speedup,
        "thermal_drift_pct": drift_pct,
        "thermal_throttled": throttled,
        "total_energy_joules": tot_j,
        "joules_per_solved_task": j_per_solved,
    }


def cmd_micro_profile(run_path: pathlib.Path, out_path: Optional[pathlib.Path] = None) -> int:
    p = pathlib.Path(run_path)
    if p.is_dir():
        p = p / "results.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    lines = ["# bench-tc Engine Micro-Profile", ""]
    for mr in doc.get("models") or []:
        mp = compute_micro_profile(mr.get("tasks") or [])
        print(
            f"[MICRO-PROFILE] {mr['model']}: ITL p50/p95/p99={mp['itl_ms_p50_median']}/{mp['itl_ms_p95_median']}/{mp['itl_ms_p99_median']}ms | "
            f"cache_speedup={mp['prefix_cache_speedup_x']}x | thermal_drift={mp['thermal_drift_pct']}% (throttled={mp['thermal_throttled']}) | "
            f"J/solved={mp['joules_per_solved_task']}"
        )
        lines.append(f"## `{mr['model']}`")
        for k, v in mp.items():
            lines.append(f"- **{k}:** `{v}`")
        lines.append("")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines), encoding="utf-8")
    return 0
