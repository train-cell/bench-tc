"""
Engine Micro-Profiler (`bench-tc micro-profile`, ID-09, v2).

Fixes all methodological audit issues:
  - Strictly distinguishes **pooled ITL p99** (across raw token gaps when stored)
    from **median-of-request ITL p99** (`itl_ms_p99_median`).
  - Strictly distinguishes host memory **process footprint / RSS** from discrete VRAM.
  - Unknown energy telemetry remains `None` (NEVER fabricated `0.0`).
  - NEVER claims `thermal_throttled=True` on mixed-pillar/heterogeneous workloads
    without either a constant workload (`constant_workload=True` or single homogeneous
    pillar) or an independent thermal sensor indicator!
  - Provides `compute_ab_alternation_speedup` for fixed-prompt A/B & B/A interleaved
    prefix-cache verification (eliminating order confounding).
"""
from __future__ import annotations

import json
import pathlib
import statistics
from typing import Any, Dict, List, Optional, Sequence


def _med(vals: List[float]) -> Optional[float]:
    return round(float(statistics.median(vals)), 3) if vals else None


def _linear_pct(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return round(s[0], 3)
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 3)


def compute_ab_alternation_speedup(
    cold_ttfts_ms: Sequence[float],
    warm_ttfts_ms: Sequence[float],
) -> Dict[str, Any]:
    """Paired A/B & B/A fixed-prompt prefix-cache speedup summary."""
    c_med = _linear_pct(cold_ttfts_ms, 50)
    w_med = _linear_pct(warm_ttfts_ms, 50)
    speedup = round(c_med / w_med, 3) if (c_med and w_med and w_med > 1e-4) else None
    return {
        "n_cold": len(cold_ttfts_ms),
        "n_warm": len(warm_ttfts_ms),
        "cold_ttft_p50_ms": c_med,
        "warm_ttft_p50_ms": w_med,
        "fixed_prompt_cache_speedup_x": speedup,
    }


def compute_micro_profile(
    task_rows: List[Dict[str, Any]],
    *,
    constant_workload: Optional[bool] = None,
    thermal_indicator_elevated: Optional[bool] = None,
) -> Dict[str, Any]:
    scored = [t for t in task_rows if t.get("pass_at_1") is not None]
    itl50 = [float(t["itl_ms_p50"]) for t in scored if t.get("itl_ms_p50") is not None]
    itl95 = [float(t["itl_ms_p95"]) for t in scored if t.get("itl_ms_p95") is not None]
    itl99 = [float(t["itl_ms_p99"]) for t in scored if t.get("itl_ms_p99") is not None]
    pooled_raw_itl: List[float] = []
    for t in scored:
        raw_gaps = t.get("itl_ms")
        if isinstance(raw_gaps, list):
            pooled_raw_itl.extend(float(g) for g in raw_gaps if isinstance(g, (int, float)))

    stutter_tasks = sum(1 for t in scored if int(t.get("stutter_count") or 0) > 0)
    stutter_rate = round(100.0 * stutter_tasks / max(len(scored), 1), 2)

    # Cold-cache vs warm-prefix TTFT (labeled observational unless fixed-prompt A/B paired)
    cold_ttfts = [float(t["ttft_s"]) for t in scored if t.get("ttft_s") is not None and float(t.get("prefix_cache_hit_rate") or 0.0) < 0.05]
    warm_ttfts = [float(t["ttft_s"]) for t in scored if t.get("ttft_s") is not None and float(t.get("prefix_cache_hit_rate") or 0.0) >= 0.25]
    cold_med = _med(cold_ttfts)
    warm_med = _med(warm_ttfts)
    cache_speedup = round(cold_med / warm_med, 2) if (cold_med and warm_med and warm_med > 1e-4) else None

    # Thermal throttling guard: NEVER declare throttling on mixed-pillar workloads without constant workload or thermal sensor!
    unique_pillars = {str(t.get("pillar") or "") for t in scored if t.get("pillar")}
    is_homogeneous = constant_workload if constant_workload is not None else (len(unique_pillars) <= 1)

    tps_seq = [float(t["decode_tps"]) for t in scored if t.get("decode_tps") is not None and float(t["decode_tps"]) > 0]
    drift_pct: Optional[float] = None
    throttled = False
    thermal_verdict = "insufficient_samples"
    if len(tps_seq) >= 6:
        k = max(2, len(tps_seq) // 4)
        early = sum(tps_seq[:k]) / k
        late = sum(tps_seq[-k:]) / k
        drift_pct = round(100.0 * (late - early) / max(early, 1e-6), 2)
        if not is_homogeneous and not thermal_indicator_elevated:
            throttled = False
            thermal_verdict = "inconclusive_mixed_workload"
        elif drift_pct <= -8.0:
            throttled = True
            thermal_verdict = (
                "confirmed_thermal_throttling"
                if thermal_indicator_elevated
                else "drift_observed_constant_workload"
            )
        else:
            throttled = False
            thermal_verdict = "stable"

    # Memory metric separation: RSS / footprint vs discrete VRAM
    rss_vals = [float(t["peak_rss_gb"]) for t in scored if t.get("peak_rss_gb") and float(t["peak_rss_gb"]) > 0]
    fp_vals = [float(t["peak_footprint_gb"]) for t in scored if t.get("peak_footprint_gb") and float(t["peak_footprint_gb"]) > 0]

    # Energy efficiency: unknown stays None (NEVER fabricated 0.0)
    energies = [float(t["energy_joules"]) for t in scored if t.get("energy_joules") is not None and float(t["energy_joules"]) > 0]
    solved_n = sum(1 for t in scored if float(t["pass_at_1"]) >= 1.0 - 1e-9)
    tot_j = round(sum(energies), 2) if energies else None
    j_per_solved = round(tot_j / solved_n, 2) if (tot_j is not None and solved_n > 0) else None

    return {
        "scored_tasks": len(scored),
        "itl_ms_p50_median": _med(itl50),
        "itl_ms_p95_median": _med(itl95),
        "itl_ms_p99_median": _med(itl99),
        "itl_ms_p99_pooled": _linear_pct(pooled_raw_itl, 99) if pooled_raw_itl else None,
        "itl_aggregation_note": "itl_ms_p99_median is median-of-request p99; itl_ms_p99_pooled pools raw token gaps when recorded.",
        "stutter_task_rate_pct": stutter_rate,
        "cold_ttft_p50_s": cold_med,
        "warm_ttft_p50_s": warm_med,
        "prefix_cache_speedup_x": cache_speedup,
        "prefix_cache_method": "observational_cross_task" if cache_speedup is not None else "unavailable",
        "peak_process_rss_gb": round(max(rss_vals), 3) if rss_vals else None,
        "peak_memory_footprint_gb": round(max(fp_vals), 3) if fp_vals else None,
        "thermal_drift_pct": drift_pct,
        "thermal_throttled": throttled,
        "thermal_throttling_verdict": thermal_verdict,
        "constant_workload_verified": bool(is_homogeneous),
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
            f"[MICRO-PROFILE] {mr['model']}: ITL p50/p95/p99(med-of-req)={mp['itl_ms_p50_median']}/{mp['itl_ms_p95_median']}/{mp['itl_ms_p99_median']}ms "
            f"(pooled_p99={mp['itl_ms_p99_pooled']}) | cache_speedup={mp['prefix_cache_speedup_x']}x | "
            f"drift={mp['thermal_drift_pct']}% ({mp['thermal_throttling_verdict']}) | J/solved={mp['joules_per_solved_task']}"
        )
        lines.append(f"## `{mr['model']}`")
        for k, v in mp.items():
            lines.append(f"- **{k}:** `{v}`")
        lines.append("")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines), encoding="utf-8")
    return 0
