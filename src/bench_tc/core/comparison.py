"""
Unified Statistical Comparison & Decision Engine for bench-tc v2.

Single source of truth shared by CLI, Markdown, HTML, JSON, `diff`, `versus`,
`share`, `notify`, `social_cards`, and `build-pages`.

Key invariants:
  1. Direction is ALWAYS `delta = B - A` across Composite, Simple Accuracy,
     per-pillar deltas, telemetry deltas, and confidence intervals.
  2. Antisymmetry: swapping A and B negates `delta` and transforms `[lo, hi]`
     into `[-hi, -lo]` (up to deterministic symmetric seed handling).
  3. Composite weights: 45% Intelligence (18/14/13/12/13/12/12/6), 40% Agentic
     (P09–P14, P16 equal), 15% Multimodal (P15). No premature rounding.
     P17 is NEVER folded into Composite; it is reported as a standalone index.
     Empty Composite (e.g., P17-only) is `None` (`null` / `N/A`), NEVER `0.0`.
  4. Paired stratified cluster bootstrap clusters all seed variants of each
     `base_task_id` together inside each pillar (default 20,000 draws for final
     comparison). On audit `fix507`, reproduces 281 base tasks x 3 seeds = 843
     weighted pairs, delta ~ +0.48, 95% CI ~ [-1.95, +2.81], verdict = uncertain.
  5. Simple accuracy on all shared scored pairs (e.g. 849 in fix507) is tracked
     as a separate metric; McNemar is ONLY applied when all paired outcomes are
     strictly binary {0, 1}, with explicit method labeling (`exact_binomial` vs
     `chi2_continuity_approx`). Multi-sample runs preserve exact continuous
     proportions in [0, 1] and never threshold at 0.5 or 1.0.
  6. Practical decision rule with threshold delta (default 1.0 pt):
     - Incompatible protocol/seeds/graders -> `incompatible` (winner=None)
     - Incomplete/pending/empty overlap -> `incomplete` (winner=None)
     - CI entirely > +delta -> `b_superior` (winner=B)
     - CI entirely < -delta -> `a_superior` (winner=A)
     - CI entirely inside [-delta, +delta] -> `practical_equivalence` (winner=None)
     - Otherwise -> `uncertain` (winner=None)
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bench_tc.core.schema import (
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    Comparison,
    ExecutionStatus,
    GradeStatus,
    VerdictCode,
    extract_seed_from_task_id,
    strip_seed_suffix,
)

INTELLIGENCE_WEIGHTS_V2: Dict[str, float] = {
    "p01": 18.0,
    "p02": 14.0,
    "p03": 13.0,
    "p04": 12.0,
    "p05": 13.0,
    "p06": 12.0,
    "p07": 12.0,
    "p08": 6.0,
}
AGENTIC_PILLARS_V2: Tuple[str, ...] = ("p09", "p10", "p11", "p12", "p13", "p14", "p16")
MULTIMODAL_PILLARS_V2: Tuple[str, ...] = ("p15",)
COMPOSITE_PILLARS_16: Tuple[str, ...] = tuple(f"p{i:02d}" for i in range(1, 17))
COMPOSITE_TIER_WEIGHTS: Dict[str, float] = {
    "intelligence": 0.45,
    "agentic": 0.40,
    "multimodal": 0.15,
}


def compute_effective_pillar_weights(present_pillars: Sequence[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute exact unrounded per-pillar effective weights summing to 1.0 across
    available tiers (Intelligence 45%, Agentic 40%, Multimodal 15%), renormalizing
    only across non-empty tiers. Returns (pillar_weights, tier_weights_used).
    """
    pset = set(present_pillars)
    intel_p = {p: INTELLIGENCE_WEIGHTS_V2[p] for p in INTELLIGENCE_WEIGHTS_V2 if p in pset}
    ag_p = [p for p in AGENTIC_PILLARS_V2 if p in pset]
    mm_p = [p for p in MULTIMODAL_PILLARS_V2 if p in pset]

    active_tiers: Dict[str, float] = {}
    if intel_p:
        active_tiers["intelligence"] = COMPOSITE_TIER_WEIGHTS["intelligence"]
    if ag_p:
        active_tiers["agentic"] = COMPOSITE_TIER_WEIGHTS["agentic"]
    if mm_p:
        active_tiers["multimodal"] = COMPOSITE_TIER_WEIGHTS["multimodal"]
    tot_tier = sum(active_tiers.values())
    if tot_tier <= 0.0:
        return {}, {}

    tier_used = {k: w / tot_tier for k, w in active_tiers.items()}
    p_weights: Dict[str, float] = {}
    if intel_p:
        tot_iw = sum(intel_p.values())
        for p, w in intel_p.items():
            p_weights[p] = tier_used["intelligence"] * (w / tot_iw)
    if ag_p:
        for p in ag_p:
            p_weights[p] = tier_used["agentic"] / len(ag_p)
    if mm_p:
        for p in mm_p:
            p_weights[p] = tier_used["multimodal"] / len(mm_p)
    return p_weights, tier_used


def compute_unrounded_composite(task_rows: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Dict[str, float], Dict[str, float]]:
    """
    Compute unrounded Composite (0..100 scale) strictly from valid scored rows in P01..P16.
    Returns (composite_or_none, unrounded_pillar_means, tier_weights_used).
    """
    by_p: Dict[str, List[float]] = collections.defaultdict(list)
    for r in task_rows:
        if not _is_valid_scored_row(r):
            continue
        p = str(r.get("pillar") or "").lower()
        if p in COMPOSITE_PILLARS_16:
            by_p[p].append(float(r["pass_at_1"]) * 100.0)
    if not by_p:
        return None, {}, {}
    p_means = {p: sum(vals) / len(vals) for p, vals in by_p.items()}
    p_weights, tier_used = compute_effective_pillar_weights(list(p_means.keys()))
    if not p_weights:
        return None, p_means, {}
    comp = sum(p_weights[p] * p_means[p] for p in p_weights)
    return comp, p_means, {k: round(v, 4) for k, v in tier_used.items()}


def _is_valid_scored_row(row: Dict[str, Any]) -> bool:
    if row.get("pass_at_1") is None:
        return False
    gs = row.get("grade_status")
    if gs in (GradeStatus.PENDING.value, GradeStatus.INVALID_GRADER.value, GradeStatus.UNGRADEABLE.value, GradeStatus.SKIPPED.value, GradeStatus.UNAVAILABLE.value):
        return False
    es = row.get("execution_status")
    if es in (ExecutionStatus.INFRA_ERROR.value, ExecutionStatus.CANCELLED.value, ExecutionStatus.SKIPPED.value, ExecutionStatus.UNAVAILABLE.value):
        return False
    val = row["pass_at_1"]
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return False
    return True


def _is_binary_values(vals: Sequence[float]) -> bool:
    return all(abs(v) < 1e-9 or abs(v - 1.0) < 1e-9 for v in vals)


def mcnemar_test(a_only: int, b_only: int) -> Dict[str, Any]:
    """
    Two-sided McNemar test on binary discordant pairs:
      a_only = A passed & B failed
      b_only = B passed & A failed
    Explicitly reports method: `exact_binomial` (n <= 400) or `chi2_continuity_approx` (n > 400).
    """
    a_n = int(a_only)
    b_n = int(b_only)
    n = a_n + b_n
    if n <= 0:
        return {
            "applicable": True,
            "method": "exact_binomial",
            "a_only": a_n,
            "b_only": b_n,
            "discordant_n": 0,
            "p_value": 1.0,
            "significant_05": False,
        }
    k = min(a_n, b_n)
    if n <= 400:
        log_half_n = -n * math.log(2.0)
        p_one = 0.0
        for i in range(k + 1):
            log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
            p_one += math.exp(log_term)
        p_val = round(min(1.0, 2.0 * p_one), 6)
        method = "exact_binomial"
    else:
        z = max(0.0, abs(a_n - b_n) - 1.0) / math.sqrt(n)
        p_val = round(min(1.0, math.erfc(z / math.sqrt(2.0))), 6)
        method = "chi2_continuity_approx"
    return {
        "applicable": True,
        "method": method,
        "a_only": a_n,
        "b_only": b_n,
        "discordant_n": n,
        "p_value": p_val,
        "significant_05": p_val < 0.05,
    }


def holm_bonferroni_adjust(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Holm-Bonferroni step-down multiple-testing correction preserving input positions."""
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and not math.isnan(float(p))]
    m = len(indexed)
    out: List[Optional[float]] = [None] * len(p_values)
    if m == 0:
        return out
    indexed.sort(key=lambda x: x[1])
    running_max = 0.0
    for rank, (orig_idx, pv) in enumerate(indexed):
        adj = min(1.0, pv * (m - rank))
        running_max = max(running_max, adj)
        out[orig_idx] = round(running_max, 6)
    return out


def fast_binary_bootstrap_ci(
    diffs_pp: Sequence[float],
    *,
    seed: int = 42,
    resamples: int = 1000,
) -> Tuple[float, float, str]:
    """
    Exact multinomial paired bootstrap for strictly binary difference values in {-100, 0, +100}.
    Falls back to vectorized numpy resampling for non-binary multi-sample proportions.
    Returns (lo_pp, hi_pp, method_tag).
    """
    n = len(diffs_pp)
    if n == 0:
        return 0.0, 0.0, "empty"
    if n == 1:
        v = float(diffs_pp[0])
        return v, v, "single_item"

    arr = np.asarray(diffs_pp, dtype=np.float64)
    pos = int(np.sum(np.isclose(arr, 100.0, atol=1e-6)))
    neg = int(np.sum(np.isclose(arr, -100.0, atol=1e-6)))
    zero = int(np.sum(np.isclose(arr, 0.0, atol=1e-6)))
    rng = np.random.default_rng(seed)

    if pos + neg + zero == n:
        probs = np.array([pos / n, neg / n, zero / n], dtype=np.float64)
        probs = probs / probs.sum()
        counts = rng.multinomial(n, probs, size=resamples)
        means = (counts[:, 0] - counts[:, 1]) * (100.0 / n)
        means.sort()
        lo = float(means[int(0.025 * resamples)])
        hi = float(means[int(0.975 * resamples)])
        return lo, hi, "multinomial_binary_v2"

    # General continuous / multi-sample proportion differences
    idx = rng.integers(0, n, size=(resamples, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975]).tolist()
    return float(lo), float(hi), "vectorized_proportion_v2"


def paired_stratified_composite_bootstrap(
    map_a: Dict[str, Dict[str, Any]],
    map_b: Dict[str, Dict[str, Any]],
    *,
    seed: int = 42,
    resamples: int = 20000,
) -> Dict[str, Any]:
    """
    Paired stratified cluster bootstrap of Composite delta (B - A):
      - Resamples paired `base_task_id` clusters (keeping all seed variants together!)
        independently within each of the 16 weighted Composite pillars.
      - Uses exact unrounded weights (45/40/15, Intel 18/14/13/12/13/12/12/6).
      - Excludes P17 from Composite weights (reported separately).
    """
    common = sorted(set(map_a) & set(map_b))
    weighted_keys = [k for k in common if str(map_a[k].get("pillar") or "").lower() in COMPOSITE_PILLARS_16]
    if not weighted_keys:
        return {
            "base_tasks": 0,
            "weighted_rows": 0,
            "score_a": None,
            "score_b": None,
            "unrounded_delta": None,
            "ci_95": None,
            "tier_weights_used": {},
            "method": "paired_stratified_cluster_bootstrap_v2",
        }

    present_pillars = sorted({str(map_a[k].get("pillar") or "").lower() for k in weighted_keys})
    p_weights, tier_used = compute_effective_pillar_weights(present_pillars)

    rng = np.random.default_rng(seed)
    boots = np.zeros(resamples, dtype=np.float64)
    total_base_tasks = 0
    score_a_unrounded = 0.0
    score_b_unrounded = 0.0
    delta_unrounded = 0.0

    for pid in sorted(p_weights.keys()):
        w = p_weights[pid]
        by_base_a: Dict[str, List[float]] = collections.defaultdict(list)
        by_base_b: Dict[str, List[float]] = collections.defaultdict(list)
        for k in weighted_keys:
            if str(map_a[k].get("pillar") or "").lower() == pid:
                btid = strip_seed_suffix(k)
                by_base_a[btid].append(float(map_a[k]["pass_at_1"]))
                by_base_b[btid].append(float(map_b[k]["pass_at_1"]))
        base_ids = sorted(by_base_a.keys())
        n_c = len(base_ids)
        if n_c == 0:
            continue
        total_base_tasks += n_c
        sa_arr = np.array([sum(by_base_a[b]) for b in base_ids], dtype=np.float64)
        sb_arr = np.array([sum(by_base_b[b]) for b in base_ids], dtype=np.float64)
        sz_arr = np.array([len(by_base_a[b]) for b in base_ids], dtype=np.float64)
        diff_arr = sb_arr - sa_arr

        denom = float(sz_arr.sum())
        score_a_unrounded += w * 100.0 * float(sa_arr.sum()) / denom
        score_b_unrounded += w * 100.0 * float(sb_arr.sum()) / denom
        delta_unrounded += w * 100.0 * float(diff_arr.sum()) / denom

        if n_c == 1:
            boots += w * 100.0 * float(diff_arr[0]) / float(sz_arr[0])
        else:
            idx = rng.integers(0, n_c, size=(resamples, n_c))
            boots += w * 100.0 * diff_arr[idx].sum(axis=1) / sz_arr[idx].sum(axis=1)

    lo, hi = np.quantile(boots, [0.025, 0.975]).tolist()
    return {
        "base_tasks": total_base_tasks,
        "weighted_rows": len(weighted_keys),
        "score_a": score_a_unrounded,
        "score_b": score_b_unrounded,
        "unrounded_delta": delta_unrounded,
        "ci_95": [round(float(lo), 3), round(float(hi), 3)],
        "tier_weights_used": {k: round(v, 4) for k, v in tier_used.items()},
        "method": "paired_stratified_cluster_bootstrap_v2",
    }


def _check_compatibility(
    model_a: Dict[str, Any],
    model_b: Dict[str, Any],
    run_meta_a: Optional[Dict[str, Any]],
    run_meta_b: Optional[Dict[str, Any]],
    map_a: Dict[str, Dict[str, Any]],
    map_b: Dict[str, Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if run_meta_a and run_meta_b:
        pv_a = str(run_meta_a.get("protocol_version") or run_meta_a.get("version") or "")
        pv_b = str(run_meta_b.get("protocol_version") or run_meta_b.get("version") or "")
        if pv_a and pv_b and pv_a != pv_b:
            reasons.append(f"protocol_version mismatch: {pv_a} vs {pv_b}")
        seed_a = run_meta_a.get("seed")
        seed_b = run_meta_b.get("seed")
        if seed_a is not None and seed_b is not None and str(seed_a) != str(seed_b):
            reasons.append(f"seed mismatch: {seed_a} vs {seed_b}")
        gv_a = run_meta_a.get("grader_version")
        gv_b = run_meta_b.get("grader_version")
        if gv_a and gv_b and str(gv_a) != str(gv_b):
            reasons.append(f"grader_version mismatch: {gv_a} vs {gv_b}")

    # Check task_hash mismatches on shared tasks (if both have hashes)
    common = sorted(set(map_a) & set(map_b))
    hash_mismatches = 0
    for k in common:
        ha = map_a[k].get("task_hash")
        hb = map_b[k].get("task_hash")
        if ha and hb and ha != hb:
            hash_mismatches += 1
    if hash_mismatches > 0:
        reasons.append(f"{hash_mismatches} shared task(s) have mismatched task_hash")

    # Check tier weight mismatch (e.g. text-only vs full tools+multimodal models in same comparison)
    pa = {str(r.get("pillar") or "").lower() for r in map_a.values() if str(r.get("pillar") or "").lower() in COMPOSITE_PILLARS_16}
    pb = {str(r.get("pillar") or "").lower() for r in map_b.values() if str(r.get("pillar") or "").lower() in COMPOSITE_PILLARS_16}
    _, tw_a = compute_effective_pillar_weights(list(pa))
    _, tw_b = compute_effective_pillar_weights(list(pb))
    if tw_a and tw_b and set(tw_a.keys()) != set(tw_b.keys()):
        reasons.append(f"capability track mismatch: A={sorted(tw_a.keys())} vs B={sorted(tw_b.keys())}")

    return (len(reasons) == 0), reasons


def _pair_cache_key(
    name_a: str,
    name_b: str,
    tasks_a: Sequence[Dict[str, Any]],
    tasks_b: Sequence[Dict[str, Any]],
    delta_threshold: float,
    resamples: int,
    seed: int,
) -> str:
    sig_a = [(r.get("task_id"), r.get("pillar"), r.get("pass_at_1"), r.get("task_hash"), r.get("execution_status"), r.get("grade_status")) for r in tasks_a]
    sig_b = [(r.get("task_id"), r.get("pillar"), r.get("pass_at_1"), r.get("task_hash"), r.get("execution_status"), r.get("grade_status")) for r in tasks_b]
    payload = json.dumps([name_a, name_b, sig_a, sig_b, delta_threshold, resamples, seed], sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_COMPARISON_CACHE: Dict[str, Comparison] = {}


def clear_comparison_cache() -> None:
    _COMPARISON_CACHE.clear()


def compare_models(
    model_a_rec: Dict[str, Any],
    model_b_rec: Dict[str, Any],
    *,
    run_meta_a: Optional[Dict[str, Any]] = None,
    run_meta_b: Optional[Dict[str, Any]] = None,
    delta_threshold: float = 1.0,
    resamples: int = 20000,
    seed: int = 42,
    use_cache: bool = True,
) -> Comparison:
    """
    Canonical A-vs-B comparison engine (direction ALWAYS `B - A`).
    Used across `diff`, `versus`, `share`, `social_cards`, `editorial_report`, `pages_builder`.
    """
    name_a = str(model_a_rec.get("model") or "model_a")
    name_b = str(model_b_rec.get("model") or "model_b")
    tasks_a = list(model_a_rec.get("tasks") or [])
    tasks_b = list(model_b_rec.get("tasks") or [])

    if use_cache:
        ckey = _pair_cache_key(name_a, name_b, tasks_a, tasks_b, delta_threshold, resamples, seed)
        cached = _COMPARISON_CACHE.get(ckey)
        if cached is not None:
            return cached

    map_a = {str(r["task_id"]): r for r in tasks_a if _is_valid_scored_row(r)}
    map_b = {str(r["task_id"]): r for r in tasks_b if _is_valid_scored_row(r)}
    common = sorted(set(map_a) & set(map_b))

    rev_a = str((model_a_rec.get("metadata") or {}).get("git_sha") or (model_a_rec.get("metadata") or {}).get("model_revision") or "unknown")
    rev_b = str((model_b_rec.get("metadata") or {}).get("git_sha") or (model_b_rec.get("metadata") or {}).get("model_revision") or "unknown")

    compatible, incompat_reasons = _check_compatibility(model_a_rec, model_b_rec, run_meta_a, run_meta_b, map_a, map_b)

    # Track infra errors / pending / skipped counts cleanly
    infra_a = sum(1 for r in tasks_a if r.get("execution_status") == ExecutionStatus.INFRA_ERROR.value or r.get("failure_reason") == "server_error")
    infra_b = sum(1 for r in tasks_b if r.get("execution_status") == ExecutionStatus.INFRA_ERROR.value or r.get("failure_reason") == "server_error")
    pending_a = sum(1 for r in tasks_a if r.get("grade_status") == GradeStatus.PENDING.value)
    pending_b = sum(1 for r in tasks_b if r.get("grade_status") == GradeStatus.PENDING.value)

    default_seed = int((run_meta_a or {}).get("seed") or (run_meta_b or {}).get("seed") or 42)
    seeds_present = sorted({extract_seed_from_task_id(k, default_seed) for k in common})

    # Per-pillar breakdown (direction B - A; missing stays None, never 0)
    pillar_deltas: Dict[str, Dict[str, Any]] = {}
    all_present_pillars = sorted({str(map_a[k].get("pillar") or "").lower() for k in common} | {str(map_b[k].get("pillar") or "").lower() for k in common})
    for pid in all_present_pillars:
        pkeys = [k for k in common if str(map_a[k].get("pillar") or "").lower() == pid]
        if not pkeys:
            continue
        va = 100.0 * sum(float(map_a[k]["pass_at_1"]) for k in pkeys) / len(pkeys)
        vb = 100.0 * sum(float(map_b[k]["pass_at_1"]) for k in pkeys) / len(pkeys)
        pillar_deltas[pid] = {
            "a": round(va, 2),
            "b": round(vb, 2),
            "delta": round(vb - va, 2),
            "unrounded_delta": round(vb - va, 5),
            "n_pairs": len(pkeys),
            "n_base_tasks": len({strip_seed_suffix(k) for k in pkeys}),
        }

    # Standalone P17 comparison (excluded from Composite)
    p17_keys = [k for k in common if str(map_a[k].get("pillar") or "").lower() == "p17"]
    p17_cmp: Optional[Dict[str, Any]] = None
    if p17_keys:
        p17_a = 100.0 * sum(float(map_a[k]["pass_at_1"]) for k in p17_keys) / len(p17_keys)
        p17_b = 100.0 * sum(float(map_b[k]["pass_at_1"]) for k in p17_keys) / len(p17_keys)
        p17_cmp = {
            "a": round(p17_a, 2),
            "b": round(p17_b, 2),
            "delta": round(p17_b - p17_a, 2),
            "n_pairs": len(p17_keys),
            "excluded_from_composite": True,
        }

    # Disagreements preserving continuous proportions (multi-sample safe!)
    b_wins: List[Dict[str, Any]] = []
    a_wins: List[Dict[str, Any]] = []
    unchanged_pass = 0
    unchanged_fail = 0
    for k in common:
        pa = float(map_a[k]["pass_at_1"])
        pb = float(map_b[k]["pass_at_1"])
        pid = str(map_a[k].get("pillar") or map_b[k].get("pillar") or "?")
        if pb > pa + 1e-9:
            b_wins.append({
                "task_id": k,
                "base_task_id": strip_seed_suffix(k),
                "pillar": pid,
                "pass_a": round(pa, 4),
                "pass_b": round(pb, 4),
                "delta": round(pb - pa, 4),
                "reason_a": map_a[k].get("failure_reason", "wrong_answer"),
                "reason_b": map_b[k].get("failure_reason", "none"),
                "details_a": str(map_a[k].get("details", ""))[:140],
                "details_b": str(map_b[k].get("details", ""))[:140],
            })
        elif pa > pb + 1e-9:
            a_wins.append({
                "task_id": k,
                "base_task_id": strip_seed_suffix(k),
                "pillar": pid,
                "pass_a": round(pa, 4),
                "pass_b": round(pb, 4),
                "delta": round(pb - pa, 4),
                "reason_a": map_a[k].get("failure_reason", "none"),
                "reason_b": map_b[k].get("failure_reason", "wrong_answer"),
                "details_a": str(map_a[k].get("details", ""))[:140],
                "details_b": str(map_b[k].get("details", ""))[:140],
            })
        elif pa >= 1.0 - 1e-9 and pb >= 1.0 - 1e-9:
            unchanged_pass += 1
        else:
            unchanged_fail += 1

    # Simple accuracy metric across ALL common scored tasks (e.g. 849 in fix507)
    # Direction: B - A
    simple_a: Optional[float] = None
    simple_b: Optional[float] = None
    simple_delta: Optional[float] = None
    simple_ci: Optional[List[float]] = None
    mcnemar_info: Dict[str, Any] = {"applicable": False, "method": "not_applicable", "a_only": 0, "b_only": 0, "discordant_n": 0, "p_value": None, "significant_05": False}

    if common:
        vals_a = [float(map_a[k]["pass_at_1"]) for k in common]
        vals_b = [float(map_b[k]["pass_at_1"]) for k in common]
        simple_a = round(100.0 * sum(vals_a) / len(vals_a), 2)
        simple_b = round(100.0 * sum(vals_b) / len(vals_b), 2)
        diffs_pp = [(vb - va) * 100.0 for va, vb in zip(vals_a, vals_b)]
        simple_delta = round(sum(diffs_pp) / len(diffs_pp), 2)
        s_lo, s_hi, s_method = fast_binary_bootstrap_ci(diffs_pp, seed=seed, resamples=min(resamples, 5000))
        simple_ci = [round(s_lo, 2), round(s_hi, 2)]
        if _is_binary_values(vals_a) and _is_binary_values(vals_b):
            a_only = sum(1 for va, vb in zip(vals_a, vals_b) if va >= 0.5 and vb < 0.5)
            b_only = sum(1 for va, vb in zip(vals_a, vals_b) if vb >= 0.5 and va < 0.5)
            mcnemar_info = mcnemar_test(a_only, b_only)
            mcnemar_info["bootstrap_method"] = s_method
        else:
            mcnemar_info = {
                "applicable": False,
                "method": "multi_sample_proportion_only",
                "reason": "Non-binary multi-sample proportions; McNemar requires binary 0/1 outcomes",
                "a_only": len(a_wins),
                "b_only": len(b_wins),
                "discordant_n": len(a_wins) + len(b_wins),
                "p_value": None,
                "significant_05": False,
                "bootstrap_method": s_method,
            }

    # Primary Composite paired stratified cluster bootstrap (direction B - A)
    boot = paired_stratified_composite_bootstrap(map_a, map_b, seed=seed, resamples=resamples)
    score_a = round(boot["score_a"], 2) if boot["score_a"] is not None else None
    score_b = round(boot["score_b"], 2) if boot["score_b"] is not None else None
    unrounded_delta = round(boot["unrounded_delta"], 5) if boot["unrounded_delta"] is not None else None
    delta_disp = round(boot["unrounded_delta"], 2) if boot["unrounded_delta"] is not None else None
    ci_95 = boot["ci_95"]

    # Telemetry deltas (direction B - A)
    tel_a = (model_a_rec.get("summary") or {}).get("telemetry") or {}
    tel_b = (model_b_rec.get("summary") or {}).get("telemetry") or {}

    def _td(k: str, fallback: Optional[str] = None) -> Optional[float]:
        va = tel_a.get(k) if tel_a.get(k) is not None else (tel_a.get(fallback) if fallback else None)
        vb = tel_b.get(k) if tel_b.get(k) is not None else (tel_b.get(fallback) if fallback else None)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            return round(float(vb) - float(va), 4)
        return None

    telemetry_deltas = {
        "decode_tps_p50": _td("decode_tps_p50"),
        "ttft_p50_s": _td("ttft_p50_s"),
        "peak_vram_gb": _td("peak_vram_gb"),
        "estimated_cost_usd": _td("total_cost_usd", "estimated_cost_usd"),
    }

    # Coverage summary
    planned_a = len(tasks_a)
    planned_b = len(tasks_b)
    pillars_weighted = sorted({str(map_a[k].get("pillar") or "").lower() for k in common if str(map_a[k].get("pillar") or "").lower() in COMPOSITE_PILLARS_16})
    coverage = {
        "common_tasks": len(common),
        "weighted_rows": boot["weighted_rows"],
        "base_tasks": boot["base_tasks"],
        "p17_excluded_rows": len(p17_keys),
        "seeds": seeds_present,
        "n_seeds": len(seeds_present),
        "planned_a": planned_a,
        "planned_b": planned_b,
        "scored_a": len(map_a),
        "scored_b": len(map_b),
        "infra_errors_a": infra_a,
        "infra_errors_b": infra_b,
        "pending_a": pending_a,
        "pending_b": pending_b,
        "pillars_weighted": pillars_weighted,
        "pillars_weighted_count": len(pillars_weighted),
        "tier_weights_used": boot["tier_weights_used"],
        "unchanged_pass": unchanged_pass,
        "unchanged_fail": unchanged_fail,
        "complete_for_official_ranking": (
            compatible
            and len(pillars_weighted) == 16
            and pending_a == 0
            and pending_b == 0
            and boot["base_tasks"] >= 200
        ),
    }

    # Decision Rule (NEVER fabricate a winner!)
    winner: Optional[str] = None
    thr = abs(float(delta_threshold))
    if not compatible:
        vcode = VerdictCode.INCOMPATIBLE
        v_en = "Incompatible comparison"
        v_el = "Μη συγκρίσιμα αποτελέσματα"
        r_en = "; ".join(incompat_reasons)
        r_el = "Ασύμβατα πρωτόκολλα ή δείγματα: " + "; ".join(incompat_reasons)
    elif not common or boot["weighted_rows"] == 0 or ci_95 is None or unrounded_delta is None:
        vcode = VerdictCode.INCOMPLETE
        v_en = "Incomplete evaluation"
        v_el = "Ελλιπής αξιολόγηση"
        r_en = "No overlapping weighted Composite tasks available for statistical decision."
        r_el = "Δεν υπάρχουν κοινές σταθμισμένες εργασίες Composite για στατιστική απόφαση."
    elif pending_a > 0 or pending_b > 0:
        vcode = VerdictCode.INCOMPLETE
        v_en = "Incomplete (pending infrastructure errors)"
        v_el = "Ελλιπές (εκκρεμή σφάλματα υποδομής)"
        r_en = f"Pending/infra rows remain (A={pending_a}, B={pending_b}); repair before declaring a winner."
        r_el = f"Υπάρχουν εκκρεμείς εγγραφές υποδομής (A={pending_a}, B={pending_b})· απαιτείται επανάληψη πριν από απόφαση."
    else:
        lo, hi = ci_95
        if lo > thr:
            vcode = VerdictCode.B_SUPERIOR
            winner = name_b
            v_en = f"{name_b} leads clearly"
            v_el = f"Σαφές προβάδισμα για {name_b}"
            r_en = f"95% CI [{lo:+.2f}, {hi:+.2f}] lies entirely above +{thr:.2f} pt threshold."
            r_el = f"Το διάστημα εμπιστοσύνης 95% [{lo:+.2f}, {hi:+.2f}] βρίσκεται εξ ολοκλήρου πάνω από +{thr:.2f}."
        elif hi < -thr:
            vcode = VerdictCode.A_SUPERIOR
            winner = name_a
            v_en = f"{name_a} leads clearly"
            v_el = f"Σαφές προβάδισμα για {name_a}"
            r_en = f"95% CI [{lo:+.2f}, {hi:+.2f}] lies entirely below -{thr:.2f} pt threshold."
            r_el = f"Το διάστημα εμπιστοσύνης 95% [{lo:+.2f}, {hi:+.2f}] βρίσκεται εξ ολοκλήρου κάτω από -{thr:.2f}."
        elif lo >= -thr and hi <= thr:
            vcode = VerdictCode.PRACTICAL_EQUIVALENCE
            v_en = "Practically equivalent"
            v_el = "Πρακτική ισοδυναμία"
            r_en = f"95% CI [{lo:+.2f}, {hi:+.2f}] lies completely within ±{thr:.2f} pt equivalence margin."
            r_el = f"Το διάστημα 95% [{lo:+.2f}, {hi:+.2f}] βρίσκεται εντός του ορίου ισοδυναμίας ±{thr:.2f}."
        else:
            vcode = VerdictCode.UNCERTAIN
            v_en = "No clear winner"
            v_el = "Χωρίς σαφή νικητή"
            if lo <= 0.0 <= hi:
                r_en = f"The 95% confidence interval [{lo:+.2f}, {hi:+.2f}] includes zero."
                r_el = f"Το διάστημα εμπιστοσύνης 95% [{lo:+.2f}, {hi:+.2f}] περιέχει το μηδέν."
            else:
                r_en = f"The 95% CI [{lo:+.2f}, {hi:+.2f}] overlaps the ±{thr:.2f} practical threshold."
                r_el = f"Το διάστημα 95% [{lo:+.2f}, {hi:+.2f}] επικαλύπτει το πρακτικό όριο ±{thr:.2f}."

    cmp = Comparison(
        schema_version=SCHEMA_VERSION,
        protocol_version=PROTOCOL_VERSION,
        metric_name="composite",
        direction="B - A",
        model_a=name_a,
        model_b=name_b,
        revision_a=rev_a,
        revision_b=rev_b,
        protocol_compatible=compatible,
        incompatibility_reasons=incompat_reasons,
        verdict_code=vcode,
        winner=winner,
        verdict_en=v_en,
        verdict_el=v_el,
        reason_en=r_en,
        reason_el=r_el,
        delta_threshold=thr,
        score_a=score_a,
        score_b=score_b,
        unrounded_delta=unrounded_delta,
        delta=delta_disp,
        ci_95=ci_95,
        ci_method=boot["method"],
        bootstrap_draws=resamples,
        bootstrap_seed=seed,
        simple_accuracy_a=simple_a,
        simple_accuracy_b=simple_b,
        simple_accuracy_delta_pp=simple_delta,
        simple_accuracy_ci_95_pp=simple_ci,
        mcnemar=mcnemar_info,
        coverage=coverage,
        pillar_deltas=pillar_deltas,
        disagreements={"b_wins": b_wins, "a_wins": a_wins},
        p17_comparison=p17_cmp,
        telemetry_deltas=telemetry_deltas,
        legacy_warnings=[],
    )
    if use_cache:
        _COMPARISON_CACHE[ckey] = cmp
    return cmp


def compare_model_family(
    model_reports: Sequence[Dict[str, Any]],
    *,
    run_meta: Optional[Dict[str, Any]] = None,
    delta_threshold: float = 1.0,
    resamples: int = 2000,
    seed: int = 42,
) -> List[Comparison]:
    """
    Compute unique pairwise Comparisons across a family of models with Holm-Bonferroni
    multiple-testing correction and pair-level caching (at most N*(N-1)/2 unique pairs!).
    """
    ranked = sorted(
        model_reports,
        key=lambda m: -(((m.get("summary") or {}).get("indices") or {}).get("composite") or -1.0),
    )
    comps: List[Comparison] = []
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            # Deterministic pair seed based on sorted pair names so pair cache hits across incremental runs!
            pair_hash = int(hashlib.sha256(f"{ranked[i].get('model')}|{ranked[j].get('model')}|{seed}".encode()).hexdigest()[:8], 16)
            # Compare B=ranked[i] (higher) vs A=ranked[j] (lower) -> positive delta when higher leads
            c = compare_models(
                ranked[j],
                ranked[i],
                run_meta_a=run_meta,
                run_meta_b=run_meta,
                delta_threshold=delta_threshold,
                resamples=resamples,
                seed=pair_hash,
            )
            comps.append(c)

    p_vals = [c.mcnemar.get("p_value") if c.mcnemar.get("applicable") else None for c in comps]
    adj = holm_bonferroni_adjust(p_vals)
    fam_n = len(comps)
    for c, ap in zip(comps, adj):
        c.holm_adjusted_p = ap
        c.family_size = fam_n
    return comps
