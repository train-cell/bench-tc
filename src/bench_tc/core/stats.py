"""
Statistical Rigor & Psychometric Item Analysis for bench-tc:
  - Exact two-sided McNemar test for paired model comparisons
  - Paired bootstrap 95% confidence interval on per-task accuracy delta
  - Item Discrimination Index (upper vs lower) & Point-Biserial correlation
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """
    Exact two-sided binomial McNemar p-value on discordant pairs (b = A wins / B loses, c = B wins / A loses).
    Uses exact binomial sum for n <= 400 and continuity-corrected chi-square normal tail above that.
    """
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    k = min(int(b), int(c))
    if n <= 400:
        # 2 * sum_{i=0..k} C(n, i) * 0.5^n computed safely in log-space for large n
        log_half_n = -n * math.log(2.0)
        p_one = 0.0
        for i in range(k + 1):
            log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
            p_one += math.exp(log_term)
        return round(min(1.0, 2.0 * p_one), 6)
    # Continuity-corrected z approximation
    z = max(0.0, abs(b - c) - 1.0) / math.sqrt(n)
    p = math.erfc(z / math.sqrt(2.0))
    return round(min(1.0, p), 6)


def paired_comparison(
    model_a: str,
    tasks_a: List[Dict[str, Any]],
    model_b: str,
    tasks_b: List[Dict[str, Any]],
    seed: int = 42,
    resamples: int = 1000,
) -> Dict[str, Any]:
    """Compare two models on their shared scored tasks with McNemar p-value & paired bootstrap 95% CI."""
    map_a = {r["task_id"]: float(r["pass_at_1"]) for r in tasks_a if r.get("pass_at_1") is not None}
    map_b = {r["task_id"]: float(r["pass_at_1"]) for r in tasks_b if r.get("pass_at_1") is not None}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {
            "model_a": model_a, "model_b": model_b, "n_common": 0,
            "delta_pp": 0.0, "ci_95_pp": [0.0, 0.0], "a_only": 0, "b_only": 0,
            "mcnemar_p": 1.0, "significant_05": False, "verdict": "no_overlap",
        }
    diffs = [(map_a[t] - map_b[t]) * 100.0 for t in common]
    a_only = sum(1 for t in common if map_a[t] >= 0.5 and map_b[t] < 0.5)
    b_only = sum(1 for t in common if map_b[t] >= 0.5 and map_a[t] < 0.5)
    delta = sum(diffs) / len(diffs)
    p_val = mcnemar_exact_pvalue(a_only, b_only)

    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = boots[int(0.025 * resamples)]
    hi = boots[int(0.975 * resamples)]
    sig = p_val < 0.05
    if sig and delta > 0:
        verdict = f"{model_a} > {model_b} (p={p_val:.4f}*)"
    elif sig and delta < 0:
        verdict = f"{model_b} > {model_a} (p={p_val:.4f}*)"
    else:
        verdict = f"statistically tied (p={p_val:.3f})"
    return {
        "model_a": model_a,
        "model_b": model_b,
        "n_common": n,
        "a_mean_pct": round(sum(map_a[t] for t in common) / n * 100.0, 2),
        "b_mean_pct": round(sum(map_b[t] for t in common) / n * 100.0, 2),
        "delta_pp": round(delta, 2),
        "ci_95_pp": [round(lo, 2), round(hi, 2)],
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_p": p_val,
        "significant_05": sig,
        "verdict": verdict,
    }


def pairwise_significance_matrix(model_reports: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Compute pairwise McNemar + paired bootstrap comparisons across ranked models."""
    ranked = sorted(model_reports, key=lambda x: -((x.get("summary") or {}).get("indices", {}).get("composite") or 0.0))
    pairs: List[Dict[str, Any]] = []
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            pairs.append(
                paired_comparison(
                    ranked[i]["model"], ranked[i].get("tasks") or [],
                    ranked[j]["model"], ranked[j].get("tasks") or [],
                    seed=seed + i * 31 + j,
                )
            )
    return pairs


def item_discrimination_analysis(model_reports: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Psychometric item analysis across >=2 models:
      - mean_pass_rate across models
      - discrimination (top-half models mean minus bottom-half models mean)
      - point_biserial_r (Pearson r between item pass and model overall mean)
      - diagnostic tag: discriminating | saturated_easy | saturated_hard | low_signal | inverted
    """
    valid = [mr for mr in model_reports if mr.get("tasks")]
    if len(valid) < 2:
        return {}
    # Overall mean per model
    m_means: List[Tuple[str, float, Dict[str, float]]] = []
    for mr in valid:
        tmap = {r["task_id"]: float(r["pass_at_1"]) for r in mr["tasks"] if r.get("pass_at_1") is not None}
        if not tmap:
            continue
        m_means.append((mr["model"], sum(tmap.values()) / len(tmap), tmap))
    if len(m_means) < 2:
        return {}
    m_means.sort(key=lambda x: -x[1])
    all_tids = sorted({tid for _, _, tm in m_means for tid in tm})
    out: Dict[str, Dict[str, Any]] = {}
    for tid in all_tids:
        pairs = [(tot, tm[tid]) for _, tot, tm in m_means if tid in tm]
        if len(pairs) < 2:
            continue
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        mean_y = sum(ys) / len(ys)
        half = max(1, len(pairs) // 2)
        upper = sum(ys[:half]) / half
        lower = sum(ys[-half:]) / half
        disc = upper - lower

        # Point-biserial (Pearson r between continuous model score x and item score y)
        mx = sum(xs) / len(xs)
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - mean_y) ** 2 for y in ys)
        r_pb: Optional[float] = None
        if vx > 1e-12 and vy > 1e-12:
            cov = sum((x - mx) * (y - mean_y) for x, y in zip(xs, ys))
            r_pb = round(cov / math.sqrt(vx * vy), 3)

        if mean_y >= 0.999:
            tag = "saturated_easy"
        elif mean_y <= 0.001:
            tag = "saturated_hard"
        elif disc < -0.05:
            tag = "inverted"
        elif disc >= 0.25 or (r_pb is not None and r_pb >= 0.30):
            tag = "discriminating"
        else:
            tag = "low_signal"

        out[tid] = {
            "n_models": len(pairs),
            "mean_pass_rate": round(mean_y, 3),
            "upper_minus_lower": round(disc, 3),
            "point_biserial_r": r_pb,
            "tag": tag,
        }
    return out


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (2021): 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if c <= 0:
        return 0.0
    if n - c < k_eff:
        return 1.0
    return round(1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff)), 6)
