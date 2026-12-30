"""
Statistical Rigor & Psychometric Item Analysis for bench-tc v2:
  - Exact two-sided McNemar test for strictly binary paired model comparisons
    (explicitly labeled `exact_binomial` for n<=400 or `chi2_continuity_approx` for n>400)
  - Fast multinomial paired bootstrap 95% CI for binary differences & vectorized
    bootstrap for multi-sample continuous proportions (versioned method tags)
  - Holm-Bonferroni correction for multi-model pairwise families + pair caching
  - Item Discrimination Index (upper vs lower) & Point-Biserial correlation
    excluding the item itself from the rest-of-test score (corrected item-total r!)
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from bench_tc.core.comparison import (
    _is_binary_values,
    _is_valid_scored_row,
    fast_binary_bootstrap_ci,
    holm_bonferroni_adjust,
    mcnemar_test,
)


_PAIRED_CMP_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_stats_cache() -> None:
    _PAIRED_CMP_CACHE.clear()


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """
    Two-sided McNemar p-value on discordant binary pairs (b = A wins / B loses, c = B wins / A loses).
    Uses exact binomial sum for n <= 400 and continuity-corrected chi-square normal tail above that.
    """
    return float(mcnemar_test(b, c)["p_value"])


def paired_comparison(
    model_a: str,
    tasks_a: List[Dict[str, Any]],
    model_b: str,
    tasks_b: List[Dict[str, Any]],
    seed: int = 42,
    resamples: int = 1000,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Compare two models on their shared scored tasks (direction: A - B for legacy compatibility).
    Uses fast multinomial binary bootstrap when outcomes are binary {0, 1}, and vectorized
    continuous bootstrap when multi-sample proportions are present.
    McNemar is ONLY applied to strictly binary outcomes (never thresholded at 0.5 for multi-sample).
    """
    map_a = {str(r["task_id"]): float(r["pass_at_1"]) for r in tasks_a if _is_valid_scored_row(r)}
    map_b = {str(r["task_id"]): float(r["pass_at_1"]) for r in tasks_b if _is_valid_scored_row(r)}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {
            "model_a": model_a, "model_b": model_b, "direction": "A - B", "metric": "simple_accuracy",
            "n_common": 0, "delta_pp": 0.0, "ci_95_pp": [0.0, 0.0],
            "a_only": 0, "b_only": 0, "mcnemar_p": 1.0, "mcnemar_applicable": False,
            "mcnemar_method": "not_applicable", "bootstrap_method": "empty",
            "significant_05": False, "verdict": "no_overlap",
        }

    if use_cache:
        sig = hashlib.sha256(
            json.dumps(
                [model_a, model_b, [(k, map_a[k], map_b[k]) for k in common], seed, resamples],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        hit = _PAIRED_CMP_CACHE.get(sig)
        if hit is not None:
            return dict(hit)
    else:
        sig = ""

    vals_a = [map_a[t] for t in common]
    vals_b = [map_b[t] for t in common]
    diffs = [(va - vb) * 100.0 for va, vb in zip(vals_a, vals_b)]
    n = len(diffs)
    delta = sum(diffs) / n

    lo, hi, boot_method = fast_binary_bootstrap_ci(diffs, seed=seed, resamples=resamples)
    is_binary = _is_binary_values(vals_a) and _is_binary_values(vals_b)

    if is_binary:
        a_only = sum(1 for va, vb in zip(vals_a, vals_b) if va >= 0.5 and vb < 0.5)
        b_only = sum(1 for va, vb in zip(vals_a, vals_b) if vb >= 0.5 and va < 0.5)
        mc = mcnemar_test(a_only, b_only)
        p_val: Optional[float] = float(mc["p_value"])
        mc_method = str(mc["method"])
        sig_05 = bool(mc["significant_05"])
        if sig_05 and delta > 0:
            verdict = f"{model_a} > {model_b} (p={p_val:.4f}*)"
        elif sig_05 and delta < 0:
            verdict = f"{model_b} > {model_a} (p={p_val:.4f}*)"
        else:
            verdict = f"statistically tied (p={p_val:.3f})"
    else:
        # Preserve continuous multi-sample proportions without artificial 0.5 thresholding!
        a_only = sum(1 for va, vb in zip(vals_a, vals_b) if va > vb + 1e-9)
        b_only = sum(1 for va, vb in zip(vals_a, vals_b) if vb > va + 1e-9)
        p_val = None
        mc_method = "not_applicable_non_binary"
        sig_05 = bool((lo > 0.0) or (hi < 0.0))
        if lo > 0.0:
            verdict = f"{model_a} > {model_b} (95% CI > 0, multi-sample)"
        elif hi < 0.0:
            verdict = f"{model_b} > {model_a} (95% CI < 0, multi-sample)"
        else:
            verdict = "inconclusive (95% CI includes 0, multi-sample)"

    res = {
        "model_a": model_a,
        "model_b": model_b,
        "direction": "A - B",
        "metric": "simple_accuracy",
        "n_common": n,
        "a_mean_pct": round(sum(vals_a) / n * 100.0, 2),
        "b_mean_pct": round(sum(vals_b) / n * 100.0, 2),
        "delta_pp": round(delta, 2),
        "ci_95_pp": [round(lo, 2), round(hi, 2)],
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_p": p_val if p_val is not None else 1.0,
        "mcnemar_applicable": is_binary,
        "mcnemar_method": mc_method,
        "bootstrap_method": boot_method,
        "significant_05": sig_05,
        "verdict": verdict,
    }
    if use_cache and sig:
        _PAIRED_CMP_CACHE[sig] = dict(res)
    return res


def pairwise_significance_matrix(model_reports: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """
    Compute pairwise McNemar + fast paired bootstrap comparisons across ranked models,
    using stable pair-identity seeds (maximizing cache reuse across incremental updates)
    and Holm-Bonferroni multiple-testing adjustment.
    """
    ranked = sorted(model_reports, key=lambda x: -(((x.get("summary") or {}).get("indices") or {}).get("composite") or -1.0))
    pairs: List[Dict[str, Any]] = []
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            ma, mb = str(ranked[i]["model"]), str(ranked[j]["model"])
            pair_seed = int(hashlib.sha256(f"{ma}|{mb}|{seed}".encode("utf-8")).hexdigest()[:8], 16)
            pairs.append(
                paired_comparison(
                    ma, ranked[i].get("tasks") or [],
                    mb, ranked[j].get("tasks") or [],
                    seed=pair_seed,
                )
            )
    p_list = [p["mcnemar_p"] if p.get("mcnemar_applicable") else None for p in pairs]
    adj = holm_bonferroni_adjust(p_list)
    for p, ap in zip(pairs, adj):
        p["holm_adjusted_p"] = ap
        p["family_size"] = len(pairs)
    return pairs


def item_discrimination_analysis(model_reports: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Psychometric item analysis across >=2 models:
      - mean_pass_rate across models
      - discrimination (top-half models mean minus bottom-half models mean)
      - corrected item-rest point_biserial_r (Pearson r between item score and
        model mean EXCLUDING the item itself, avoiding part-whole inflation!)
      - diagnostic tag: discriminating | saturated_easy | saturated_hard | low_signal | inverted
    """
    valid = [mr for mr in model_reports if mr.get("tasks")]
    if len(valid) < 2:
        return {}
    m_means: List[Tuple[str, float, Dict[str, float]]] = []
    for mr in valid:
        tmap = {str(r["task_id"]): float(r["pass_at_1"]) for r in mr["tasks"] if _is_valid_scored_row(r)}
        if not tmap:
            continue
        m_means.append((str(mr["model"]), sum(tmap.values()) / len(tmap), tmap))
    if len(m_means) < 2:
        return {}
    m_means.sort(key=lambda x: -x[1])
    all_tids = sorted({tid for _, _, tm in m_means for tid in tm})
    out: Dict[str, Dict[str, Any]] = {}
    for tid in all_tids:
        # Compute item-rest score (mean over all OTHER items for each model)
        pairs: List[Tuple[float, float]] = []
        for _, tot, tm in m_means:
            if tid not in tm:
                continue
            y = tm[tid]
            n_m = len(tm)
            rest_mean = ((tot * n_m) - y) / (n_m - 1) if n_m > 1 else tot
            pairs.append((rest_mean, y))
        if len(pairs) < 2:
            continue
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        mean_y = sum(ys) / len(ys)
        half = max(1, len(pairs) // 2)
        upper = sum(ys[:half]) / half
        lower = sum(ys[-half:]) / half
        disc = upper - lower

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
            "item_rest_r": r_pb,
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
