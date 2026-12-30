"""
Isomorphic Perturbation & Memorization Detector (`bench-tc canary`, ID-10, v2).

Fixes audit issues:
  - Reports BOTH flip directions (`pass_to_fail_count` AND `fail_to_pass_count`)
    plus net accuracy shift (`mutated - canonical`) and symmetric disagreement rate.
  - When canonical accuracy is 0.0 (zero canonical passes), `gmr` is strictly
    `None` (undefined) rather than fabricated `1.0`!
"""
from __future__ import annotations

import collections
import json
import pathlib
from typing import Any, Dict, List, Optional


def compute_gmr(
    canonical_tasks: List[Dict[str, Any]],
    mutated_tasks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    c_map = {t["task_id"]: t for t in canonical_tasks if t.get("pass_at_1") is not None}
    m_map = {t["task_id"]: t for t in mutated_tasks if t.get("pass_at_1") is not None}
    common = sorted(set(c_map) & set(m_map))
    if not common:
        return {
            "common_tasks": 0,
            "canonical_acc_pct": 0.0,
            "mutated_acc_pct": 0.0,
            "net_delta_pp": 0.0,
            "gmr": None,
            "gmr_defined": False,
            "flip_rate_pct": 0.0,
            "pass_to_fail_count": 0,
            "fail_to_pass_count": 0,
            "bidirectional_flip_rate_pct": 0.0,
            "overfit_warning": False,
            "fragile_tasks": [],
            "recovered_tasks": [],
            "per_pillar": {},
        }

    c_pass = 0
    m_pass = 0
    p2f = 0
    f2p = 0
    fragile: List[str] = []
    recovered: List[str] = []
    by_p: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"c": 0, "m": 0, "n": 0, "p2f": 0, "f2p": 0})
    for tid in common:
        cp = float(c_map[tid]["pass_at_1"]) >= 1.0 - 1e-9
        mp = float(m_map[tid]["pass_at_1"]) >= 1.0 - 1e-9
        pid = str(c_map[tid].get("pillar") or "?")
        by_p[pid]["n"] += 1
        if cp:
            c_pass += 1
            by_p[pid]["c"] += 1
        if mp:
            m_pass += 1
            by_p[pid]["m"] += 1
        if cp and not mp:
            p2f += 1
            by_p[pid]["p2f"] += 1
            fragile.append(tid)
        elif (not cp) and mp:
            f2p += 1
            by_p[pid]["f2p"] += 1
            recovered.append(tid)

    c_acc = 100.0 * c_pass / len(common)
    m_acc = 100.0 * m_pass / len(common)
    gmr_val: Optional[float] = round(m_acc / c_acc, 4) if c_pass > 0 else None
    flip_rate = round(100.0 * p2f / c_pass, 2) if c_pass > 0 else 0.0
    bi_flip_rate = round(100.0 * (p2f + f2p) / len(common), 2)

    per_pillar = {
        pid: {
            "n": st["n"],
            "canonical_pct": round(100.0 * st["c"] / st["n"], 1),
            "mutated_pct": round(100.0 * st["m"] / st["n"], 1),
            "gmr": round((st["m"] / st["c"]), 3) if st["c"] > 0 else None,
            "flips": st["p2f"],
            "pass_to_fail": st["p2f"],
            "fail_to_pass": st["f2p"],
        }
        for pid, st in sorted(by_p.items())
    }
    overfit = bool(c_pass >= 3 and gmr_val is not None and (gmr_val < 0.75 or flip_rate >= 30.0))
    return {
        "common_tasks": len(common),
        "canonical_acc_pct": round(c_acc, 2),
        "mutated_acc_pct": round(m_acc, 2),
        "net_delta_pp": round(m_acc - c_acc, 2),
        "gmr": gmr_val,
        "gmr_defined": gmr_val is not None,
        "flip_rate_pct": flip_rate,
        "pass_to_fail_count": p2f,
        "fail_to_pass_count": f2p,
        "bidirectional_flip_rate_pct": bi_flip_rate,
        "overfit_warning": overfit,
        "fragile_tasks": fragile,
        "recovered_tasks": recovered,
        "per_pillar": per_pillar,
    }


def cmd_canary(
    canonical_path: Optional[pathlib.Path] = None,
    mutated_path: Optional[pathlib.Path] = None,
    out_path: Optional[pathlib.Path] = None,
    *,
    model: Optional[str] = None,
    profile: str = "quick",
    pillars: Optional[List[str]] = None,
    base_url: Optional[str] = None,
    seed_canonical: int = 42,
    seed_mutated: int = 99,
    work_dir: Optional[pathlib.Path] = None,
) -> int:
    def _load(p: pathlib.Path) -> Dict[str, Any]:
        fp = p / "results.json" if p.is_dir() else p
        return (json.loads(fp.read_text(encoding="utf-8")).get("models") or [{}])[0]

    if canonical_path is None or mutated_path is None:
        if not model:
            raise ValueError("Provide either --canonical & --mutated OR --model <model_id> for live canary check.")
        from bench_tc import runner as w6
        from bench_tc.core import engine as w1
        wd = work_dir or (w1.ROOT_DIR / "runs" / "canary_live")
        d_can = wd / f"seed_{seed_canonical}"
        d_mut = wd / f"seed_{seed_mutated}"
        eff_url = base_url or w1.DEFAULT_OMLX_BASE_URL
        eff_pillars = list(pillars) if pillars else list(w6.ALL_16_PILLARS)
        w6.run_master_suite(
            models=[model], pillars=eff_pillars, profile=profile, samples=1,
            seed=seed_canonical, temperature=0.0, base_url=eff_url, backend_name="omlx",
            run_dir=d_can, desktop_report=None,
        )
        w6.run_master_suite(
            models=[model], pillars=eff_pillars, profile=profile, samples=1,
            seed=seed_mutated, temperature=0.0, base_url=eff_url, backend_name="omlx",
            run_dir=d_mut, desktop_report=None,
        )
        canonical_path = d_can / "results.json"
        mutated_path = d_mut / "results.json"
        if out_path is None:
            out_path = wd / "canary_report.md"

    mc = _load(canonical_path)
    mm = _load(mutated_path)
    rep = compute_gmr(mc.get("tasks") or [], mm.get("tasks") or [])
    status = "OVERFIT / MEMORIZATION WARNING" if rep["overfit_warning"] else ("UNDEFINED (0 canonical passes)" if not rep["gmr_defined"] else "GENERALIZATION HEALTHY")
    gmr_s = str(rep["gmr"]) if rep["gmr"] is not None else "N/A"
    print(
        f"[CANARY] GMR={gmr_s} | Canonical={rep['canonical_acc_pct']}% -> Mutated={rep['mutated_acc_pct']}% "
        f"(Δ={rep['net_delta_pp']:+.1f}pp) | P->F={rep['pass_to_fail_count']} F->P={rep['fail_to_pass_count']} ({status})"
    )
    if out_path:
        lines = [
            f"# bench-tc Contamination & Memorization Canary (`{mc.get('model', 'model')}`)",
            "",
            f"- **Status:** **{status}**",
            f"- **Generalization-to-Memorization Ratio (GMR):** **`{gmr_s}`**",
            f"- **Canonical Acc:** {rep['canonical_acc_pct']}% · **Mutated Acc:** {rep['mutated_acc_pct']}% · **Net Δ:** {rep['net_delta_pp']:+.1f} pp",
            f"- **Bidirectional Flips:** `PASS → FAIL = {rep['pass_to_fail_count']}` · `FAIL → PASS = {rep['fail_to_pass_count']}` (bidirectional flip rate {rep['bidirectional_flip_rate_pct']}%)",
            "",
            "| Pillar | Tasks | Canonical % | Mutated % | GMR | P→F | F→P |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for pid, st in rep["per_pillar"].items():
            pg = str(st["gmr"]) if st["gmr"] is not None else "N/A"
            lines.append(f"| `{pid.upper()}` | {st['n']} | {st['canonical_pct']}% | {st['mutated_pct']}% | {pg} | {st['pass_to_fail']} | {st['fail_to_pass']} |")
        if rep["fragile_tasks"]:
            lines += ["", f"Fragile tasks (`PASS → FAIL`): {', '.join(f'`{t}`' for t in rep['fragile_tasks'][:30])}"]
        if rep["recovered_tasks"]:
            lines += ["", f"Recovered tasks (`FAIL → PASS`): {', '.join(f'`{t}`' for t in rep['recovered_tasks'][:30])}"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0
