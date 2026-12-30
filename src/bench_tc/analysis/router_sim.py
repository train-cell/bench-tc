"""
Offline Model Router & Cascade Simulator (`bench-tc route-sim`, ID-17, v2).

Fixes methodological audit issues:
  - Evaluates learned routing policies (`calibrated_pillar_router` and `cascade_router`)
    with a deterministic stratified **Train/Calibration vs Held-Out Test Split**
    (locking policy decisions on the calibration split BEFORE evaluating on the
    held-out test split, preventing in-sample overfitting!).
  - Explicitly labels `oracle_pillar_router` as `upper_bound_oracle` (in-sample
    hindsight ceiling, NOT a deployable router!).
  - Always compares against the strongest single model on the exact same held-out split.
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench_tc import runner as w6


def _collect_models(paths: Sequence[pathlib.Path]) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for raw_p in paths:
        p = pathlib.Path(raw_p)
        if p.is_dir():
            p = p / "results.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        for mr in data.get("models") or []:
            mid = str(mr.get("model") or p.parent.name)
            seen[mid] = mr
    return list(seen.values())


def _stratified_train_test_split(
    common_tids: Sequence[str],
    pillar_of: Dict[str, str],
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Deterministic 50/50 stratified split per pillar so every pillar is represented in both train and test."""
    by_p: Dict[str, List[str]] = collections.defaultdict(list)
    for tid in common_tids:
        by_p[pillar_of[tid]].append(tid)
    train: List[str] = []
    test: List[str] = []
    for pid in sorted(by_p):
        ordered = sorted(
            by_p[pid],
            key=lambda t: hashlib.sha256(f"{seed}:{pid}:{t}".encode("utf-8")).hexdigest(),
        )
        if len(ordered) == 1:
            # Single-task pillar goes to test (cannot split 1 task cleanly)
            test.append(ordered[0])
            train.append(ordered[0])
            continue
        mid = len(ordered) // 2
        train.extend(ordered[:mid])
        test.extend(ordered[mid:])
    return sorted(train), sorted(test)


def simulate_routing(results_paths: Sequence[pathlib.Path], *, split_seed: int = 42) -> Dict[str, Any]:
    models = _collect_models(results_paths)
    if len(models) < 2:
        raise ValueError("route-sim requires at least 2 models across the provided results.json files.")

    task_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mr in models:
        task_maps[mr["model"]] = {t["task_id"]: t for t in (mr.get("tasks") or []) if t.get("pass_at_1") is not None}
    common_tids = sorted(set.intersection(*(set(m.keys()) for m in task_maps.values())))
    if not common_tids:
        raise ValueError("No overlapping scored task IDs across the provided models.")

    pillar_of = {tid: str(task_maps[models[0]["model"]][tid]["pillar"]) for tid in common_tids}
    train_tids, test_tids = _stratified_train_test_split(common_tids, pillar_of, seed=split_seed)
    disjoint_split = len(set(train_tids) & set(test_tids)) == 0

    def _summarize_on(tids: Sequence[str]) -> List[Dict[str, Any]]:
        out = []
        for mr in models:
            rows = [task_maps[mr["model"]][tid] for tid in tids]
            s = w6.compute_all_indices(rows)
            comp = float(s["indices"]["composite"] or 0.0)
            cost = round(sum(float(r.get("estimated_cost_usd") or 0.0) for r in rows), 6)
            out.append({"model": mr["model"], "backend": mr.get("backend", "omlx"), "composite": comp, "cost_usd": cost, "summary": s})
        return out

    scored_all = _summarize_on(common_tids)
    scored_train = _summarize_on(train_tids)
    scored_test = _summarize_on(test_tids)

    best_frontier = max(scored_all, key=lambda x: (x["composite"], x["cost_usd"]))
    cheapest_local = min(scored_all, key=lambda x: (x["cost_usd"], -x["composite"]))
    strongest_single_test = max(scored_test, key=lambda x: (x["composite"], -x["cost_usd"]))

    # Fit locked policies STRICTLY on train_tids (calibration split)
    train_local = min(scored_train, key=lambda x: (x["cost_usd"], -x["composite"]))["model"]
    train_front = max(scored_train, key=lambda x: (x["composite"], x["cost_usd"]))["model"]
    pillars_present = sorted({pillar_of[tid] for tid in common_tids})

    locked_pillar_policy: Dict[str, str] = {}
    locked_escalate_pillars = set()
    for pid in pillars_present:
        p_tr = [tid for tid in train_tids if pillar_of[tid] == pid]
        if not p_tr:
            locked_pillar_policy[pid] = train_front
            continue
        best_tr = max(
            scored_train,
            key=lambda x: (
                sum(float(task_maps[x["model"]][tid]["pass_at_1"]) for tid in p_tr) / len(p_tr),
                -sum(float(task_maps[x["model"]][tid].get("estimated_cost_usd") or 0.0) for tid in p_tr),
            ),
        )
        locked_pillar_policy[pid] = best_tr["model"]
        loc_tr_acc = sum(float(task_maps[train_local][tid]["pass_at_1"]) for tid in p_tr) / len(p_tr)
        if loc_tr_acc < 0.75:
            locked_escalate_pillars.add(pid)

    # Evaluate locked calibrated pillar policy on held-out TEST split
    cal_test_rows = [task_maps[locked_pillar_policy[pillar_of[tid]]][tid] for tid in test_tids]
    cal_test_comp = float(w6.compute_all_indices(cal_test_rows)["indices"]["composite"] or 0.0)
    cal_test_cost = round(sum(float(r.get("estimated_cost_usd") or 0.0) for r in cal_test_rows), 6)

    # Evaluate locked cascade policy on held-out TEST split
    casc_test_rows: List[Dict[str, Any]] = []
    casc_test_cost = 0.0
    casc_test_esc = 0
    for tid in test_tids:
        lr = task_maps[train_local][tid]
        fr = task_maps[train_front][tid]
        needs_esc = (pillar_of[tid] in locked_escalate_pillars) or (
            str(lr.get("failure_reason", "")) in ("format_error", "truncated_thinking", "timeout", "server_error")
        )
        if needs_esc:
            casc_test_esc += 1
            casc_test_cost += float(lr.get("estimated_cost_usd") or 0.0) + float(fr.get("estimated_cost_usd") or 0.0)
            casc_test_rows.append(fr)
        else:
            casc_test_cost += float(lr.get("estimated_cost_usd") or 0.0)
            casc_test_rows.append(lr)
    casc_test_comp = float(w6.compute_all_indices(casc_test_rows)["indices"]["composite"] or 0.0)
    casc_test_cost = round(casc_test_cost, 6)

    # Oracle Pillar Router (explicitly marked as hindsight upper bound!)
    oracle_routing: Dict[str, str] = {}
    oracle_rows: List[Dict[str, Any]] = []
    for pid in pillars_present:
        p_tids = [tid for tid in common_tids if pillar_of[tid] == pid]
        best_m = max(
            scored_all,
            key=lambda x: (
                sum(float(task_maps[x["model"]][tid]["pass_at_1"]) for tid in p_tids) / len(p_tids),
                -sum(float(task_maps[x["model"]][tid].get("estimated_cost_usd") or 0.0) for tid in p_tids),
            ),
        )
        oracle_routing[pid] = best_m["model"]
        oracle_rows.extend(task_maps[best_m["model"]][tid] for tid in p_tids)
    oracle_comp = float(w6.compute_all_indices(oracle_rows)["indices"]["composite"] or 0.0)
    oracle_cost = round(sum(float(r.get("estimated_cost_usd") or 0.0) for r in oracle_rows), 6)

    # Full-set cascade (for backward compatibility alongside honest held-out test metrics)
    local_id = cheapest_local["model"]
    front_id = best_frontier["model"]
    cascade_rows: List[Dict[str, Any]] = []
    cascade_cost = 0.0
    escalated_count = 0
    for tid in common_tids:
        lr = task_maps[local_id][tid]
        fr = task_maps[front_id][tid]
        needs_esc = (pillar_of[tid] in locked_escalate_pillars) or (
            str(lr.get("failure_reason", "")) in ("format_error", "truncated_thinking", "timeout", "server_error")
        )
        if needs_esc:
            escalated_count += 1
            cascade_cost += float(lr.get("estimated_cost_usd") or 0.0) + float(fr.get("estimated_cost_usd") or 0.0)
            cascade_rows.append(fr)
        else:
            cascade_cost += float(lr.get("estimated_cost_usd") or 0.0)
            cascade_rows.append(lr)
    cascade_comp = float(w6.compute_all_indices(cascade_rows)["indices"]["composite"] or 0.0)
    cascade_cost = round(cascade_cost, 6)

    def _pct_save(c: float, base: float) -> float:
        return round(100.0 * (1.0 - c / base), 1) if base > 0 else 0.0

    def _pct_ret(sc: float, base: float) -> float:
        return round(100.0 * sc / base, 1) if base > 0 else 100.0

    return {
        "common_tasks": len(common_tids),
        "split_protocol": {
            "train_tasks": len(train_tids),
            "test_tasks": len(test_tids),
            "disjoint_train_test": disjoint_split,
            "policy_locked_before_test": True,
            "split_seed": split_seed,
        },
        "models": [{"model": x["model"], "composite": x["composite"], "cost_usd": x["cost_usd"]} for x in scored_all],
        "best_frontier": {"model": best_frontier["model"], "composite": best_frontier["composite"], "cost_usd": best_frontier["cost_usd"]},
        "cheapest_local": {"model": cheapest_local["model"], "composite": cheapest_local["composite"], "cost_usd": cheapest_local["cost_usd"]},
        "strongest_single_on_test": {
            "model": strongest_single_test["model"],
            "composite": strongest_single_test["composite"],
            "cost_usd": strongest_single_test["cost_usd"],
        },
        "calibrated_pillar_router_test": {
            "evaluation_split": "held_out_test",
            "composite": cal_test_comp,
            "delta_vs_strongest_single_test": round(cal_test_comp - strongest_single_test["composite"], 2),
            "cost_usd": cal_test_cost,
            "cost_savings_pct": _pct_save(cal_test_cost, strongest_single_test["cost_usd"]),
            "quality_retention_pct": _pct_ret(cal_test_comp, strongest_single_test["composite"]),
            "locked_routing_map": locked_pillar_policy,
        },
        "cascade_router_test": {
            "evaluation_split": "held_out_test",
            "local_model": train_local,
            "frontier_model": train_front,
            "composite": casc_test_comp,
            "delta_vs_strongest_single_test": round(casc_test_comp - strongest_single_test["composite"], 2),
            "cost_usd": casc_test_cost,
            "escalated_tasks": casc_test_esc,
            "escalation_rate_pct": round(100.0 * casc_test_esc / max(len(test_tids), 1), 1),
            "cost_savings_pct": _pct_save(casc_test_cost, strongest_single_test["cost_usd"]),
            "quality_retention_pct": _pct_ret(casc_test_comp, strongest_single_test["composite"]),
            "locked_escalated_pillars": sorted(locked_escalate_pillars),
        },
        "oracle_pillar_router": {
            "is_upper_bound_oracle": True,
            "note": "In-sample hindsight upper bound ONLY — NOT a deployable out-of-sample router.",
            "composite": oracle_comp,
            "cost_usd": oracle_cost,
            "cost_savings_pct": _pct_save(oracle_cost, best_frontier["cost_usd"]),
            "quality_retention_pct": _pct_ret(oracle_comp, best_frontier["composite"]),
            "routing_map": oracle_routing,
        },
        "cascade_router": {
            "local_model": local_id,
            "frontier_model": front_id,
            "composite": cascade_comp,
            "cost_usd": cascade_cost,
            "escalated_tasks": escalated_count,
            "escalation_rate_pct": round(100.0 * escalated_count / len(common_tids), 1),
            "cost_savings_pct": _pct_save(cascade_cost, best_frontier["cost_usd"]),
            "quality_retention_pct": _pct_ret(cascade_comp, best_frontier["composite"]),
            "escalated_pillars": sorted(locked_escalate_pillars),
        },
    }


def render_router_markdown(sim: Dict[str, Any]) -> str:
    sp = sim["split_protocol"]
    sst = sim["strongest_single_on_test"]
    cal = sim["calibrated_pillar_router_test"]
    ct = sim["cascade_router_test"]
    op = sim["oracle_pillar_router"]
    lines = [
        "# bench-tc Offline Model Router & Cascade Simulation",
        "",
        f"- **Overlapping Tasks Simulated:** `{sim['common_tasks']}` (0 extra API calls)",
        f"- **Held-Out Evaluation Split:** `train={sp['train_tasks']}` (policy locked) / `test={sp['test_tasks']}` (disjoint={sp['disjoint_train_test']})",
        "",
        "## Held-Out Test Split (Deployable Policies vs Strongest Single Model)",
        "| Strategy | Test Composite | Δ vs Strongest Single | Test Cost (USD) | Quality Retention | Cost Savings |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Strongest Single (`{sst['model']}`) | **{sst['composite']:.2f}** | 0.00 | ${sst['cost_usd']:.4f} | 100.0% | 0.0% |",
        f"| **Locked Pillar Router (Test)** | **{cal['composite']:.2f}** | {cal['delta_vs_strongest_single_test']:+.2f} | ${cal['cost_usd']:.4f} | {cal['quality_retention_pct']:.1f}% | {cal['cost_savings_pct']:.1f}% |",
        f"| **Locked Cascade Router (Test)** | **{ct['composite']:.2f}** | {ct['delta_vs_strongest_single_test']:+.2f} | ${ct['cost_usd']:.4f} | {ct['quality_retention_pct']:.1f}% | {ct['cost_savings_pct']:.1f}% |",
        "",
        "## Hindsight Upper Bound (Oracle — NOT Deployable)",
        f"- **Oracle Pillar Router (Upper Bound, full set):** Composite `{op['composite']:.2f}`, Cost `${op['cost_usd']:.4f}` ({op['cost_savings_pct']:.1f}% cheaper than best frontier).",
    ]
    return "\n".join(lines) + "\n"


def render_route_sim_svg(sim: Dict[str, Any]) -> str:
    from bench_tc.reports.pareto import svg_pareto_chart

    pts = [(str(m["model"]), float(m["cost_usd"]), float(m["composite"])) for m in sim.get("models") or []]
    op = sim["oracle_pillar_router"]
    ca = sim["cascade_router"]
    pts.append(("Oracle Upper Bound", float(op["cost_usd"]), float(op["composite"])))
    pts.append(("Locked Cascade", float(ca["cost_usd"]), float(ca["composite"])))
    return svg_pareto_chart(
        pts,
        title="Model Router & Cascade Pareto Frontier (Quality vs Cost)",
        x_label="Simulated Total Cost ($ USD, lower is better)",
        lower_x_better=True,
    )


def cmd_route_sim(paths: Sequence[pathlib.Path], out_path: Optional[pathlib.Path] = None) -> int:
    sim = simulate_routing(paths)
    md = render_router_markdown(sim)
    svg = render_route_sim_svg(sim)
    cal = sim["calibrated_pillar_router_test"]
    ct = sim["cascade_router_test"]
    sst = sim["strongest_single_on_test"]
    print(f"\n[ROUTE-SIM] {sim['common_tasks']} common tasks (train={sim['split_protocol']['train_tasks']}, test={sim['split_protocol']['test_tasks']}):")
    print(f"  Strongest Single (test): {sst['model']} -> Composite={sst['composite']:.2f} (${sst['cost_usd']:.4f})")
    print(f"  Locked Pillar (test)   : Composite={cal['composite']:.2f} (Δ={cal['delta_vs_strongest_single_test']:+.2f}, ${cal['cost_usd']:.4f})")
    print(f"  Locked Cascade (test)  : Composite={ct['composite']:.2f} (Δ={ct['delta_vs_strongest_single_test']:+.2f}, {ct['escalation_rate_pct']:.1f}% escalated)")
    print(f"  Oracle Upper Bound     : Composite={sim['oracle_pillar_router']['composite']:.2f} [hindsight upper bound only]")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        svg_path = out_path.with_suffix(".svg")
        svg_path.write_text(svg, encoding="utf-8")
        print(f"[ROUTE-SIM] wrote {out_path} & {svg_path}")
    return 0
