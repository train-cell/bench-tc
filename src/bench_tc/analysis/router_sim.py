"""
Offline Model Router & Cascade Simulator (`bench-tc route-sim`, ID-17).

Takes 1+ existing `results.json` files (ZERO extra API calls!) and simulates:
  1. Single-Model Baselines (best local vs best frontier)
  2. Oracle Pillar Router (cheapest top-scoring model per pillar)
  3. Cascade / Escalation Router (cheap local-first; escalate to frontier only
     on hard/ceiling pillars or format_error/low-confidence failures)
"""
from __future__ import annotations

import collections
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence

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


def _model_cost(mr: Dict[str, Any]) -> float:
    return round(sum(float(t.get("estimated_cost_usd") or 0.0) for t in (mr.get("tasks") or [])), 6)


def _model_comp(mr: Dict[str, Any]) -> float:
    s = mr.get("summary") or w6.compute_all_indices(mr.get("tasks") or [])
    return float((s.get("indices") or {}).get("composite") or 0.0)


def simulate_routing(results_paths: Sequence[pathlib.Path]) -> Dict[str, Any]:
    models = _collect_models(results_paths)
    if len(models) < 2:
        raise ValueError("route-sim requires at least 2 models across the provided results.json files.")

    # Align common scored task IDs across all models
    task_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mr in models:
        task_maps[mr["model"]] = {t["task_id"]: t for t in (mr.get("tasks") or []) if t.get("pass_at_1") is not None}
    common_tids = sorted(set.intersection(*(set(m.keys()) for m in task_maps.values())))
    if not common_tids:
        raise ValueError("No overlapping scored task IDs across the provided models.")

    # Identify cheapest local & best frontier baselines on common tasks
    scored_summaries = []
    for mr in models:
        rows = [task_maps[mr["model"]][tid] for tid in common_tids]
        s = w6.compute_all_indices(rows)
        comp = float(s["indices"]["composite"] or 0.0)
        cost = round(sum(float(r.get("estimated_cost_usd") or 0.0) for r in rows), 6)
        scored_summaries.append({"model": mr["model"], "backend": mr.get("backend", "omlx"), "composite": comp, "cost_usd": cost, "summary": s})

    best_frontier = max(scored_summaries, key=lambda x: (x["composite"], x["cost_usd"]))
    cheapest_local = min(scored_summaries, key=lambda x: (x["cost_usd"], -x["composite"]))

    # Strategy 1: Oracle Pillar Router — pick highest-accuracy (tie-break cheapest) model per pillar
    pillars_present = sorted({task_maps[models[0]["model"]][tid]["pillar"] for tid in common_tids})
    pillar_routing: Dict[str, str] = {}
    oracle_rows: List[Dict[str, Any]] = []
    for pid in pillars_present:
        p_tids = [tid for tid in common_tids if task_maps[models[0]["model"]][tid]["pillar"] == pid]
        best_m = max(
            scored_summaries,
            key=lambda x: (
                sum(float(task_maps[x["model"]][tid]["pass_at_1"]) for tid in p_tids) / len(p_tids),
                -sum(float(task_maps[x["model"]][tid].get("estimated_cost_usd") or 0.0) for tid in p_tids),
            ),
        )
        pillar_routing[pid] = best_m["model"]
        oracle_rows.extend(task_maps[best_m["model"]][tid] for tid in p_tids)

    oracle_comp = float(w6.compute_all_indices(oracle_rows)["indices"]["composite"] or 0.0)
    oracle_cost = round(sum(float(r.get("estimated_cost_usd") or 0.0) for r in oracle_rows), 6)

    # Strategy 2: Cascade / Escalation Router — cheap local first; escalate on weak pillars (<75% local) or format/truncation failures
    local_id = cheapest_local["model"]
    front_id = best_frontier["model"]
    escalate_pillars = set()
    for pid in pillars_present:
        p_tids = [tid for tid in common_tids if task_maps[local_id][tid]["pillar"] == pid]
        loc_acc = sum(float(task_maps[local_id][tid]["pass_at_1"]) for tid in p_tids) / len(p_tids)
        if loc_acc < 0.75:
            escalate_pillars.add(pid)

    cascade_rows: List[Dict[str, Any]] = []
    cascade_cost = 0.0
    escalated_count = 0
    for tid in common_tids:
        lr = task_maps[local_id][tid]
        fr = task_maps[front_id][tid]
        pid = lr["pillar"]
        needs_esc = (pid in escalate_pillars) or (str(lr.get("failure_reason", "")) in ("format_error", "truncated_thinking", "timeout", "server_error"))
        if needs_esc:
            escalated_count += 1
            cascade_cost += float(lr.get("estimated_cost_usd") or 0.0) + float(fr.get("estimated_cost_usd") or 0.0)
            cascade_rows.append(fr)
        else:
            cascade_cost += float(lr.get("estimated_cost_usd") or 0.0)
            cascade_rows.append(lr)

    cascade_comp = float(w6.compute_all_indices(cascade_rows)["indices"]["composite"] or 0.0)
    cascade_cost = round(cascade_cost, 6)

    def _pct_save(c: float) -> float:
        base = best_frontier["cost_usd"]
        return round(100.0 * (1.0 - c / base), 1) if base > 0 else 0.0

    def _pct_ret(sc: float) -> float:
        base = best_frontier["composite"]
        return round(100.0 * sc / base, 1) if base > 0 else 100.0

    return {
        "common_tasks": len(common_tids),
        "models": [{"model": x["model"], "composite": x["composite"], "cost_usd": x["cost_usd"]} for x in scored_summaries],
        "best_frontier": {"model": best_frontier["model"], "composite": best_frontier["composite"], "cost_usd": best_frontier["cost_usd"]},
        "cheapest_local": {"model": cheapest_local["model"], "composite": cheapest_local["composite"], "cost_usd": cheapest_local["cost_usd"]},
        "oracle_pillar_router": {
            "composite": oracle_comp,
            "cost_usd": oracle_cost,
            "cost_savings_pct": _pct_save(oracle_cost),
            "quality_retention_pct": _pct_ret(oracle_comp),
            "routing_map": pillar_routing,
        },
        "cascade_router": {
            "local_model": local_id,
            "frontier_model": front_id,
            "composite": cascade_comp,
            "cost_usd": cascade_cost,
            "escalated_tasks": escalated_count,
            "escalation_rate_pct": round(100.0 * escalated_count / len(common_tids), 1),
            "cost_savings_pct": _pct_save(cascade_cost),
            "quality_retention_pct": _pct_ret(cascade_comp),
            "escalated_pillars": sorted(escalate_pillars),
        },
    }


def render_router_markdown(sim: Dict[str, Any]) -> str:
    bf = sim["best_frontier"]
    cl = sim["cheapest_local"]
    op = sim["oracle_pillar_router"]
    ca = sim["cascade_router"]
    lines = [
        "# bench-tc Offline Model Router & Cascade Simulation",
        "",
        f"- **Overlapping Tasks Simulated:** `{sim['common_tasks']}` (0 extra API calls)",
        "",
        "| Strategy | Composite | Total Cost (USD) | Quality Retention vs Frontier | Cost Savings |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Best Single Frontier (`{bf['model']}`) | **{bf['composite']:.2f}** | ${bf['cost_usd']:.4f} | 100.0% | 0.0% |",
        f"| Cheapest Local (`{cl['model']}`) | {cl['composite']:.2f} | ${cl['cost_usd']:.4f} | {round(100*cl['composite']/max(bf['composite'],0.01),1):.1f}% | 100.0% |",
        f"| **Oracle Pillar Router** | **{op['composite']:.2f}** | **${op['cost_usd']:.4f}** | **{op['quality_retention_pct']:.1f}%** | **{op['cost_savings_pct']:.1f}%** |",
        f"| **Cascade Router** (`{ca['local_model']}` → `{ca['frontier_model']}`) | **{ca['composite']:.2f}** | **${ca['cost_usd']:.4f}** | **{ca['quality_retention_pct']:.1f}%** | **{ca['cost_savings_pct']:.1f}%** |",
        "",
        "## Oracle Pillar Routing Map",
        "| Pillar | Assigned Model |",
        "| --- | --- |",
    ]
    for pid, mid in sorted(op["routing_map"].items()):
        lines.append(f"| `{pid.upper()}` | `{mid}` |")
    return "\n".join(lines) + "\n"


def render_route_sim_svg(sim: Dict[str, Any]) -> str:
    """Render standalone Quality vs Cost Pareto SVG comparing single models, Oracle & Cascade routers (ID-17)."""
    from bench_tc.reports.pareto import svg_pareto_chart

    pts = [(str(m["model"]), float(m["cost_usd"]), float(m["composite"])) for m in sim.get("models") or []]
    op = sim["oracle_pillar_router"]
    ca = sim["cascade_router"]
    pts.append(("Oracle Pillar Router", float(op["cost_usd"]), float(op["composite"])))
    pts.append(("Cascade Router", float(ca["cost_usd"]), float(ca["composite"])))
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
    op = sim["oracle_pillar_router"]
    ca = sim["cascade_router"]
    print(f"\n[ROUTE-SIM] {sim['common_tasks']} common tasks:")
    print(f"  Best Frontier : {sim['best_frontier']['model']} -> Composite={sim['best_frontier']['composite']:.2f} (${sim['best_frontier']['cost_usd']:.4f})")
    print(f"  Oracle Router : Composite={op['composite']:.2f} (${op['cost_usd']:.4f}, {op['quality_retention_pct']:.1f}% quality, {op['cost_savings_pct']:.1f}% cheaper)")
    print(f"  Cascade Router: Composite={ca['composite']:.2f} (${ca['cost_usd']:.4f}, {ca['escalation_rate_pct']:.1f}% escalated, {ca['cost_savings_pct']:.1f}% cheaper)")
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        svg_path = out_path.with_suffix(".svg")
        svg_path.write_text(svg, encoding="utf-8")
        print(f"[ROUTE-SIM] wrote {out_path} & {svg_path}")
    return 0
