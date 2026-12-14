"""
bench-tc Interactive Failure & Trace Inspector (`bench-tc inspect`)
===================================================================
Reads `results.json` + `traces.jsonl` from any run directory to group failures by
root cause (`failure_reason`) and drill down into exact prompt, thinking, tool calls,
grader details, and latency/token/cost telemetry.
"""
from __future__ import annotations

import collections
import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple


def _resolve_run_dir(target: Optional[pathlib.Path], default_runs_dir: pathlib.Path) -> Optional[pathlib.Path]:
    if target is not None:
        if target.is_file() and target.name == "results.json":
            return target.parent
        if target.is_dir() and (target / "results.json").exists():
            return target
        # Maybe user passed a runs parent dir -> pick latest
        if target.is_dir():
            cands = sorted(target.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            return cands[0].parent if cands else None
    cands = sorted(default_runs_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0].parent if cands else None


def _load_traces(run_dir: pathlib.Path) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    idx: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    tp = run_dir / "traces.jsonl"
    if not tp.exists():
        return idx
    for ln in tp.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            m = str(obj.get("model") or "")
            t = str(obj.get("task_id") or "")
            if t:
                idx[(m, t)].append(obj)
        except Exception:
            continue
    return idx


def cmd_inspect(
    run_target: Optional[pathlib.Path],
    default_runs_dir: pathlib.Path,
    *,
    model: Optional[str] = None,
    task_id: Optional[str] = None,
    failures_only: bool = True,
    limit: int = 25,
) -> int:
    from bench_tc import ui as _u

    run_dir = _resolve_run_dir(run_target, default_runs_dir)
    if not run_dir or not (run_dir / "results.json").exists():
        print(_u.yellow("[INSPECT] No results.json found. Run `bench-tc run` first or pass a run directory."))
        return 1

    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    models_list = res.get("models") or []
    if not models_list:
        print(_u.yellow(f"[INSPECT] {run_dir / 'results.json'} contains no scored models."))
        return 1

    if model:
        matched = [m for m in models_list if model.lower() in str(m.get("model", "")).lower()]
        mr = matched[0] if matched else models_list[0]
    else:
        mr = models_list[0]

    m_name = str(mr.get("model", "unknown"))
    tasks = mr.get("tasks") or []
    traces = _load_traces(run_dir)

    # Single-task drilldown
    if task_id:
        t_hits = [t for t in tasks if t.get("task_id") == task_id or task_id in str(t.get("task_id", ""))]
        if not t_hits:
            print(_u.red(f"[INSPECT] Task '{task_id}' not found for model '{m_name}' in {run_dir.name}."))
            return 1
        t = t_hits[0]
        tid = str(t["task_id"])
        passed = (t.get("pass_at_1") or 0.0) >= 1.0
        status_s = _u.green("PASS") if passed else (_u.yellow("SKIP") if t.get("pass_at_1") is None else _u.red("FAIL"))
        wall_s = f"{t['wall_s']}s" if t.get("wall_s") is not None else "—"
        ttft_s = f"{t['ttft_s']}s" if t.get("ttft_s") is not None else "—"
        dec_s = f"{t['decode_tps']} tok/s" if t.get("decode_tps") is not None else "—"
        lines = [
            f"{_u.bold(tid)}  ({t.get('pillar', '?').upper()})  [{status_s}]  model={_u.cyan(m_name)}",
            f"pass@1={t.get('pass_at_1')}  partial={t.get('partial_score', t.get('pass_at_1'))}  reason={t.get('failure_reason', t.get('status', 'NONE'))}",
            f"wall={wall_s}  ttft={ttft_s}  decode={dec_s}  cost=${t.get('estimated_cost_usd', 0.0):.5f}",
        ]
        if t.get("details"):
            lines.append(f"grader: {str(t['details'])[:160]}")
        print()
        print(_u._box(lines, _u.SEA_PANEL))

        t_traces = traces.get((m_name, tid)) or traces.get(("", tid)) or []
        if not t_traces:
            print(_u.dim("  (No trace entries recorded in traces.jsonl for this task.)"))
        else:
            for idx_k, tr in enumerate(t_traces[:3], 1):
                print(_u.bold(f"\n  ── Trial {idx_k} Trace ──"))
                if tr.get("details"):
                    print(f"  {_u.yellow('Grader:')} {tr['details']}")
                if tr.get("failure_reason"):
                    print(f"  {_u.red('Failure:')} {tr['failure_reason']}")
                if tr.get("thinking"):
                    th = str(tr["thinking"])
                    print(f"  {_u.dim('Thinking:')} {th[:400]}{'…' if len(th) > 400 else ''}")
                if tr.get("content") is not None:
                    ans = str(tr["content"])
                    print(f"  {_u.cyan('Response:')} {ans[:600]}{'…' if len(ans) > 600 else ''}")
                if tr.get("tool_calls"):
                    print(f"  {_u.green('Tool calls:')} {json.dumps(tr['tool_calls'], ensure_ascii=False)[:500]}")
                if tr.get("trajectory"):
                    print(f"  {_u.green('Agent turns:')} {len(tr['trajectory'])}")
                    for turn in tr["trajectory"][:8]:
                        print(f"    • {str(turn)[:140]}")
        print()
        return 0

    # Summary view: group failures by failure_reason + pillar
    scored = [t for t in tasks if t.get("pass_at_1") is not None]
    failed = [t for t in scored if float(t.get("pass_at_1", 0.0)) < 1.0]
    skipped = [t for t in tasks if t.get("pass_at_1") is None]
    reason_counts = collections.Counter(str(t.get("failure_reason") or t.get("status") or "WRONG_ANSWER") for t in failed)
    pillar_fails = collections.Counter(str(t.get("pillar") or "?") for t in failed)

    print(_u.bold(f"\n  FAILURE INSPECTOR — {m_name}  ({run_dir.name})\n"))
    print(f"    scored={len(scored)}  passed={_u.green(str(len(scored) - len(failed)))}  "
          f"failed={_u.red(str(len(failed)))}  skipped={_u.dim(str(len(skipped)))}")
    if reason_counts:
        print(_u.bold("\n  By Failure Reason:"))
        for r, cnt in reason_counts.most_common():
            print(f"    {r:<24} {_u.red(str(cnt))}")
    if pillar_fails:
        print(_u.bold("\n  By Pillar:"))
        print("    " + "  ".join(f"{_u.pillar_col(p, p.upper())}:{c}" for p, c in sorted(pillar_fails.items())))

    rows = failed if failures_only else scored
    if rows:
        print(_u.bold(f"\n  {'Failed' if failures_only else 'Scored'} Tasks (showing {min(limit, len(rows))}/{len(rows)}):"))
        for t in rows[:limit]:
            tid = str(t.get("task_id", ""))
            p = str(t.get("pillar", ""))
            rsn = str(t.get("failure_reason") or t.get("status") or ("PASS" if (t.get("pass_at_1") or 0) >= 1.0 else "FAIL"))
            det = str(t.get("details") or "")[:68]
            print(f"    {_u.pillar_col(p, p.upper())}  {tid:<26} {rsn:<20} {_u.dim(det)}")
        print(_u.dim(f"\n  Drill down: bench-tc inspect {run_dir} --model {m_name} --task <task_id>\n"))
    else:
        print(_u.green("\n  ✓ Zero failures!\n"))
    return 0
