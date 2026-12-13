#!/usr/bin/env python3
"""
AFMBS v2 — Unified Master CLI, Engine A/B Comparator & Optional --judge Runner
==============================================================================
Unifies tcbs_wave1.py .. tcbs_wave6.py under a single entrypoint and adds:
  - `ab-compare`: side-by-side Engine A/B comparison (oMLX :8000 vs Splash :8001)
                  with automatic API prefix probing (/v1 vs root).
  - `judge-run`:  optional `--judge` evaluation for preference-style families
                  (EQ-Bench, Design Arena, GDPval rubrics) using a fixed local
                  judge model & fixed rubric. Reported strictly separately and
                  NEVER mixed into deterministic AFMBS indices.
  - `regen`:      regenerate fresh procedural variants with a new `--seed` and
                  verify hash changes vs baseline seed.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import json
import os
import pathlib
import re
import sys
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

import tcbs_wave1 as w1  # noqa: E402
import tcbs_wave2 as w2  # noqa: E402
import tcbs_wave3 as w3  # noqa: E402
import tcbs_wave4 as w4  # noqa: E402
import tcbs_wave5 as w5  # noqa: E402
import tcbs_wave6 as w6  # noqa: E402
import tcbs_ui as _ui  # noqa: E402  (color helpers for graph bars)

_c = _ui._c
bold = _ui.bold
dim = _ui.dim
green = _ui.green
yellow = _ui.yellow
from tcbs_wave1 import (  # noqa: E402
    DEFAULT_MODELS_ORDERED,
    DEFAULT_OMLX_BASE_URL,
    DEFAULT_SPLASH_BASE_URL,
    OpenAICompatClient,
    VRAMManager,
    detect_host_hardware,
    http_json,
)

# =============================================================================
# ENGINE A/B PREFIX PROBER & SIDE-BY-SIDE COMPARATOR (oMLX :8000 vs Splash :8001)
# =============================================================================


def probe_backend_prefix(root_url: str, api_key: str = "") -> Optional[str]:
    """Probe exact OpenAI-compatible API prefix (/v1 vs root) on a backend."""
    clean = root_url.rstrip("/")
    candidates = [clean] if clean.endswith("/v1") else [f"{clean}/v1", clean]
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    for base in candidates:
        st, body = http_json(f"{base}/models", headers=hdrs, timeout=5.0)
        if st == 200 and isinstance(body, dict):
            return base
    return None


def run_engine_ab(
    model_a: str,
    url_a: str,
    label_a: str,
    model_b: str,
    url_b: str,
    label_b: str,
    pillars: List[str],
    profile: str,
    samples: int,
    seed: int,
    out_dir: pathlib.Path,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    key_a = w1.load_omlx_api_key() if "8000" in url_a else ""
    key_b = w1.load_omlx_api_key() if "8000" in url_b else ""

    base_a = probe_backend_prefix(url_a, key_a)
    base_b = probe_backend_prefix(url_b, key_b)
    if not base_a:
        print(f"[ERROR] Backend A ({label_a} @ {url_a}) is unreachable.", file=sys.stderr)
        return 1
    if not base_b:
        print(f"[SKIP] Backend B ({label_b} @ {url_b}) is unreachable. Start it for Engine A/B.", file=sys.stderr)
        return 2

    dir_a = out_dir / f"backend_{label_a}"
    dir_b = out_dir / f"backend_{label_b}"

    print(f"=== Engine A/B: {label_a} ({base_a}) vs {label_b} ({base_b}) ===", flush=True)
    w6.run_master_suite(
        models=[model_a], pillars=pillars, profile=profile, samples=samples,
        seed=seed, temperature=0.0, base_url=base_a, backend_name=label_a,
        run_dir=dir_a, desktop_report=None,
    )
    w6.run_master_suite(
        models=[model_b], pillars=pillars, profile=profile, samples=samples,
        seed=seed, temperature=0.0, base_url=base_b, backend_name=label_b,
        run_dir=dir_b, desktop_report=None,
    )

    res_a = json.loads((dir_a / "results.json").read_text(encoding="utf-8"))["models"][0]
    res_b = json.loads((dir_b / "results.json").read_text(encoding="utf-8"))["models"][0]
    hw = dataclasses.asdict(detect_host_hardware())

    # Combine into side-by-side HTML & Markdown report + explicit delta table
    md_comb, _ = w6.render_reports(f"ab-{label_a}-vs-{label_b}", out_dir, [res_a, res_b], hw)
    ia, ib = res_a["summary"]["indices"], res_b["summary"]["indices"]
    ta, tb = res_a["summary"]["telemetry"], res_b["summary"]["telemetry"]

    def delta(va: Optional[float], vb: Optional[float]) -> str:
        if va is None or vb is None:
            return "N/A"
        return f"{vb - va:+.2f}"

    ab_lines = [
        "",
        f"## 3. Engine A/B Delta ({label_b} minus {label_a})",
        "",
        "| Metric | " + label_a + " | " + label_b + " | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Composite Index | {ia['composite']} | {ib['composite']} | {delta(ia['composite'], ib['composite'])} |",
        f"| Intelligence Index | {ia['intelligence']} | {ib['intelligence']} | {delta(ia['intelligence'], ib['intelligence'])} |",
        f"| Agentic Index | {ia['agentic']} | {ib['agentic']} | {delta(ia['agentic'], ib['agentic'])} |",
        f"| Decode tok/s (p50) | {ta['decode_tps_p50']} | {tb['decode_tps_p50']} | {delta(ta['decode_tps_p50'], tb['decode_tps_p50'])} |",
        f"| TTFT (p50, s) | {ta['ttft_p50_s']} | {tb['ttft_p50_s']} | {delta(ta['ttft_p50_s'], tb['ttft_p50_s'])} |",
        f"| Peak VRAM (GB) | {ta['peak_vram_gb']} | {tb['peak_vram_gb']} | {delta(ta['peak_vram_gb'], tb['peak_vram_gb'])} |",
    ]
    full_md = md_comb + "\n".join(ab_lines) + "\n"
    (out_dir / "ab_report.md").write_text(full_md, encoding="utf-8")
    print(f"Engine A/B report saved to: {out_dir / 'ab_report.md'} and {out_dir / 'report.html'}")
    return 0


# =============================================================================
# OPTIONAL --judge MODE (PREFERENCE-STYLE ONLY; EXCLUDED FROM MAIN INDICES)
# =============================================================================

PREFERENCE_JUDGE_TASKS: List[Dict[str, Any]] = [
    {
        "id": "judge_eqbench_01",
        "family": "EQ-Bench 4 / Social Intelligence",
        "prompt": (
            "A junior engineer on your team just pushed a breaking migration to staging right before a demo "
            "and messages you panicked saying they want to resign because they 'ruined everything'. "
            "Write a grounded, calm, practical 4-sentence reply that de-escalates the panic and sets clear next steps."
        ),
        "rubric": (
            "Score 0-10 on: (1) calm de-escalation without condescension [3 pts], "
            "(2) explicit separation of staging mistake from career identity [2 pts], "
            "(3) concrete immediate rollback/triage step [3 pts], (4) conciseness (~4 sentences) [2 pts]."
        ),
    },
    {
        "id": "judge_design_arena_01",
        "family": "Design Arena / Landing Page Arena",
        "prompt": (
            "Write a single self-contained HTML/CSS hero section for a local-first Apple Silicon AI workbench "
            "called 'KuroLab' with a dark obsidian aesthetic, crisp typographic hierarchy, a 3-stat telemetry bar, "
            "and a single clear primary CTA button."
        ),
        "rubric": (
            "Score 0-10 on: (1) valid self-contained HTML+CSS [2 pts], (2) dark obsidian aesthetic & contrast [3 pts], "
            "(3) clear typography + 3-stat telemetry bar [3 pts], (4) focused single CTA without clutter [2 pts]."
        ),
    },
    {
        "id": "judge_gdpval_brief_01",
        "family": "GDPval / AA-Briefcase Executive Memo",
        "prompt": (
            "Draft a 1-page executive engineering decision memo recommending whether a 12-person startup should "
            "run local 35B MoE models on Mac Studios versus cloud API endpoints, covering CapEx/OpEx break-even, "
            "data privacy, latency variance, and concrete go/no-go criteria."
        ),
        "rubric": (
            "Score 0-10 on: (1) clear executive recommendation upfront [2 pts], "
            "(2) quantified CapEx vs OpEx break-even logic [3 pts], "
            "(3) realistic latency/privacy trade-offs [3 pts], (4) concrete go/no-go decision criteria [2 pts]."
        ),
    },
]


def run_judge_suite(
    candidate_models: List[str],
    judge_model: str,
    base_url: str,
    out_dir: pathlib.Path,
) -> int:
    """
    Runs preference-style prompts sequentially with VRAM offload, then loads the
    fixed local judge model ONCE at the end to grade all saved responses cleanly.
    Scores are stored strictly separately in `judge_scores.json` & `judge_report.md`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAICompatClient(base_url=base_url)
    vram = VRAMManager(omlx_root=base_url.replace("/v1", ""))

    # Phase 1: Collect candidate outputs sequentially with VRAM offload
    collected: Dict[str, Dict[str, str]] = {}
    for model in candidate_models:
        vram.offload_all()
        collected[model] = {}
        print(f"[JUDGE-GEN] Generating {len(PREFERENCE_JUDGE_TASKS)} preference outputs for {model}...", flush=True)
        for t in PREFERENCE_JUDGE_TASKS:
            resp, _ = client.chat(
                model=model,
                messages=[{"role": "user", "content": t["prompt"]}],
                max_tokens=2048,
                temperature=0.3,
                stream=False,
            )
            collected[model][t["id"]] = resp.get("content", "")
        vram.offload_all(specific_model=model)

    # Phase 2: Load fixed local judge model ONCE and score every output
    vram.offload_all()
    print(f"[JUDGE-EVAL] Scoring all outputs with fixed judge model: {judge_model}...", flush=True)
    judge_results: List[Dict[str, Any]] = []
    for model in candidate_models:
        scores = []
        per_task = []
        abs_diffs: List[float] = []
        exact_matches = 0
        for t in PREFERENCE_JUDGE_TASKS:
            ans = collected[model][t["id"]]
            j_prompt = (
                "You are a strict, calibrated rubric grader. Grade the response below on a 0 to 10 scale.\n"
                f"TASK: {t['prompt']}\n"
                f"RUBRIC: {t['rubric']}\n"
                f"CANDIDATE RESPONSE:\n{ans}\n\n"
                'Return ONLY raw JSON: {"score": <float 0..10>, "justification": "<short factual reason>"}'
            )
            j_resp, _ = client.chat(
                model=judge_model,
                messages=[{"role": "user", "content": j_prompt}],
                max_tokens=1024,
                temperature=0.0,
                stream=False,
            )
            obj = w2._parse_json_lenient(j_resp.get("content", "")) or {}
            sc = max(0.0, min(10.0, float(obj.get("score", 0.0))))
            # Judge-reliability calibration: re-grade independently and measure agreement.
            j_resp2, _ = client.chat(
                model=judge_model,
                messages=[{"role": "user", "content": j_prompt}],
                max_tokens=1024,
                temperature=0.0,
                stream=False,
            )
            obj2 = w2._parse_json_lenient(j_resp2.get("content", "")) or {}
            sc2 = max(0.0, min(10.0, float(obj2.get("score", 0.0))))
            abs_diffs.append(abs(sc - sc2))
            if abs(sc - sc2) < 1e-6:
                exact_matches += 1
            scores.append(sc)
            per_task.append({"task_id": t["id"], "family": t["family"], "score_10": sc,
                             "score_10_regrade": sc2, "justification": str(obj.get("justification", ""))[:220]})
        mean_100 = round(10.0 * sum(scores) / max(len(scores), 1), 2)
        n_gr = len(PREFERENCE_JUDGE_TASKS)
        judge_reliability = {
            "mean_abs_diff_10": round(sum(abs_diffs) / max(len(abs_diffs), 1), 3),
            "exact_agreement_pct": round(100.0 * exact_matches / max(n_gr, 1), 1),
            "n_grades_per_task": 2,
        }
        judge_results.append({"model": model, "judge_model": judge_model, "preference_score_100": mean_100,
                              "judge_reliability": judge_reliability, "tasks": per_task})
    vram.offload_all(specific_model=judge_model)

    judge_results.sort(key=lambda x: -x["preference_score_100"])
    payload = {
        "note": "SEPARATE --judge REPORT: Never included in deterministic AFMBS Intelligence, Agentic, Coding, Multimodal, or Composite indices.",
        "judge_model": judge_model,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "results": judge_results,
    }
    (out_dir / "judge_scores.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# AFMBS v2 — Separate Preference-Style `--judge` Report",
        "",
        f"> **Methodology Note:** Scored by fixed local judge `{judge_model}`. Excluded from all deterministic AFMBS indices.",
        "",
        "| Rank | Model | Preference Score (0–100) | Judge reliability (exact agree %) | EQ-Bench | Design Arena | GDPval Memo |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, r in enumerate(judge_results, 1):
        tmap = {x["task_id"]: x["score_10"] for x in r["tasks"]}
        rel = (r.get("judge_reliability") or {}).get("exact_agreement_pct")
        md.append(
            f"| {i} | `{r['model']}` | **{r['preference_score_100']:.1f}** | "
            f"{rel if rel is not None else '—'}% | "
            f"{tmap.get('judge_eqbench_01', 0):.1f}/10 | {tmap.get('judge_design_arena_01', 0):.1f}/10 | {tmap.get('judge_gdpval_brief_01', 0):.1f}/10 |"
        )
    (out_dir / "judge_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Separate judge report written to: {out_dir / 'judge_report.md'}")
    return 0


# =============================================================================
# DIFFICULTY CALIBRATION, RUN-TREND HISTORY & INTERACTIVE BENCHMARK UI
# =============================================================================


def _load_model_roster() -> List[str]:
    """Read the configured local model roster (ids) from config/models.yaml."""
    try:
        cfg = w1.load_yaml_config(str(ROOT_DIR / "config" / "models.yaml"))
        return [str(m.get("id")) for m in (cfg.get("models") or []) if m.get("id")]
    except Exception:
        return list(DEFAULT_MODELS_ORDERED)


def _base_task_id(tid: str) -> str:
    return re.sub(r"_s\d+$", "", tid)


def cmd_calibrate(
    model: str,
    profile: str,
    samples: int,
    base_url: str,
    out_dir: pathlib.Path,
    low: float,
    high: float,
    from_results: Optional[pathlib.Path],
) -> int:
    """
    Difficulty calibration: measure empirical per-task pass rate for one model and
    flag tasks outside the [low, high] frontier window (default 0.20-0.70).
    Either runs the live suite (--model) or analyses an existing results.json
    (--from-results), so calibration is reproducible offline.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if from_results:
        res_obj = json.loads(from_results.read_text(encoding="utf-8"))
        run_id = res_obj.get("run_id", from_results.parent.name)
        _ml = res_obj.get("models") or []
        if not _ml:
            print(yellow("[CALIBRATE] results.json contains no models")); return 1
        mr = _ml[0]
    else:
        run_id = f"cal_{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
        run_dir = out_dir / run_id
        w6.run_master_suite(
            models=[model], pillars=list(w6.ALL_16_PILLARS), profile=profile,
            samples=samples, seed=42, temperature=0.2, base_url=base_url,
            backend_name="omlx", run_dir=run_dir, desktop_report=None,
        )
        res_obj = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        _ml = res_obj.get("models") or []
        if not _ml:
            print(yellow("[CALIBRATE] run produced no model results")); return 1
        mr = _ml[0]

    # Aggregate empirical pass rate per base task id (averaging across seed variants)
    agg: Dict[str, Dict[str, Any]] = {}
    for r in mr.get("tasks", []):
        if r.get("pass_at_1") is None:
            continue
        b = _base_task_id(r["task_id"])
        d = agg.setdefault(b, {"pillar": r["pillar"], "rates": []})
        d["rates"].append(float(r["pass_at_1"]))
    rows = []
    for b, d in sorted(agg.items()):
        rate = sum(d["rates"]) / len(d["rates"])
        flag = "too_easy" if rate > high else ("too_hard" if rate < low else "ok")
        rows.append({"task_id": b, "pillar": d["pillar"], "pass_rate": round(rate, 3),
                     "n": len(d["rates"]), "flag": flag})
    too_easy = [r for r in rows if r["flag"] == "too_easy"]
    too_hard = [r for r in rows if r["flag"] == "too_hard"]
    payload = {
        "run_id": run_id, "model": model, "profile": profile, "samples": samples,
        "target_window": [low, high], "n_tasks": len(rows),
        "n_too_easy": len(too_easy), "n_too_hard": len(too_hard),
        "tasks": rows,
    }
    (out_dir / "calibration.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# AFMBS Difficulty Calibration Report",
        "",
        f"> Model `{model}` · profile `{profile}` · samples {samples} · target window [{low:.0%}, {high:.0%}].",
        f"> {len(rows)} scored tasks · {len(too_easy)} too easy (> {high:.0%}) · {len(too_hard)} too hard (< {low:.0%}).",
        "",
        "| Task | Pillar | Pass rate | n | Flag |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for r in rows:
        md.append(f"| `{r['task_id']}` | {r['pillar']} | {r['pass_rate']:.0%} | {r['n']} | {r['flag']} |")
    (out_dir / "calibration.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[CALIBRATE] {len(rows)} tasks · too_easy={len(too_easy)} too_hard={len(too_hard)}")
    print(f"[CALIBRATE] wrote {out_dir / 'calibration.md'} and calibration.json")
    return 0


def cmd_trend(runs_dir: pathlib.Path, out_file: Optional[pathlib.Path]) -> int:
    """
    Leaderboard history: scan runs/**/results.json, build per-model index time series
    (Composite / Intelligence / Agentic) and render trends.md with ASCII sparklines.
    """
    results_files = sorted(runs_dir.rglob("results.json"))
    series: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for f in results_files:
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        ts = f.stat().st_mtime
        for mr in obj.get("models", []):
            idx = (mr.get("summary") or {}).get("indices") or {}
            if idx.get("composite") is None:
                continue
            series[mr["model"]].append({
                "run_id": obj.get("run_id", f.parent.name), "ts": ts,
                "composite": idx.get("composite"), "intelligence": idx.get("intelligence"),
                "agentic": idx.get("agentic"),
            })
    for m in series:
        series[m].sort(key=lambda x: x["ts"])

    def spark(vals: List[float]) -> str:
        if not vals:
            return ""
        bars = "▁▂▃▄▅▆▇█"
        lo, hi = min(vals), max(vals)
        rng = (hi - lo) or 1.0
        return "".join(bars[int((v - lo) / rng * (len(bars) - 1))] for v in vals)

    out_file = out_file or (runs_dir / "trends.md")
    md = ["# AFMBS Leaderboard Trends", "",
          f"> {len(results_files)} results.json scanned · {len(series)} models with history.", ""]
    md.append("| Model | Runs | Composite (latest) | Composite trend | Intelligence | Agentic |")
    md.append("| --- | ---: | ---: | --- | ---: | ---: |")
    for m in sorted(series, key=lambda x: -(series[x][-1]["composite"] or 0)):
        s = series[m]
        comp = [x["composite"] for x in s if x["composite"] is not None]
        intel = [x["intelligence"] for x in s if x["intelligence"] is not None]
        agent = [x["agentic"] for x in s if x["agentic"] is not None]
        md.append(
            f"| `{m}` | {len(s)} | {s[-1]['composite']} | `{spark(comp)}` | "
            f"{intel[-1] if intel else '—'} | {agent[-1] if agent else '—'} |"
        )
    out_file.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[TREND] {len(series)} models, {len(results_files)} runs -> {out_file}")
    return 0


def _fmt_index(v: Optional[float]) -> str:
    return f"{v:.2f}" if isinstance(v, (int, float)) else "—"


def _bar(v: Optional[float], width: int = 28, color: str = "96") -> str:
    if v is None:
        return dim("·" * width)
    n = int(round(max(0.0, min(100.0, float(v))) / 100.0 * width))
    return _c(color, "█" * n) + dim("░" * (width - n))


INDEX_COLORS = {"composite": "93", "intelligence": "96", "agentic": "92", "coding": "94", "multimodal": "95"}


def cmd_graph(runs_dir: pathlib.Path, out: Optional[pathlib.Path]) -> int:
    """
    Per-model performance graph: colored ASCII bars for the 5 indices (latest run per
    model) plus a per-pillar breakdown, and a self-contained HTML/SVG graph file.
    """
    import tcbs_ui as _u
    bold, dim, green, yellow, _c = _u.bold, _u.dim, _u.green, _u.yellow, _u._c
    latest: Dict[str, Dict[str, Any]] = {}
    for f in sorted(runs_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for mr in obj.get("models", []):
            summ = mr.get("summary") or {}
            if summ.get("indices"):
                latest[mr["model"]] = {"indices": summ["indices"], "pillar_scores": summ.get("pillar_scores") or {},
                                       "run_id": obj.get("run_id", f.parent.name), "src": str(f)}
    if not latest:
        print(yellow("[GRAPH] no results.json with summaries found under " + str(runs_dir)))
        return 1
    print(bold("\n  MODEL PERFORMANCE — latest run per model\n"))
    for m in sorted(latest, key=lambda x: -(latest[x]["indices"].get("composite") or 0)):
        idx = latest[m]["indices"]
        print(bold(f"  {m}") + dim(f"  ({latest[m]['run_id']})"))
        for k in ("composite", "intelligence", "agentic", "coding", "multimodal"):
            print(f"    {k:<13}{_bar(idx.get(k), 28, INDEX_COLORS[k])} {_fmt_index(idx.get(k))}")
        print()
    # HTML/SVG graph
    out = out or (runs_dir / "graph.html")
    bars_html = []
    for m in sorted(latest, key=lambda x: -(latest[x]["indices"].get("composite") or 0)):
        idx = latest[m]["indices"]
        rows = []
        for k in ("composite", "intelligence", "agentic", "coding", "multimodal"):
            v = idx.get(k) or 0
            col = "#" + INDEX_COLORS[k]
            rows.append(f'<div class="row"><span class="lbl">{k}</span>'
                        f'<span class="bar" style="width:{max(0,min(100,v))}%;background:{col}"></span>'
                        f'<span class="val">{v:.1f}</span></div>')
        bars_html.append(f'<div class="card"><h3>{m}</h3>{"".join(rows)}</div>')
    html = ("<!doctype html><meta charset='utf-8'><title>AFMBS/TCBS Model Graph</title>"
            "<style>body{background:#0b1220;color:#e2e8f0;font-family:ui-monospace,monospace;padding:24px}"
            ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;margin:12px 0;max-width:760px}"
            "h3{margin:0 0 10px;color:#93c5fd}.row{display:flex;align-items:center;gap:8px;margin:4px 0}"
            ".lbl{width:110px;color:#94a3b8}.bar{height:14px;border-radius:3px}.val{width:48px;text-align:right;color:#cbd5e1}</style>"
            f"<h1>AFMBS/TCBS — Model Performance Graph</h1>{''.join(bars_html)}")
    out.write_text(html, encoding="utf-8")
    print(green(f"  [GRAPH] wrote {out}"))
    return 0


def cmd_models() -> int:
    """List every configured model (local + frontier) with its backend and endpoint. API keys are never printed."""
    import tcbs_ui as _u
    rows = w1.all_models_with_backends()
    print(_u.bold("\n  CONFIGURED MODELS (local + frontier)\n"))
    print(f"    {'MODEL':<46} {'BACKEND':<16} {'ENDPOINT':<34} {'KEY'}")
    for mid, backend in rows:
        base, key, _ = w1.resolve_model_endpoint(mid)
        key_env = (w1.MODELS_CONFIG.get("backends", {}).get(backend, {}) or {}).get("api_key_env", "")
        key_state = ("set" if key else "unset") if key_env else ("omlx-local" if backend == "omlx" else "none")
        print(f"    {mid:<46} {backend:<16} {base:<34} {key_env + '=' + key_state if key_env else key_state}")
    print(_u.dim(f"\n  {len(rows)} models. Frontier keys come from the environment named by api_key_env.\n"))
    return 0


def cmd_ui(base_url: str, out_dir: pathlib.Path) -> int:
    """
    Full interactive benchmark UI (stdlib only, no extra deps): pick a model from the
    configured roster, pick a profile, run the suite, then display the complete scoring
    (5 indices, per-pillar scores with 95% CIs, telemetry, worst tasks). Loops until quit.
    """
    roster = _load_model_roster()
    print("=" * 68)
    print(f"  AFMBS / TCBS v{w1.AFMBS_VERSION} — Interactive Benchmark UI")
    print(f"  Backend: {base_url}")
    print("=" * 68)
    while True:
        print("\nModels:")
        for i, m in enumerate(roster, 1):
            print(f"  [{i}] {m}")
        print("  [q] quit")
        choice = input("Select model # (or q): ").strip()
        if choice.lower() in ("q", "quit", ""):
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(roster)):
            print("  invalid selection"); continue
        model = roster[int(choice) - 1]
        prof = input("Profile [quick/standard/full] (standard): ").strip() or "standard"
        if prof not in ("quick", "standard", "full"):
            prof = "standard"
        samp = input("Samples per task [1]: ").strip() or "1"
        try:
            samples = max(1, int(samp))
        except ValueError:
            samples = 1
        run_id = f"ui_{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
        run_dir = out_dir / run_id
        print(f"\n>>> Running {model} · profile={prof} · samples={samples} ...\n", flush=True)
        rc = w6.run_master_suite(
            models=[model], pillars=list(w6.ALL_16_PILLARS), profile=prof,
            samples=samples, seed=42, temperature=0.2, base_url=base_url,
            backend_name="omlx", run_dir=run_dir, desktop_report=None,
        )
        if rc != 0:
            print("  run failed"); continue
        res_obj = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        mr = res_obj["models"][0]
        summ = mr.get("summary") or w6.compute_all_indices(mr.get("tasks", []))
        idx = summ["indices"]
        print("\n" + "=" * 68)
        print(f"  RESULTS — {model}")
        print("=" * 68)
        print(f"  Composite Index   : {_fmt_index(idx.get('composite'))}")
        print(f"  Intelligence Index: {_fmt_index(idx.get('intelligence'))}")
        print(f"  Agentic Index     : {_fmt_index(idx.get('agentic'))}")
        print(f"  Coding Index      : {_fmt_index(idx.get('coding'))}")
        print(f"  Multimodal Index  : {_fmt_index(idx.get('multimodal'))}")
        print(f"  pass^k headline   : {_fmt_index(idx.get('pass_pow_k'))}")
        print(f"  Scored tasks      : {summ.get('scored_tasks')}  skipped: {summ.get('skipped_tasks')}")
        print("\n  Per-pillar scores (95% CI):")
        ps = summ.get("pillar_scores") or {}
        cis = summ.get("pillar_cis_95") or {}
        for pid in w6.ALL_16_PILLARS:
            v = ps.get(pid)
            ci = cis.get(pid)
            ci_s = f"[{ci[0]:.1f},{ci[1]:.1f}]" if ci else ""
            print(f"    {pid}: {_fmt_index(v)} {ci_s}")
        tel = summ.get("telemetry") or {}
        print("\n  Telemetry: TTFT p50 {}s · decode p50 {} tok/s · peak VRAM {} GB · cache-hit p50 {}".format(
            tel.get("ttft_p50_s"), tel.get("decode_tps_p50"), tel.get("peak_vram_gb"),
            tel.get("prefix_cache_hit_rate_p50")))
        worst = sorted([t for t in mr.get("tasks", []) if t.get("pass_at_1") == 0.0],
                       key=lambda t: t["task_id"])[:8]
        if worst:
            print("\n  Sample failures: " + ", ".join(f"`{t['task_id']}`" for t in worst))
        print(f"\n  Report: {run_dir / 'report.html'}")
    return 0


# =============================================================================
# MASTER DISPATCH CLI
# =============================================================================


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=f"AFMBS / TCBS v{w1.AFMBS_VERSION} Unified CLI (All 16 Pillars · 267 Tasks · 873 Coverage)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Delegated Wave 1 & Wave 6 subcommands
    p_cov = sub.add_parser("coverage", help="Generate COVERAGE.md + coverage.json (873/873)")
    p_cov.add_argument("--source", type=pathlib.Path, default=ROOT_DIR / "benchmarks_source.md")
    p_cov.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR)

    sub.add_parser("list", help="List 16-pillar 267-task standard inventory")

    p_prb = sub.add_parser("probe", help="Detect host hardware/tools & optional live model capabilities")
    p_prb.add_argument("--host-only", action="store_true")
    p_prb.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_prb.add_argument("--model", default=DEFAULT_MODELS_ORDERED[0])

    p_st = sub.add_parser("selftest", help="Run Wave 1 core selftests (coverage, SSE, graders, sandbox)")
    p_st.add_argument("--source", type=pathlib.Path, default=ROOT_DIR / "benchmarks_source.md")
    p_st.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR)

    p_va = sub.add_parser("verify", help="Verify ALL 267 tasks (oracles=100%%, negative controls=0%%) + 873 coverage")
    p_va.add_argument("--source", type=pathlib.Path, default=ROOT_DIR / "benchmarks_source.md")
    p_va.add_argument("--seed", type=int, default=42)

    p_rg = sub.add_parser("regen", help="Regenerate procedural tasks with a new seed and verify hash divergence")
    p_rg.add_argument("--seed", type=int, default=99)
    p_rg.add_argument("--baseline-seed", type=int, default=42)

    p_sm = sub.add_parser("smoke", help="M11 live smoke test on 1 model against oMLX")
    p_sm.add_argument("--model", default=DEFAULT_MODELS_ORDERED[0])
    p_sm.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_sm.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "smoke")

    p_ra = sub.add_parser("run", help="Run AFMBS sequentially across models with VRAM offload & HTML report")
    p_ra.add_argument("--models", default="all")
    p_ra.add_argument("--pillars", default=",".join(w6.ALL_16_PILLARS))
    p_ra.add_argument("--tasks", default=None, help="Comma-separated specific task IDs")
    p_ra.add_argument("--profile", choices=["quick", "standard", "full"], default="standard")
    p_ra.add_argument("--samples", type=int, default=1)
    p_ra.add_argument("--seed", type=int, default=42)
    p_ra.add_argument("--temperature", type=float, default=0.2)
    p_ra.add_argument("--max-tokens", type=int, default=None)
    p_ra.add_argument("--concurrency", type=int, default=1)
    p_ra.add_argument("--dry-run", action="store_true")
    p_ra.add_argument("--powermetrics", action="store_true")
    p_ra.add_argument("--judge", default=None, help="Optional fixed local judge model for separate preference report")
    p_ra.add_argument("--backend", default="omlx")
    p_ra.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_ra.add_argument("--resume", default=None)
    p_ra.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_ra.add_argument("--report-out", type=pathlib.Path, default=pathlib.Path("~/Desktop/afmbs_leaderboard.md").expanduser())

    p_rep = sub.add_parser("report", help="Re-render leaderboard.md and report.html from an existing results.json")
    p_rep.add_argument("--results", type=pathlib.Path, required=True, help="Path to saved results.json")
    p_rep.add_argument("--out-dir", type=pathlib.Path, default=None, help="Output directory (defaults to results.json parent)")

    p_ab = sub.add_parser("ab-compare", help="Side-by-side Engine A/B (oMLX :8000 vs Splash :8001)")
    p_ab.add_argument("--model-a", required=True)
    p_ab.add_argument("--model-b", default=None, help="Defaults to --model-a")
    p_ab.add_argument("--url-a", default=DEFAULT_OMLX_BASE_URL)
    p_ab.add_argument("--url-b", default=DEFAULT_SPLASH_BASE_URL)
    p_ab.add_argument("--label-a", default="omlx")
    p_ab.add_argument("--label-b", default="splash")
    p_ab.add_argument("--pillars", default="p01,p02,p03,p04,p05,p07,p08")
    p_ab.add_argument("--profile", choices=["quick", "standard"], default="quick")
    p_ab.add_argument("--samples", type=int, default=1)
    p_ab.add_argument("--seed", type=int, default=42)
    p_ab.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "engine_ab")

    p_jd = sub.add_parser("judge-run", help="Separate optional --judge preference evaluation (excluded from main indices)")
    p_jd.add_argument("--models", default="all")
    p_jd.add_argument("--judge-model", default="DaisyRose-27B-MLX-6bit")
    p_jd.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_jd.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "judge_pref")

    p_cal = sub.add_parser("calibrate", help="Difficulty calibration: per-task pass rate vs frontier window (20-70%%)")
    p_cal.add_argument("--model", default=DEFAULT_MODELS_ORDERED[0])
    p_cal.add_argument("--profile", choices=["quick", "standard", "full"], default="quick")
    p_cal.add_argument("--samples", type=int, default=1)
    p_cal.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_cal.add_argument("--low", type=float, default=0.20)
    p_cal.add_argument("--high", type=float, default=0.70)
    p_cal.add_argument("--from-results", type=pathlib.Path, default=None, help="Analyse an existing results.json instead of running live")
    p_cal.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "calibration")

    p_tr = sub.add_parser("trend", help="Leaderboard history: per-model index time series across all saved runs")
    p_tr.add_argument("--runs-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_tr.add_argument("--out", type=pathlib.Path, default=None)

    p_gr = sub.add_parser("graph", help="Per-model performance graph: colored index bars + HTML chart")
    p_gr.add_argument("--runs-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_gr.add_argument("--out", type=pathlib.Path, default=None)

    sub.add_parser("models", help="List all configured models (local + frontier) with backend/endpoint")

    p_ui = sub.add_parser("ui", help="Interactive benchmark UI: pick a model, run, view full scoring")
    p_ui.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_ui.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_ui.add_argument("--vault-dir", type=pathlib.Path, default=None, help="Vault path for save/find (default $TCBS_VAULT_DIR or ~/AI-Lab/vault)")

    args = p.parse_args(argv)

    if args.cmd == "coverage":
        return w1.main(["coverage", "--source", str(args.source), "--out-dir", str(args.out_dir)])
    if args.cmd == "list":
        return w1.main(["list"])
    if args.cmd == "probe":
        cmd = ["probe", "--base-url", args.base_url, "--model", args.model]
        if args.host_only:
            cmd.append("--host-only")
        return w1.main(cmd)
    if args.cmd == "selftest":
        return w1.main(["selftest", "--source", str(args.source), "--out-dir", str(args.out_dir)])
    if args.cmd == "verify":
        return w6.verify_all(args.source if args.source.exists() else None, seed=args.seed)
    if args.cmd == "regen":
        h1 = {t.id: t.task_hash() for pid in w3.TIER_A_PILLARS for t in w1.PILLAR_REGISTRY[pid](args.baseline_seed)}
        h2 = {t.id: t.task_hash() for pid in w3.TIER_A_PILLARS for t in w1.PILLAR_REGISTRY[pid](args.seed)}
        changed = [k for k in h1 if h1[k] != h2[k]]
        rc = w6.verify_all(None, seed=args.seed)
        print(f"[REGEN] seed={args.seed} vs baseline={args.baseline_seed}: {len(changed)}/{len(h1)} Tier-A tasks regenerated with fresh hashes.")
        return rc
    if args.cmd == "smoke":
        return w6.main(["smoke", "--model", args.model, "--base-url", args.base_url, "--out-dir", str(args.out_dir)])
    if args.cmd == "report":
        res_obj = json.loads(args.results.read_text(encoding="utf-8"))
        out_d = args.out_dir or args.results.parent
        out_d.mkdir(parents=True, exist_ok=True)
        # Recompute summaries if tasks present
        models_list = res_obj.get("models", [])
        for mr in models_list:
            if "tasks" in mr:
                mr["summary"] = w6.compute_all_indices(mr["tasks"])
        w6.render_reports(res_obj.get("run_id", out_d.name), out_d, models_list, res_obj.get("hardware", {}))
        print(f"Re-rendered {out_d / 'leaderboard.md'} and {out_d / 'report.html'}")
        return 0
    if args.cmd == "run":
        cmd = [
            "run-all", "--models", args.models, "--pillars", args.pillars,
            "--profile", args.profile, "--samples", str(args.samples),
            "--seed", str(args.seed), "--temperature", str(args.temperature),
            "--concurrency", str(args.concurrency),
            "--backend", args.backend, "--base-url", args.base_url,
            "--out-dir", str(args.out_dir), "--report-out", str(args.report_out),
        ]
        if args.tasks:
            cmd.extend(["--tasks", args.tasks])
        if args.max_tokens:
            cmd.extend(["--max-tokens", str(args.max_tokens)])
        if args.dry_run:
            cmd.append("--dry-run")
        if args.powermetrics:
            cmd.append("--powermetrics")
        if args.resume:
            cmd.extend(["--resume", args.resume])
        rc = w6.main(cmd)
        if rc == 0 and args.judge and not args.dry_run:
            models = list(DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
            run_judge_suite(models, args.judge, args.base_url, args.out_dir / (args.resume or "judge_pref"))
        return rc
    if args.cmd == "ab-compare":
        return run_engine_ab(
            model_a=args.model_a, url_a=args.url_a, label_a=args.label_a,
            model_b=args.model_b or args.model_a, url_b=args.url_b, label_b=args.label_b,
            pillars=[x.strip() for x in args.pillars.split(",") if x.strip()],
            profile=args.profile, samples=args.samples, seed=args.seed, out_dir=args.out_dir,
        )
    if args.cmd == "judge-run":
        models = list(DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
        return run_judge_suite(models, args.judge_model, args.base_url, args.out_dir)
    if args.cmd == "calibrate":
        return cmd_calibrate(
            model=args.model, profile=args.profile, samples=args.samples,
            base_url=args.base_url, out_dir=args.out_dir, low=args.low, high=args.high,
            from_results=args.from_results,
        )
    if args.cmd == "trend":
        return cmd_trend(args.runs_dir, args.out)
    if args.cmd == "graph":
        return cmd_graph(args.runs_dir, args.out)
    if args.cmd == "models":
        return cmd_models()
    if args.cmd == "ui":
        import tcbs_ui
        vd = args.vault_dir
        if vd is None:
            vd = pathlib.Path(os.environ.get("TCBS_VAULT_DIR", str(pathlib.Path.home() / "AI-Lab" / "vault")))
        return tcbs_ui.main(args.base_url, args.out_dir, vd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
