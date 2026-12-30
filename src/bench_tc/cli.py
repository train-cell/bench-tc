#!/usr/bin/env python3
"""
bench-tc — Unified Master CLI (Lazy-Loaded for Fast Startup)
============================================================
Unified entrypoint for local speed benchmarking, doctor diagnostics, deterministic
multi-pillar quality evaluation, paired comparisons, editorial reports, bundles,
and integrations. Heavy pillar/runner modules are imported lazily on demand so
CLI startup (`--help`, `doctor`, `speed`, `compare`) remains fast.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import html as html_lib
import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from bench_tc import __version__ as BENCH_TC_VERSION

ALL_16_PILLARS: Tuple[str, ...] = tuple(f"p{i:02d}" for i in range(1, 17))
DEFAULT_OMLX_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_SPLASH_BASE_URL = "http://127.0.0.1:8001/v1"


def _resolve_root_dir() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    if len(here.parents) > 2:
        cand = here.parents[2]
        if (cand / "pyproject.toml").exists() and (cand / "config").is_dir():
            return cand
    return pathlib.Path.cwd()


ROOT_DIR = _resolve_root_dir()


def _config_dir() -> pathlib.Path:
    env_d = os.environ.get("BENCH_TC_CONFIG_DIR")
    if env_d and pathlib.Path(env_d).is_dir():
        return pathlib.Path(env_d)
    if (pathlib.Path.cwd() / "config" / "models.yaml").exists():
        return pathlib.Path.cwd() / "config"
    if (ROOT_DIR / "config").is_dir():
        return ROOT_DIR / "config"
    return pathlib.Path(__file__).resolve().parent / "defaults"


# Color helpers imported lazily / lightweight from ui
from bench_tc import ui as _ui  # noqa: E402

_c = _ui._c
bold = _ui.bold
dim = _ui.dim
green = _ui.green
yellow = _ui.yellow


# =============================================================================
# ENGINE A/B PREFIX PROBER & SIDE-BY-SIDE COMPARATOR (oMLX :8000 vs Splash :8001)
# =============================================================================


def probe_backend_prefix(root_url: str, api_key: str = "") -> Optional[str]:
    """Probe exact OpenAI-compatible API prefix (/v1 vs root) on a backend."""
    from bench_tc.core.engine import http_json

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
    from bench_tc.core import engine as w1
    from bench_tc import runner as w6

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
    hw = dataclasses.asdict(w1.detect_host_hardware())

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
    *,
    offload_mode: str = "shared",
) -> int:
    """
    Runs preference-style prompts sequentially, then grades with a fixed local judge.
    Scores are stored strictly separately in `judge_scores.json` & `judge_report.md`.
    In default `shared` mode, never unloads other users' models or restarts oMLX.
    """
    from bench_tc.core import engine as w1
    from bench_tc.pillars import tier_a_reasoning as w2

    out_dir.mkdir(parents=True, exist_ok=True)
    j_base, j_key, j_backend = w1.resolve_model_endpoint(judge_model)
    if base_url and base_url.rstrip("/") != DEFAULT_OMLX_BASE_URL.rstrip("/"):
        j_base = base_url
    judge_client = w1.OpenAICompatClient(base_url=j_base, api_key=j_key)
    local_vram = w1.VRAMManager(omlx_root=DEFAULT_OMLX_BASE_URL.replace("/v1", "")) if offload_mode == "exclusive" else None

    collected: Dict[str, Dict[str, str]] = {}
    active_models: List[str] = []
    for model in candidate_models:
        missing_env = w1.model_missing_api_key_env(model)
        if missing_env and (not base_url or base_url.rstrip("/") == DEFAULT_OMLX_BASE_URL.rstrip("/")):
            print(yellow(f"[JUDGE-SKIP] {model}: env var {missing_env} is unset"), flush=True)
            continue
        m_base, m_key, m_backend = w1.resolve_model_endpoint(model)
        if base_url and base_url.rstrip("/") != DEFAULT_OMLX_BASE_URL.rstrip("/"):
            m_base = base_url
        m_client = w1.OpenAICompatClient(base_url=m_base, api_key=m_key)
        if m_backend != "omlx":
            st, _ = m_client.list_models()
            if st != 200:
                print(yellow(f"[JUDGE-SKIP] {model}: endpoint {m_base} unreachable (status={st})"), flush=True)
                continue
        m_vram = local_vram if m_backend == "omlx" else None
        if m_vram:
            m_vram.offload_all()
        collected[model] = {}
        active_models.append(model)
        print(f"[JUDGE-GEN] Generating {len(PREFERENCE_JUDGE_TASKS)} preference outputs for {model} ({m_backend})...", flush=True)
        for t in PREFERENCE_JUDGE_TASKS:
            resp, _ = m_client.chat(
                model=model,
                messages=[{"role": "user", "content": t["prompt"]}],
                max_tokens=2048,
                temperature=0.3,
                stream=False,
            )
            collected[model][t["id"]] = resp.get("content", "")
        if m_vram:
            m_vram.offload_all(specific_model=model)

    if local_vram and j_backend == "omlx":
        local_vram.offload_all()
    print(f"[JUDGE-EVAL] Scoring {len(active_models)} model(s) with fixed judge model: {judge_model}...", flush=True)
    judge_results: List[Dict[str, Any]] = []
    for model in active_models:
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
            j_resp, _ = judge_client.chat(
                model=judge_model,
                messages=[{"role": "user", "content": j_prompt}],
                max_tokens=1024,
                temperature=0.0,
                stream=False,
            )
            obj = w2._parse_json_lenient(j_resp.get("content", "")) or {}
            sc = max(0.0, min(10.0, float(obj.get("score", 0.0))))
            j_resp2, _ = judge_client.chat(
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
            per_task.append({
                "task_id": t["id"], "family": t["family"], "score_10": sc,
                "score_10_regrade": sc2, "justification": str(obj.get("justification", ""))[:220],
            })
        mean_100 = round(10.0 * sum(scores) / max(len(scores), 1), 2)
        n_gr = len(PREFERENCE_JUDGE_TASKS)
        judge_reliability = {
            "mean_abs_diff_10": round(sum(abs_diffs) / max(len(abs_diffs), 1), 3),
            "exact_agreement_pct": round(100.0 * exact_matches / max(n_gr, 1), 1),
            "n_grades_per_task": 2,
        }
        judge_results.append({
            "model": model, "judge_model": judge_model, "preference_score_100": mean_100,
            "judge_reliability": judge_reliability, "tasks": per_task,
        })
    if local_vram and j_backend == "omlx":
        local_vram.offload_all(specific_model=judge_model)

    judge_results.sort(key=lambda x: -x["preference_score_100"])
    payload = {
        "note": "SEPARATE --judge REPORT: Never included in deterministic bench-tc Intelligence, Agentic, Coding, Multimodal, or Composite indices.",
        "judge_model": judge_model,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "results": judge_results,
    }
    (out_dir / "judge_scores.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# bench-tc v{w1.AFMBS_VERSION} — Separate Preference-Style `--judge` Report",
        "",
        f"> **Methodology Note:** Scored by fixed local judge `{judge_model}`. Excluded from all deterministic bench-tc indices.",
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
# DIFFICULTY CALIBRATION, RUN-TREND HISTORY, GRAPH, MODELS & UNIFIED COMPARE
# =============================================================================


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
    from bench_tc.core.stats import item_discrimination_analysis
    from bench_tc import runner as w6

    out_dir.mkdir(parents=True, exist_ok=True)
    if from_results:
        res_obj = json.loads(from_results.read_text(encoding="utf-8"))
        run_id = res_obj.get("run_id", from_results.parent.name)
        _ml = res_obj.get("models") or []
        if not _ml:
            print(yellow("[CALIBRATE] results.json contains no models"))
            return 1
        matched = [m for m in _ml if m.get("model") == model]
        mr = matched[0] if matched else _ml[0]
        model = str(mr.get("model") or model)
    else:
        run_id = f"cal_{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
        run_dir = out_dir / run_id
        w6.run_master_suite(
            models=[model], pillars=list(ALL_16_PILLARS), profile=profile,
            samples=samples, seed=42, temperature=0.2, base_url=base_url,
            backend_name="omlx", run_dir=run_dir, desktop_report=None,
        )
        res_path = run_dir / "results.json"
        if not res_path.exists():
            print(yellow("[CALIBRATE] run produced no results.json (model may have been skipped)"))
            return 1
        res_obj = json.loads(res_path.read_text(encoding="utf-8"))
        _ml = res_obj.get("models") or []
        if not _ml:
            print(yellow("[CALIBRATE] run produced no model results"))
            return 1
        mr = _ml[0]
        model = str(mr.get("model") or model)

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
        rows.append({
            "task_id": b, "pillar": d["pillar"], "pass_rate": round(rate, 3),
            "n": len(d["rates"]), "flag": flag,
        })
    too_easy = [r for r in rows if r["flag"] == "too_easy"]
    too_hard = [r for r in rows if r["flag"] == "too_hard"]
    disc_map = item_discrimination_analysis(res_obj.get("models") or []) if len(res_obj.get("models") or []) >= 2 else {}
    for r in rows:
        dm = disc_map.get(r["task_id"])
        if dm:
            r["discrimination"] = dm["upper_minus_lower"]
            r["point_biserial_r"] = dm["point_biserial_r"]
            r["item_tag"] = dm["tag"]
    disc_counts = collections.Counter(v["tag"] for v in disc_map.values()) if disc_map else {}
    payload = {
        "run_id": run_id, "model": model, "profile": profile, "samples": samples,
        "target_window": [low, high], "n_tasks": len(rows),
        "n_too_easy": len(too_easy), "n_too_hard": len(too_hard),
        "multi_model_item_summary": dict(disc_counts),
        "tasks": rows,
    }
    (out_dir / "calibration.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# bench-tc Difficulty Calibration Report",
        "",
        f"> Model `{model}` · profile `{profile}` · samples {samples} · target window [{low:.0%}, {high:.0%}].",
        f"> {len(rows)} scored tasks · {len(too_easy)} too easy (> {high:.0%}) · {len(too_hard)} too hard (< {low:.0%}).",
    ]
    if disc_counts:
        md.append(
            f"> Cross-model item discrimination ({len(res_obj.get('models') or [])} models): "
            + ", ".join(f"{k}={v}" for k, v in sorted(disc_counts.items()))
        )
    md.extend([
        "",
        "| Task | Pillar | Pass rate | n | Flag | Discrim (U−L) | Point-Bis r | Item Tag |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | --- |",
    ])
    for r in rows:
        du = f"{r['discrimination']:+.2f}" if "discrimination" in r else "—"
        pb = f"{r['point_biserial_r']:+.2f}" if r.get("point_biserial_r") is not None else "—"
        it = r.get("item_tag", "—")
        md.append(f"| `{r['task_id']}` | {r['pillar']} | {r['pass_rate']:.0%} | {r['n']} | {r['flag']} | {du} | {pb} | {it} |")
    (out_dir / "calibration.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    disc_str = (" · " + " ".join(f"{k}={v}" for k, v in sorted(disc_counts.items()))) if disc_counts else ""
    print(f"[CALIBRATE] {len(rows)} tasks · too_easy={len(too_easy)} too_hard={len(too_hard)}{disc_str}")
    print(f"[CALIBRATE] wrote {out_dir / 'calibration.md'} and calibration.json")
    return 0


def cmd_trend(runs_dir: pathlib.Path, out_file: Optional[pathlib.Path]) -> int:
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
    md = [
        "# bench-tc Leaderboard Trends", "",
        f"> {len(results_files)} results.json scanned · {len(series)} models with history.", "",
        "| Model | Runs | Composite (latest) | Composite trend | Intelligence | Agentic |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]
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
INDEX_HEX_COLORS = {
    "composite": "#facc15",
    "intelligence": "#38bdf8",
    "agentic": "#4ade80",
    "coding": "#60a5fa",
    "multimodal": "#e879f9",
}


def cmd_graph(runs_dir: pathlib.Path, out: Optional[pathlib.Path]) -> int:
    latest: Dict[str, Dict[str, Any]] = {}
    for f in sorted(runs_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for mr in obj.get("models", []):
            summ = mr.get("summary") or {}
            if summ.get("indices"):
                latest[mr["model"]] = {
                    "indices": summ["indices"], "pillar_scores": summ.get("pillar_scores") or {},
                    "run_id": obj.get("run_id", f.parent.name), "src": str(f),
                }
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
    out = out or (runs_dir / "graph.html")
    bars_html = []
    for m in sorted(latest, key=lambda x: -(latest[x]["indices"].get("composite") or 0)):
        idx = latest[m]["indices"]
        rows = []
        for k in ("composite", "intelligence", "agentic", "coding", "multimodal"):
            raw_v = idx.get(k)
            v = float(raw_v) if isinstance(raw_v, (int, float)) else 0.0
            v_lbl = f"{v:.1f}" if isinstance(raw_v, (int, float)) else "N/A"
            col = INDEX_HEX_COLORS[k]
            rows.append(
                f'<div class="row"><span class="lbl">{k}</span>'
                f'<div class="track"><span class="bar" style="width:{max(0.0,min(100.0,v)):.1f}%;background:{col}"></span></div>'
                f'<span class="val">{v_lbl}</span></div>'
            )
        safe_m = html_lib.escape(str(m))
        safe_r = html_lib.escape(str(latest[m]["run_id"]))
        bars_html.append(f'<div class="card"><h3>{safe_m} <small>({safe_r})</small></h3>{"".join(rows)}</div>')
    html = (
        "<!doctype html><meta charset='utf-8'><title>bench-tc — Model Performance Graph</title>"
        "<style>body{background:#0b1220;color:#e2e8f0;font-family:ui-monospace,monospace;padding:24px}"
        ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;margin:12px 0;max-width:780px}"
        "h3{margin:0 0 10px;color:#93c5fd}h3 small{color:#64748b;font-weight:normal}"
        ".row{display:flex;align-items:center;gap:10px;margin:5px 0}"
        ".lbl{width:110px;color:#94a3b8}.track{flex:1;background:#0f172a;border-radius:4px;height:14px;overflow:hidden}"
        ".bar{display:block;height:14px;border-radius:4px}.val{width:48px;text-align:right;color:#cbd5e1}</style>"
        f"<h1>bench-tc — Model Performance Graph</h1>{''.join(bars_html)}"
    )
    out.write_text(html, encoding="utf-8")
    print(green(f"  [GRAPH] wrote {out}"))
    return 0


def cmd_models(discover: bool = False, base_url: Optional[str] = None) -> int:
    from bench_tc.core import engine as w1

    rows = w1.all_models_with_backends()
    w_m = max([len("MODEL")] + [len(mid) for mid, _ in rows]) + 2
    print(bold("\n  CONFIGURED MODELS (local + frontier)\n"))
    print(f"    {'MODEL':<{w_m}} {'BACKEND':<18} {'PROTO':<10} {'CONC':<5} {'ENDPOINT':<38} {'KEY'}")
    for mid, backend in rows:
        base, key, _ = w1.resolve_model_endpoint(mid)
        proto = w1.resolve_model_protocol(mid)
        conc = w1.resolve_model_concurrency(mid)
        key_env = (w1.MODELS_CONFIG.get("backends", {}).get(backend, {}) or {}).get("api_key_env", "")
        key_state = ("set" if key else "unset") if key_env else ("omlx-local" if backend == "omlx" else "none")
        print(f"    {mid:<{w_m}} {backend:<18} {proto:<10} {conc:<5} {base:<38} {key_env + '=' + key_state if key_env else key_state}")
    print(dim(f"\n  {len(rows)} configured models. Frontier keys come from api_key_env; use `--discover` to probe live local servers.\n"))

    if discover:
        omlx_key = w1.load_omlx_api_key()
        extra = [("custom", base_url, omlx_key if ":8000" in base_url else "")] if base_url else None
        live = w1.discover_live_models(extra_endpoints=extra, omlx_api_key=omlx_key)
        if live:
            wl = max([len("LIVE MODEL")] + [len(x["id"]) for x in live]) + 2
            print(bold("  DISCOVERED LIVE LOCAL MODELS\n"))
            print(f"    {'LIVE MODEL':<{wl}} {'SERVER':<12} {'CTX':<10} {'ENDPOINT'}")
            for it in live:
                ctx_s = str(it["max_context"]) if it["max_context"] else "—"
                print(f"    {green(it['id']):<{wl + (len(green('')))}} {it['backend']:<12} {ctx_s:<10} {it['base_url']}")
            print()
        else:
            print(yellow("  No live local inference servers responded (probed oMLX :8000, Splash :8001, Ollama :11434, LM Studio :1234, vLLM :8002).\n"))
    return 0


def cmd_compare(
    run_a: pathlib.Path,
    run_b: pathlib.Path,
    *,
    metric: str = "all",
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    delta_threshold: float = 1.0,
    out_path: Optional[pathlib.Path] = None,
    as_json: bool = False,
) -> int:
    """Unified comparison entrypoint for both Speed (`--metric speed`) and Quality (`--metric quality`)."""
    def _has_speed(p: pathlib.Path) -> bool:
        return (p.is_file() and p.name == "speed_results.json") or (p.is_dir() and (p / "speed_results.json").exists())

    def _has_quality(p: pathlib.Path) -> bool:
        return (p.is_file() and p.name == "results.json") or (p.is_dir() and (p / "results.json").exists())

    want_speed = metric == "speed" or (metric == "all" and _has_speed(run_a) and _has_speed(run_b))
    want_quality = metric == "quality" or (metric == "all" and _has_quality(run_a) and _has_quality(run_b))

    if not want_speed and not want_quality:
        msg = f"Cannot resolve comparable artifacts from '{run_a}' and '{run_b}' for metric='{metric}'."
        if as_json:
            print(json.dumps({"status": "error", "error": msg}, indent=2, ensure_ascii=False))
        else:
            print(f"[COMPARE ERROR] {msg}", file=sys.stderr)
        return 2

    combined: Dict[str, Any] = {"metric": metric}
    compatible_all = True

    if want_speed:
        from bench_tc.core.speed_suite import compare_speed_runs

        sp_cmp = compare_speed_runs(run_a, run_b)
        combined["speed"] = sp_cmp
        if not sp_cmp.get("compatible"):
            compatible_all = False

    if want_quality:
        from bench_tc.analysis.diff_gate import diff_runs

        q_cmp = diff_runs(
            run_a, run_b, model_a=model_a, model_b=model_b,
            delta_threshold=delta_threshold,
        )
        combined["quality"] = q_cmp
        if not q_cmp.get("compatible", True):
            compatible_all = False

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")

    if as_json:
        print(json.dumps(combined, indent=2, ensure_ascii=False))
    else:
        if "speed" in combined:
            sc = combined["speed"]
            print(f"[COMPARE SPEED] A={sc['model_a']} vs B={sc['model_b']} (B / A) | compatible={sc['compatible']}")
            print(f"  Matched scenarios: {sc['matched_scenarios']} | What changed: {', '.join(sc.get('what_changed') or ['none'])}")
            print(f"  Median decode speedup (B/A): {sc['median_decode_speedup_b_over_a']}x | Median throughput speedup (B/A): {sc['median_throughput_speedup_b_over_a']}x")
            for note in sc.get("permitted_conclusions") or []:
                print(f"  Note: {note}")
        if "quality" in combined:
            qc = combined["quality"]
            print(f"[COMPARE QUALITY] A={qc['model_a']} vs B={qc['model_b']} (Δ = B − A) | verdict={qc['verdict']}")
            print(f"  Common tasks: {qc['common_tasks']} | Composite Δ: {qc['composite_delta']} | 95% CI: {qc.get('composite_delta_ci95')}")
            print(f"  McNemar p={qc['mcnemar_p']} ({qc.get('mcnemar_method')}) | PASS->FAIL={qc['n_regressions']} | FAIL->PASS={qc['n_improvements']}")

    return 0 if compatible_all else 2


# =============================================================================
# MASTER DISPATCH CLI
# =============================================================================


_GROUPED_CLI_EPILOG = """\
Command Groups (run `bench-tc <command> --help` for full options):

  Core Daily Workflow (Local-First)
    ui              Interactive benchmark menu: Speed · Quality · Compare · Results
    doctor          Inspect local hardware, live inference servers, tools & pitfalls
    speed           Local LLM speed benchmark (TTFT, per-request decode, throughput)
    run             Deterministic quality benchmark (267 std + v5/v6/frontier packs)
    compare         Matched-condition comparison (speed and/or paired quality 95% CI)
    inspect         Inspect failed tasks, thinking traces & grader diffs
    repair          Selectively retry ONLY infra_error/pending tasks in a saved run
    models          List configured models & auto-discover live inference servers

  Reports, Visualization & Sharing
    report          Re-render editorial HTML report & Markdown from results.json
    export-social   Export audit-grade PNG+SVG cards (carousel/16x9/square, EL/EN)
    export-card     Alias for export-social (defaults to 4:5 editorial carousel)
    share           Generate turnkey share pack (<=280-char posts, Reddit MD, cards)
    serve           Start local loopback read-only web dashboard for saved runs
    build-pages     Build static protocol-grouped editorial leaderboard site
    trend / graph   Multi-run score time series & terminal bar graphs

  Verification & Expansion Packs
    verify          Verify ALL 267 canonical tasks (oracles=100%, negatives=0%)
    verify-v5       Verify 19 v5 extensions (Safety+, P17 Multi-Agent, Greek/MM v2)
    verify-v6       Verify 72 v6 opt-in expansion tasks (6 packs, 0 clones)
    verify-frontier Verify 24 Frontier Ceiling tasks (12 real SQLite/git/xlsx/ASan envs)
    selftest        Run core engine, SSE, grader & Seatbelt/Docker sandbox selftests
    regen           Verify parametric procedural seed divergence
    coverage / list Generate MIT taxonomy coverage audit or list 267 standard tasks

  Lab Analysis, Automation & Ecosystem
    diff / regrade  Regression gate (Δ, 95% CI, McNemar) & offline derivative regrade
    versus          Head-to-head 2-model shootout with paired CI verdict
    ab-compare      Side-by-side inference engine A/B (e.g. oMLX vs Splash)
    quant-audit     Quantization & KV-cache degradation profiler
    ecl             Effective Context Length (ECL@90) & 2D needle-depth heatmap
    micro-profile   Engine micro-profiler (ITL jitter, prefix cache, memory)
    canary          Isomorphic perturbation & memorization detector
    route-sim       Offline model router & cascade simulator (train/test split)
    calibrate       Difficulty calibration vs 20-70% discrimination window
    auto / sweep    Local-only autonomous runner & overnight multi-model queue
    watch / wizard  Checkpoint watcher & 3-step setup wizard
    agent-eval      Evaluate an external CLI coding agent on Tier B workspaces
    sandwich        Frontier Sandwich workflow (Planner + Local Worker + Verifier)
    bundle          Create reproducible SHA-256 bundle (--public allowlist option)
    verify-bundle   Verify bundle SHA-256 integrity, task identity & completeness
    export-hf / export-inspect / import-inspect / export-obsidian / log-tracking
"""


class _GroupedCLIHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Render concise grouped command overview on top-level `bench-tc --help` without a 47-line flat dump."""

    def _format_action(self, action: argparse.Action) -> str:
        if isinstance(action, argparse._SubParsersAction):
            return ""
        return super()._format_action(action)


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        argv = ["ui"]
    p = argparse.ArgumentParser(
        prog="bench-tc",
        description=f"bench-tc v{BENCH_TC_VERSION} — Local Speed, Deterministic Quality & Honest Statistical Comparison",
        epilog=_GROUPED_CLI_EPILOG,
        formatter_class=_GroupedCLIHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<command>")

    # --- Owner-First Local Speed & Doctor Commands ---
    p_doc = sub.add_parser("doctor", help="Inspect local hardware, live inference servers, tools, and common pitfalls")
    p_doc.add_argument("--local-only", action="store_true", help="Restrict probing strictly to loopback endpoints")
    p_doc.add_argument("--base-url", default=None, help="Optional endpoint URL to inspect")
    p_doc.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON")

    p_spd = sub.add_parser("speed", help="Accurate local LLM speed benchmark (TTFT, per-request decode, window throughput)")
    p_spd.add_argument("--model", default=None, help="Model ID (auto-selects first live local model if omitted)")
    p_spd.add_argument("--profile", choices=["quick", "standard", "sustained", "stress"], default="quick")
    p_spd.add_argument("--mode", choices=["my-machine", "common-protocol"], default="my-machine")
    p_spd.add_argument("--seed", type=int, default=42)
    p_spd.add_argument("--budget", default=None, help="Wall-time budget (e.g. 90s, 3m, 15m)")
    p_spd.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (loopback by default)")
    p_spd.add_argument("--backend", default="omlx")
    p_spd.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_spd.add_argument("--dry-run", action="store_true", help="Print full execution plan and token/time estimates without calling any model")
    p_spd.add_argument("--allow-stress", action="store_true", help="Explicit opt-in required for --profile stress")
    p_spd.add_argument("--arrival-rate", type=float, default=None, help="Optional Poisson arrival rate (req/s) for open-loop load")
    p_spd.add_argument("--remote", action="store_true", help="Explicit opt-in to target a non-loopback endpoint")
    p_spd.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON")

    p_cmp = sub.add_parser("compare", help="Compare two runs with matched conditions (speed and/or paired quality CI)")
    p_cmp.add_argument("run_a", type=pathlib.Path, help="Baseline run directory or results JSON")
    p_cmp.add_argument("run_b", type=pathlib.Path, help="Candidate run directory or results JSON")
    p_cmp.add_argument("--metric", choices=["speed", "quality", "all"], default="all")
    p_cmp.add_argument("--model-a", default=None)
    p_cmp.add_argument("--model-b", default=None)
    p_cmp.add_argument("--delta", type=float, default=1.0, help="Minimum practical difference threshold δ (points)")
    p_cmp.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON output path")
    p_cmp.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON")

    p_reg = sub.add_parser("regrade", help="Regrade a saved run offline into a separate derivative JSON (never edits source)")
    p_reg.add_argument("results", type=pathlib.Path, help="Source results.json or run directory")
    p_reg.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory for derivative regrade")
    p_reg.add_argument("--json", dest="as_json", action="store_true")

    # --- Standard Taxonomy, Verification & Execution Commands ---
    p_cov = sub.add_parser("coverage", help="Generate COVERAGE.md + COVERAGE_AUDIT.md + coverage.json from MIT taxonomy.yaml")
    p_cov.add_argument("--source", type=pathlib.Path, default=_config_dir() / "taxonomy.yaml")
    p_cov.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR)

    sub.add_parser("list", help="List 16-pillar 267-task standard inventory")

    p_prb = sub.add_parser("probe", help="Detect host hardware/tools & optional live model capabilities")
    p_prb.add_argument("--host-only", action="store_true")
    p_prb.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_prb.add_argument("--model", default=None)

    p_st = sub.add_parser("selftest", help="Run core selftests (taxonomy, SSE, 18+ graders, Seatbelt/Docker sandbox)")
    p_st.add_argument("--source", type=pathlib.Path, default=_config_dir() / "taxonomy.yaml")
    p_st.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR)

    p_va = sub.add_parser("verify", help="Verify ALL 267 tasks (oracles=100%%, negative controls=0%%) + taxonomy audit")
    p_va.add_argument("--source", type=pathlib.Path, default=_config_dir() / "taxonomy.yaml")
    p_va.add_argument("--seed", default="42")

    p_rg = sub.add_parser("regen", help="Regenerate procedural tasks with a new seed and verify hash divergence")
    p_rg.add_argument("--seed", default="99")
    p_rg.add_argument("--baseline-seed", default="42")

    p_sm = sub.add_parser("smoke", help="M11 live smoke test on 1 model against oMLX")
    p_sm.add_argument("--model", default=None)
    p_sm.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_sm.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "smoke")

    p_ra = sub.add_parser("run", help="Run bench-tc sequentially across models with clean manifest, checkpoints & HTML report")
    p_ra.add_argument("--models", default="all")
    p_ra.add_argument("--pillars", default=",".join(ALL_16_PILLARS))
    p_ra.add_argument("--tasks", default=None, help="Comma-separated specific task IDs")
    p_ra.add_argument("--profile", choices=["quick", "screen", "ceiling", "standard", "full"], default="standard")
    p_ra.add_argument("--preset", default=None, help="Domain preset (coding|agentic|reasoning|long-context|greek|local-assistant)")
    p_ra.add_argument("--language", choices=["all", "el", "en"], default="all", help="Filter tasks by explicit language tag")
    p_ra.add_argument("--samples", type=int, default=1)
    p_ra.add_argument("--seed", default="42", help="Integer seed, 'weekly', or 'YYYY-Www' (e.g. 2026-W50)")
    p_ra.add_argument("--temperature", type=float, default=0.2)
    p_ra.add_argument("--max-tokens", type=int, default=None)
    p_ra.add_argument("--concurrency", type=int, default=0, help="0 = auto per-backend (local=1, frontier=6)")
    p_ra.add_argument("--tool-mode", choices=["native", "prompted", "auto"], default="native")
    p_ra.add_argument("--agent-cmd", default=None, help="External CLI coding agent command template for Tier B WorkspaceEnvs")
    p_ra.add_argument("--with-v5-extensions", action="store_true", help="Include v5 frontier extensions")
    p_ra.add_argument("--with-v6-expansion", action="store_true", help="Include opt-in v6 72-task expansion pack (uncalibrated)")
    p_ra.add_argument("--with-frontier-ceiling", action="store_true", help="Include opt-in 24-task Frontier Ceiling pack (12 real stateful envs + 12 frontier tasks)")
    p_ra.add_argument("--sweep-max-tokens", default=None, help="Comma-separated max_tokens budgets for Test-Time Compute scaling sweep")
    p_ra.add_argument("--log-mlflow", default=None, help="Optional MLflow tracking URI")
    p_ra.add_argument("--log-wandb", default=None, help="Optional Weights & Biases project")
    p_ra.add_argument("--pack", type=pathlib.Path, default=None, help="External private holdout pack (.yaml/.json/.py)")
    p_ra.add_argument("--pack-only", action="store_true", help="Run ONLY tasks from --pack")
    p_ra.add_argument("--allow-py-pack", action="store_true", help="Explicit opt-in for executable Python holdout pack")
    p_ra.add_argument("--chaos", choices=["light", "medium", "hard"], default=None, help="Deterministic tool-use fault injection profile")
    p_ra.add_argument("--budget", default=None, help="Wall-time budget (e.g. 5m, 30m, 1h)")
    p_ra.add_argument("--max-usd", type=float, default=None, help="Maximum USD cost cap")
    p_ra.add_argument("--strict-budget", action="store_true", help="Refuse calls when --max-usd is set and model pricing is unknown")
    p_ra.add_argument("--offload-mode", choices=["shared", "exclusive"], default="shared", help="shared (default, never kills other models) vs exclusive")
    p_ra.add_argument("--adaptive", action="store_true", help="Adaptive high-discrimination subset planner")
    p_ra.add_argument("--export-social", action="store_true", help="Auto-export retina social PNG+SVG cards")
    p_ra.add_argument("--notify", default=None, help="Completion notification (macos | discord:<url> | slack:<url> | telegram)")
    p_ra.add_argument("--dry-run", action="store_true")
    p_ra.add_argument("--powermetrics", action="store_true")
    p_ra.add_argument("--judge", default=None, help="Optional fixed local judge model for separate preference report")
    p_ra.add_argument("--backend", default="omlx")
    p_ra.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_ra.add_argument("--resume", default=None)
    p_ra.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_ra.add_argument("--report-out", type=pathlib.Path, default=None, help="Optional extra path to copy leaderboard.md")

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
    p_ab.add_argument("--profile", choices=["quick", "screen", "standard"], default="quick")
    p_ab.add_argument("--samples", type=int, default=1)
    p_ab.add_argument("--seed", type=int, default=42)
    p_ab.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "engine_ab")

    p_jd = sub.add_parser("judge-run", help="Separate optional --judge preference evaluation (excluded from main indices)")
    p_jd.add_argument("--models", default="all")
    p_jd.add_argument("--judge-model", default="DaisyRose-27B-MLX-6bit")
    p_jd.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_jd.add_argument("--offload-mode", choices=["shared", "exclusive"], default="shared")
    p_jd.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "judge_pref")

    p_cal = sub.add_parser("calibrate", help="Difficulty calibration: per-task pass rate vs frontier window (20-70%%)")
    p_cal.add_argument("--model", default=None)
    p_cal.add_argument("--profile", choices=["quick", "screen", "standard", "full"], default="quick")
    p_cal.add_argument("--samples", type=int, default=1)
    p_cal.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_cal.add_argument("--low", type=float, default=0.20)
    p_cal.add_argument("--high", type=float, default=0.70)
    p_cal.add_argument("--from-results", type=pathlib.Path, default=None)
    p_cal.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "calibration")

    p_tr = sub.add_parser("trend", help="Leaderboard history: per-model index time series across all saved runs")
    p_tr.add_argument("--runs-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_tr.add_argument("--out", type=pathlib.Path, default=None)

    p_gr = sub.add_parser("graph", help="Per-model performance graph: colored index bars + HTML chart")
    p_gr.add_argument("--runs-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_gr.add_argument("--out", type=pathlib.Path, default=None)

    p_md = sub.add_parser("models", help="List all configured models (local + frontier) & auto-discover live servers")
    p_md.add_argument("--discover", action="store_true")
    p_md.add_argument("--base-url", default=None)

    p_ins = sub.add_parser("inspect", help="Inspect failed tasks, traces, thinking & grader diffs from any run")
    p_ins.add_argument("run_dir", nargs="?", type=pathlib.Path, default=None)
    p_ins.add_argument("--model", default=None)
    p_ins.add_argument("--task", default=None)
    p_ins.add_argument("--all", dest="show_all", action="store_true")
    p_ins.add_argument("--limit", type=int, default=25)

    p_df = sub.add_parser("diff", help="Regression gate: compare two runs (Δ = B - A, paired CI, McNemar)")
    p_df.add_argument("run_a", type=pathlib.Path, help="Baseline run dir or results.json")
    p_df.add_argument("run_b", type=pathlib.Path, help="Candidate run dir or results.json")
    p_df.add_argument("--model-a", default=None)
    p_df.add_argument("--model-b", default=None)
    p_df.add_argument("--fail-on-drop", type=float, default=None)
    p_df.add_argument("--out", type=pathlib.Path, default=None)

    p_rs = sub.add_parser("route-sim", help="Offline model router & cascade simulator (train/test split, 0 extra API calls)")
    p_rs.add_argument("results", nargs="+", type=pathlib.Path)
    p_rs.add_argument("--out", type=pathlib.Path, default=None)

    p_es = sub.add_parser("export-social", help="Export retina PNG+SVG cards (16x9, square, carousel, EL/EN)")
    p_es.add_argument("run_dir", type=pathlib.Path)
    p_es.add_argument("--out-dir", type=pathlib.Path, default=None)
    p_es.add_argument("--theme", choices=["dark", "light", "obsidian"], default="dark")
    p_es.add_argument("--aspect", choices=["16x9", "square", "carousel"], default="16x9")
    p_es.add_argument("--lang", choices=["en", "el"], default="en")
    p_es.add_argument("--formats", default="png,svg")
    p_es.add_argument("--model", default=None)

    p_ec = sub.add_parser("export-card", help="Alias for export-social")
    p_ec.add_argument("run_dir", type=pathlib.Path)
    p_ec.add_argument("--out-dir", type=pathlib.Path, default=None)
    p_ec.add_argument("--theme", choices=["dark", "light", "obsidian"], default="dark")
    p_ec.add_argument("--aspect", choices=["16x9", "square", "carousel"], default="carousel")
    p_ec.add_argument("--lang", choices=["en", "el"], default="en")
    p_ec.add_argument("--model", default=None)

    p_rep_inf = sub.add_parser("repair", help="Selectively retry ONLY infra_error/pending tasks in a saved run dir")
    p_rep_inf.add_argument("run_dir", type=pathlib.Path, help="Existing run directory containing run_manifest.json")
    p_rep_inf.add_argument("--base-url", default=None, help="Optional endpoint override")

    p_sh = sub.add_parser("share", help="Generate complete social share pack (<=280-char posts, Reddit MD, alt text & PNG cards)")
    p_sh.add_argument("run_dir", type=pathlib.Path)
    p_sh.add_argument("--out-dir", type=pathlib.Path, default=None)
    p_sh.add_argument("--theme", choices=["dark", "light", "obsidian"], default="dark")
    p_sh.add_argument("--gist", action="store_true")

    p_vs = sub.add_parser("versus", help="Head-to-head shootout (2 models, paired CI & McNemar verdict)")
    p_vs.add_argument("model_a")
    p_vs.add_argument("model_b")
    p_vs.add_argument("--profile", choices=["quick", "screen", "ceiling", "standard"], default="quick")
    p_vs.add_argument("--seed", default="42")
    p_vs.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_vs.add_argument("--from-results", type=pathlib.Path, default=None)
    p_vs.add_argument("--theme", choices=["dark", "light", "obsidian"], default="dark")
    p_vs.add_argument("--notify", default=None)
    p_vs.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "versus")

    p_au = sub.add_parser("auto", help="Zero-config local-only autonomous runner (explicit --include-cloud for cloud)")
    p_au.add_argument("--base-url", default=None)
    p_au.add_argument("--budget", default=None)
    p_au.add_argument("--preset", default=None)
    p_au.add_argument("--seed", default="weekly")
    p_au.add_argument("--max-models", type=int, default=3)
    p_au.add_argument("--include-cloud", action="store_true")
    p_au.add_argument("--no-social", action="store_true")
    p_au.add_argument("--notify", default=None)
    p_au.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_au.add_argument("--dry-run", action="store_true")

    p_sw = sub.add_parser("sweep", help="Overnight hands-off multi-model sweep with queue state & error isolation")
    p_sw.add_argument("--models-file", type=pathlib.Path, default=None)
    p_sw.add_argument("--all-live", action="store_true")
    p_sw.add_argument("--profile", choices=["quick", "screen", "ceiling", "standard"], default="standard")
    p_sw.add_argument("--seed", default="42")
    p_sw.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_sw.add_argument("--cooldown-s", type=float, default=0.0)
    p_sw.add_argument("--export-social", action="store_true")
    p_sw.add_argument("--notify", default=None)
    p_sw.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_sw.add_argument("--dry-run", action="store_true")

    p_wt = sub.add_parser("watch", help="Watch weights directory or live server for new checkpoints/models")
    p_wt.add_argument("--weights-dir", type=pathlib.Path, default=None)
    p_wt.add_argument("--base-url", default=None)
    p_wt.add_argument("--baseline-run", type=pathlib.Path, default=None)
    p_wt.add_argument("--interval-s", type=float, default=30.0)
    p_wt.add_argument("--once", action="store_true")
    p_wt.add_argument("--detect-only", action="store_true")
    p_wt.add_argument("--profile", choices=["quick", "screen", "ceiling", "standard"], default="quick")
    p_wt.add_argument("--seed", default="42")
    p_wt.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "watch")

    sub.add_parser("wizard", help="3-step guided setup wizard for new users")

    p_qa = sub.add_parser("quant-audit", help="Quantization & KV-cache degradation profiler")
    p_qa.add_argument("--ref", type=pathlib.Path, required=True)
    p_qa.add_argument("--candidates", nargs="+", type=pathlib.Path, required=True)
    p_qa.add_argument("--model", default=None, help="Specific model name when results.json has multiple models")
    p_qa.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "quant_audit")

    p_ecl = sub.add_parser("ecl", help="Effective Context Length (ECL@90) & 2D Needle-Depth Heatmap SVG")
    p_ecl.add_argument("--from-results", type=pathlib.Path, default=None)
    p_ecl.add_argument("--model", default=None)
    p_ecl.add_argument("--contexts", default="4K,8K")
    p_ecl.add_argument("--depths", default="10,50,90")
    p_ecl.add_argument("--base-url", default=None)
    p_ecl.add_argument("--seed", default="42")
    p_ecl.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "ecl")

    p_mp = sub.add_parser("micro-profile", help="Engine micro-profiler (ITL p99 jitter, prefix cache speedup, footprint)")
    p_mp.add_argument("run_dir", type=pathlib.Path)
    p_mp.add_argument("--out", type=pathlib.Path, default=None)

    p_cn = sub.add_parser("canary", help="Isomorphic perturbation & memorization detector (bidirectional flips & GMR)")
    p_cn.add_argument("--canonical", type=pathlib.Path, default=None)
    p_cn.add_argument("--mutated", type=pathlib.Path, default=None)
    p_cn.add_argument("--model", default=None)
    p_cn.add_argument("--profile", choices=["quick", "screen", "standard"], default="quick")
    p_cn.add_argument("--base-url", default=None)
    p_cn.add_argument("--seed-canonical", type=int, default=42)
    p_cn.add_argument("--seed-mutated", type=int, default=99)
    p_cn.add_argument("--out", type=pathlib.Path, default=None)

    p_bn = sub.add_parser("bundle", help="Create reproducible SHA-256 checksum bundle (.tar.gz)")
    p_bn.add_argument("run_dir", type=pathlib.Path)
    p_bn.add_argument("--out", type=pathlib.Path, default=None)
    p_bn.add_argument("--public", action="store_true", help="Create public allowlist bundle (excludes traces.jsonl and private artifacts)")

    p_vb = sub.add_parser("verify-bundle", help="Verify SHA-256 integrity, task identity, completeness & signature status")
    p_vb.add_argument("bundle", type=pathlib.Path)
    p_vb.add_argument("--skip-official", action="store_true")
    p_vb.add_argument("--json", dest="as_json", action="store_true")

    p_sv = sub.add_parser("serve", help="Start lightweight local loopback read-only web dashboard for saved runs")
    p_sv.add_argument("--runs-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8765)

    p_bp = sub.add_parser("build-pages", help="Build static protocol-grouped editorial leaderboard site")
    p_bp.add_argument("--baselines-dir", type=pathlib.Path, default=ROOT_DIR / "baselines")
    p_bp.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "_site")

    p_v5 = sub.add_parser("verify-v5", help="Verify v5 frontier extensions (Safety+, P17 Multi-Agent, Greek v2, Multimodal v2)")
    p_v5.add_argument("--seed", default="42")

    p_v6 = sub.add_parser("verify-v6", help="Verify v6 72-task expansion packs (oracles, alt solutions, negative controls)")
    p_v6.add_argument("--seed", default="42")

    p_vf = sub.add_parser("verify-frontier", help="Verify 24-task Frontier Ceiling pack (12 real SQLite/git/xlsx/ASan envs + 12 hard tasks)")
    p_vf.add_argument("--seed", default="42")

    p_ae = sub.add_parser("agent-eval", help="Benchmark an external CLI coding agent (--agent-cmd) on Tier B WorkspaceEnvs")
    p_ae.add_argument("--agent-cmd", required=True)
    p_ae.add_argument("--pillars", default="p09")
    p_ae.add_argument("--seed", default="42")
    p_ae.add_argument("--limit", type=int, default=3)
    p_ae.add_argument("--timeout-s", type=float, default=180.0)

    p_swch = sub.add_parser("sandwich", help="Run Frontier Sandwich (Planner + Local Worker + Sandbox Verifier, P17)")
    p_swch.add_argument("--planner", required=True)
    p_swch.add_argument("--worker", required=True)
    p_swch.add_argument("--base-url", default=None)
    p_swch.add_argument("--seed", default="42")
    p_swch.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs" / "sandwich")

    p_hf = sub.add_parser("export-hf", help="Export HuggingFace Hub model-index Model Card Markdown")
    p_hf.add_argument("results", type=pathlib.Path)
    p_hf.add_argument("--out", type=pathlib.Path, required=True)
    p_hf.add_argument("--model", default=None)

    p_ei = sub.add_parser("export-inspect", help="Export Inspect AI / lm-eval compatible JSON eval log")
    p_ei.add_argument("results", type=pathlib.Path)
    p_ei.add_argument("--out", type=pathlib.Path, required=True)

    p_ii = sub.add_parser("import-inspect", help="Import an Inspect AI JSON eval log into bench-tc results.json")
    p_ii.add_argument("log", type=pathlib.Path)
    p_ii.add_argument("--out", type=pathlib.Path, required=True)

    p_ob = sub.add_parser("export-obsidian", help="Export Dataview-ready Obsidian Vault benchmark note")
    p_ob.add_argument("results", type=pathlib.Path)
    p_ob.add_argument("--vault-dir", type=pathlib.Path, required=True)

    p_lt = sub.add_parser("log-tracking", help="Log run metrics to MLflow REST API and/or Weights & Biases")
    p_lt.add_argument("results", type=pathlib.Path)
    p_lt.add_argument("--mlflow-uri", default=None)
    p_lt.add_argument("--wandb-project", default=None)
    p_lt.add_argument("--dry-run", action="store_true")

    p_ui = sub.add_parser("ui", help="Interactive benchmark menu: Speed · Quality · Compare · Results")
    p_ui.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_ui.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR / "runs")
    p_ui.add_argument("--vault-dir", type=pathlib.Path, default=None)

    args = p.parse_args(argv)

    # --- Fast-path new subcommands (no heavy runner/pillar imports!) ---
    if args.cmd == "doctor":
        from bench_tc.core.doctor import cmd_doctor
        return cmd_doctor(local_only=args.local_only, base_url=args.base_url, as_json=args.as_json)

    if args.cmd == "speed":
        from bench_tc.core.speed_suite import cmd_speed
        return cmd_speed(
            model=args.model, profile=args.profile, mode=args.mode, seed=args.seed,
            budget=args.budget, base_url=args.base_url, backend=args.backend,
            out_dir=args.out_dir, dry_run=args.dry_run, allow_stress=args.allow_stress,
            arrival_rate=args.arrival_rate, local_only=not args.remote, as_json=args.as_json,
        )

    if args.cmd == "compare":
        return cmd_compare(
            args.run_a, args.run_b, metric=args.metric, model_a=args.model_a,
            model_b=args.model_b, delta_threshold=args.delta, out_path=args.out, as_json=args.as_json,
        )

    if args.cmd == "regrade":
        from bench_tc.core.regrade import regrade_run_private
        res = regrade_run_private(args.results, args.out_dir)
        if args.as_json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"[REGRADE] {res['source_path']} -> {res['derivative_path']}")
            print(f"  Rescued (0->1): {res['total_rescued']} | Regressed (1->0): {res['total_regressed']} | Non-recoverable: {res['total_non_recoverable']}")
        return 0

    if args.cmd == "ui":
        vd = args.vault_dir
        if vd is None:
            vd = pathlib.Path(os.environ.get("BENCH_TC_VAULT_DIR") or os.environ.get("TCBS_VAULT_DIR") or str(pathlib.Path.home() / "vault"))
        return _ui.main(args.base_url, args.out_dir, vd)

    if args.cmd == "trend":
        return cmd_trend(args.runs_dir, args.out)
    if args.cmd == "graph":
        return cmd_graph(args.runs_dir, args.out)
    if args.cmd == "models":
        return cmd_models(discover=args.discover, base_url=args.base_url)
    if args.cmd == "inspect":
        from bench_tc.inspector import cmd_inspect
        return cmd_inspect(
            args.run_dir,
            ROOT_DIR / "runs",
            model=args.model,
            task_id=args.task,
            failures_only=not args.show_all,
            limit=args.limit,
        )
    if args.cmd == "diff":
        from bench_tc.analysis.diff_gate import cmd_diff
        return cmd_diff(args.run_a, args.run_b, model_a=args.model_a, model_b=args.model_b, fail_on_drop=args.fail_on_drop, out_path=args.out)
    if args.cmd == "route-sim":
        from bench_tc.analysis.router_sim import cmd_route_sim
        return cmd_route_sim(args.results, out_path=args.out)
    if args.cmd == "export-social":
        from bench_tc.reports.social_cards import cmd_export_social
        fmts = tuple(x.strip() for x in args.formats.split(",") if x.strip()) or ("png", "svg")
        return cmd_export_social(args.run_dir, args.out_dir, theme=args.theme, formats=fmts, aspect=args.aspect, model_filter=args.model, lang=args.lang)
    if args.cmd == "export-card":
        from bench_tc.reports.social_cards import cmd_export_social
        return cmd_export_social(args.run_dir, args.out_dir, theme=args.theme, formats=("png", "svg"), aspect=args.aspect, model_filter=args.model, lang=args.lang)
    if args.cmd == "share":
        from bench_tc.reports.share_pack import cmd_share
        return cmd_share(args.run_dir, out_dir=args.out_dir, theme=args.theme, create_gist=args.gist)
    if args.cmd == "versus":
        from bench_tc.automation.versus import run_versus
        return run_versus(
            args.model_a, args.model_b, profile=args.profile, seed_raw=args.seed,
            base_url=args.base_url, out_dir=args.out_dir, from_results=args.from_results,
            theme=args.theme, notify=args.notify,
        )
    if args.cmd == "auto":
        from bench_tc.automation.autonomous import cmd_auto
        return cmd_auto(
            base_url=args.base_url, budget=args.budget, preset=args.preset, seed_raw=args.seed,
            max_models=args.max_models, include_cloud=args.include_cloud,
            export_social=not args.no_social, notify=args.notify, out_dir=args.out_dir, dry_run=args.dry_run,
        )
    if args.cmd == "sweep":
        from bench_tc.automation.sweep import cmd_sweep
        return cmd_sweep(
            models_file=args.models_file, all_live=args.all_live, profile=args.profile,
            seed_raw=args.seed, base_url=args.base_url, cooldown_s=args.cooldown_s,
            out_dir=args.out_dir, export_social=args.export_social, notify=args.notify, dry_run=args.dry_run,
        )
    if args.cmd == "watch":
        from bench_tc.automation.sweep import cmd_watch
        return cmd_watch(
            weights_dir=args.weights_dir, base_url=args.base_url, baseline_run=args.baseline_run,
            interval_s=args.interval_s, once=args.once, detect_only=args.detect_only,
            profile=args.profile, seed_raw=args.seed, out_dir=args.out_dir,
        )
    if args.cmd == "wizard":
        from bench_tc.automation.autonomous import cmd_wizard
        return cmd_wizard()
    if args.cmd == "quant-audit":
        from bench_tc.analysis.quant_audit import cmd_quant_audit
        return cmd_quant_audit(args.ref, args.candidates, args.out_dir, model_filter=args.model)
    if args.cmd == "ecl":
        from bench_tc.core import engine as w1
        from bench_tc.analysis.ecl import cmd_ecl
        s_int, _ = w1.resolve_seed(args.seed)
        return cmd_ecl(
            args.from_results, args.out_dir, model_filter=args.model,
            contexts_raw=args.contexts, depths_raw=args.depths, base_url=args.base_url, seed=s_int,
        )
    if args.cmd == "micro-profile":
        from bench_tc.analysis.micro_profiler import cmd_micro_profile
        return cmd_micro_profile(args.run_dir, out_path=args.out)
    if args.cmd == "canary":
        from bench_tc.analysis.canary import cmd_canary
        return cmd_canary(
            args.canonical, args.mutated, out_path=args.out,
            model=args.model, profile=args.profile, base_url=args.base_url,
            seed_canonical=args.seed_canonical, seed_mutated=args.seed_mutated,
        )
    if args.cmd == "bundle":
        from bench_tc.core.bundles import cmd_bundle
        return cmd_bundle(args.run_dir, out_file=args.out, public=args.public)
    if args.cmd == "verify-bundle":
        from bench_tc.core.bundles import cmd_verify_bundle
        return cmd_verify_bundle(args.bundle, skip_official=args.skip_official, as_json=args.as_json)
    if args.cmd == "serve":
        from bench_tc.reports.server import cmd_serve
        return cmd_serve(args.runs_dir, host=args.host, port=args.port)
    if args.cmd == "build-pages":
        from bench_tc.reports.pages_builder import cmd_build_pages
        return cmd_build_pages(args.baselines_dir, args.out_dir)
    if args.cmd == "export-hf":
        from bench_tc.integrations.bridges import export_hf_model_card
        p_out = export_hf_model_card(args.results, args.out, model_filter=args.model)
        print(f"[EXPORT-HF] Wrote {p_out}")
        return 0
    if args.cmd == "export-inspect":
        from bench_tc.integrations.bridges import export_inspect_ai_log
        p_out = export_inspect_ai_log(args.results, args.out)
        print(f"[EXPORT-INSPECT] Wrote {p_out}")
        return 0
    if args.cmd == "import-inspect":
        from bench_tc.integrations.bridges import import_inspect_ai_log
        from bench_tc import runner as w6
        doc = import_inspect_ai_log(args.log)
        for mr in doc.get("models") or []:
            mr["summary"] = w6.compute_all_indices(mr.get("tasks") or [])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[IMPORT-INSPECT] Wrote {args.out}")
        return 0
    if args.cmd == "export-obsidian":
        from bench_tc.integrations.bridges import export_obsidian_vault_note
        p_out = export_obsidian_vault_note(args.results, args.vault_dir)
        print(f"[EXPORT-OBSIDIAN] Wrote {p_out}")
        return 0
    if args.cmd == "log-tracking":
        from bench_tc.integrations.bridges import log_to_tracking
        res = log_to_tracking(args.results, mlflow_uri=args.mlflow_uri, wandb_project=args.wandb_project, dry_run=args.dry_run)
        print(f"[TRACKING] Logged {len(res['metrics'])} metrics to {res['logged_targets']}")
        return 0

    # --- Heavy engine/pillar/runner subcommands (lazy-imported only when needed) ---
    from bench_tc.core import engine as w1

    if args.cmd == "coverage":
        return w1.main(["coverage", "--source", str(args.source), "--out-dir", str(args.out_dir)])
    if args.cmd == "list":
        return w1.main(["list"])
    if args.cmd == "probe":
        eff_model = args.model or w1.DEFAULT_MODELS_ORDERED[0]
        cmd = ["probe", "--base-url", args.base_url, "--model", eff_model]
        if args.host_only:
            cmd.append("--host-only")
        return w1.main(cmd)
    if args.cmd == "selftest":
        return w1.main(["selftest", "--source", str(args.source), "--out-dir", str(args.out_dir)])
    if args.cmd == "repair":
        from bench_tc import runner as w6
        return w6.repair_infra_errors(args.run_dir, base_url=args.base_url)
    if args.cmd == "verify":
        from bench_tc import runner as w6
        s_int, _ = w1.resolve_seed(args.seed)
        return w6.verify_all(args.source if args.source.exists() else None, seed=s_int)
    if args.cmd == "regen":
        from bench_tc.pillars import tier_a_coding as w3
        from bench_tc.agents import envs_p12_p16 as w5
        from bench_tc import runner as w6
        s_int, _ = w1.resolve_seed(args.seed)
        bs_int, _ = w1.resolve_seed(args.baseline_seed)
        h1 = {t.id: t.task_hash() for pid in (*w3.TIER_A_PILLARS, "p15") for t in w1.PILLAR_REGISTRY[pid](bs_int)}
        h2 = {t.id: t.task_hash() for pid in (*w3.TIER_A_PILLARS, "p15") for t in w1.PILLAR_REGISTRY[pid](s_int)}
        changed_ac = [k for k in h1 if h1[k] != h2[k]]
        b1 = {sp["id"]: (sp["env_factory"]().reset(bs_int), sp["oracle_steps"], sp["oracle_final"]) for pid, fn in w5.TIER_B_BUILDERS.items() for sp in fn(bs_int)}
        b2 = {sp["id"]: (sp["env_factory"]().reset(s_int), sp["oracle_steps"], sp["oracle_final"]) for pid, fn in w5.TIER_B_BUILDERS.items() for sp in fn(s_int)}
        changed_b = [k for k in b1 if b1[k] != b2[k]]
        rc = w6.verify_all(None, seed=s_int)
        tot_chg = len(changed_ac) + len(changed_b)
        tot_all = len(h1) + len(b1)
        print(
            f"[REGEN] seed={args.seed} vs baseline={args.baseline_seed}: "
            f"Tier A+C={len(changed_ac)}/{len(h1)} ({100*len(changed_ac)/max(len(h1),1):.1f}%), "
            f"Tier B={len(changed_b)}/{len(b1)} ({100*len(changed_b)/max(len(b1),1):.1f}%), "
            f"Total={tot_chg}/{tot_all} ({100*tot_chg/max(tot_all,1):.1f}%) true content variation."
        )
        return rc
    if args.cmd == "smoke":
        from bench_tc import runner as w6
        eff_model = args.model or w1.DEFAULT_MODELS_ORDERED[0]
        return w6.main(["smoke", "--model", eff_model, "--base-url", args.base_url, "--out-dir", str(args.out_dir)])
    if args.cmd == "report":
        from bench_tc import runner as w6
        res_obj = json.loads(args.results.read_text(encoding="utf-8"))
        out_d = args.out_dir or args.results.parent
        out_d.mkdir(parents=True, exist_ok=True)
        models_list = res_obj.get("models", [])
        for mr in models_list:
            if "tasks" in mr:
                mr["summary"] = w6.compute_all_indices(mr["tasks"])
        w6.render_reports(res_obj.get("run_id", out_d.name), out_d, models_list, res_obj.get("hardware", {}))
        print(f"Re-rendered {out_d / 'leaderboard.md'} and {out_d / 'report.html'}")
        return 0
    if args.cmd == "run":
        from bench_tc import runner as w6
        if args.sweep_max_tokens:
            from bench_tc.analysis.diff_gate import run_thinking_sweep
            budgets = [int(x.strip()) for x in args.sweep_max_tokens.split(",") if x.strip()]
            models = list(w1.DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
            pillars = [x.strip() for x in args.pillars.split(",") if x.strip()]
            eff_profile = args.profile
            if args.preset:
                pspec = w1.resolve_preset(args.preset)
                pillars = list(pspec["pillars"])
                if args.profile == "standard" and pspec.get("profile"):
                    eff_profile = str(pspec["profile"])
            seed_int, _ = w1.resolve_seed(args.seed)
            t_filter = [x.strip() for x in args.tasks.split(",") if x.strip()] if args.tasks else None
            sweep_dir = args.out_dir / (args.resume or f"think-sweep-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}")
            run_thinking_sweep(
                models=models, budgets=budgets, pillars=pillars, profile=eff_profile,
                samples=args.samples, seed=seed_int, temperature=args.temperature,
                base_url=args.base_url, backend_name=args.backend, out_dir=sweep_dir,
                task_filter=t_filter, concurrency=args.concurrency, tool_mode=args.tool_mode,
            )
            return 0
        # Deterministic exact run_id so post-hooks NEVER race on mtime across concurrent runs
        explicit_run_id = args.resume or f"bench-tc-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        exact_run_dir = args.out_dir / explicit_run_id
        cmd = [
            "run-all", "--models", args.models, "--pillars", args.pillars,
            "--profile", args.profile, "--samples", str(args.samples),
            "--seed", str(args.seed), "--temperature", str(args.temperature),
            "--concurrency", str(args.concurrency),
            "--backend", args.backend, "--base-url", args.base_url,
            "--out-dir", str(args.out_dir),
            "--resume", explicit_run_id,
        ]
        if args.report_out:
            cmd.extend(["--report-out", str(args.report_out)])
        if args.preset:
            cmd.extend(["--preset", args.preset])
        if args.language != "all":
            cmd.extend(["--language", args.language])
        if args.tasks:
            cmd.extend(["--tasks", args.tasks])
        if args.max_tokens:
            cmd.extend(["--max-tokens", str(args.max_tokens)])
        if args.dry_run:
            cmd.append("--dry-run")
        if args.powermetrics:
            cmd.append("--powermetrics")
        if args.tool_mode != "native":
            cmd.extend(["--tool-mode", args.tool_mode])
        if args.agent_cmd:
            cmd.extend(["--agent-cmd", args.agent_cmd])
        if args.with_v5_extensions:
            cmd.append("--with-v5-extensions")
        if args.with_v6_expansion:
            cmd.append("--with-v6-expansion")
        if args.with_frontier_ceiling:
            cmd.append("--with-frontier-ceiling")
        if args.pack:
            cmd.extend(["--pack", str(args.pack)])
        if args.pack_only:
            cmd.append("--pack-only")
        if args.allow_py_pack:
            cmd.append("--allow-py-pack")
        if args.chaos:
            cmd.extend(["--chaos", args.chaos])
        if args.budget:
            cmd.extend(["--budget", str(args.budget)])
        if args.max_usd is not None:
            cmd.extend(["--max-usd", str(args.max_usd)])
        if args.strict_budget:
            cmd.append("--strict-budget")
        if args.offload_mode != "shared":
            cmd.extend(["--offload-mode", args.offload_mode])
        if args.adaptive:
            cmd.append("--adaptive")
        rc = w6.main(cmd)
        if rc == 0 and not args.dry_run and (exact_run_dir / "results.json").exists():
            card_img: Optional[pathlib.Path] = None
            if args.export_social:
                from bench_tc.reports.social_cards import export_social_pack
                export_social_pack(exact_run_dir, exact_run_dir / "social")
                card_img = exact_run_dir / "social" / "card_1_overview_radar.png"
            if args.log_mlflow or args.log_wandb:
                from bench_tc.integrations.bridges import log_to_tracking
                log_to_tracking(exact_run_dir / "results.json", mlflow_uri=args.log_mlflow, wandb_project=args.log_wandb)
            if args.notify:
                from bench_tc.automation.notify import send_notification
                send_notification(
                    args.notify,
                    f"bench-tc run finished ({exact_run_dir.name})",
                    f"Models: {args.models} · Profile: {args.profile}",
                    image_path=card_img,
                )
        if rc == 0 and args.judge and not args.dry_run:
            models = list(w1.DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
            run_judge_suite(models, args.judge, args.base_url, exact_run_dir / "judge_pref", offload_mode=args.offload_mode)
        return rc
    if args.cmd == "ab-compare":
        return run_engine_ab(
            model_a=args.model_a, url_a=args.url_a, label_a=args.label_a,
            model_b=args.model_b or args.model_a, url_b=args.url_b, label_b=args.label_b,
            pillars=[x.strip() for x in args.pillars.split(",") if x.strip()],
            profile=args.profile, samples=args.samples, seed=args.seed, out_dir=args.out_dir,
        )
    if args.cmd == "judge-run":
        models = list(w1.DEFAULT_MODELS_ORDERED) if args.models.lower() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
        return run_judge_suite(models, args.judge_model, args.base_url, args.out_dir, offload_mode=args.offload_mode)
    if args.cmd == "calibrate":
        eff_model = args.model or w1.DEFAULT_MODELS_ORDERED[0]
        return cmd_calibrate(
            model=eff_model, profile=args.profile, samples=args.samples,
            base_url=args.base_url, out_dir=args.out_dir, low=args.low, high=args.high,
            from_results=args.from_results,
        )
    if args.cmd == "verify-v5":
        s_int, _ = w1.resolve_seed(args.seed)
        from bench_tc.pillars.safety_plus import build_safety_plus_tasks
        from bench_tc.pillars.greek_v2 import build_greek_v2_tasks
        from bench_tc.pillars.multimodal_v2 import build_multimodal_v2_tasks
        from bench_tc.agents.p17_multi_agent import verify_p17
        all_ext = build_safety_plus_tasks(s_int) + build_greek_v2_tasks(s_int) + build_multimodal_v2_tasks(s_int)
        failed = 0
        for t in all_ext:
            if not w1.GraderRegistry.grade(t.oracle, t.grader).passed:
                print(f"  [FAIL] {t.id} oracle")
                failed += 1
            for neg in t.negative_controls:
                if w1.GraderRegistry.grade(neg, t.grader).passed:
                    print(f"  [FAIL] {t.id} negative control unexpectedly passed")
                    failed += 1
        rc17 = verify_p17(s_int)
        ok_all = (failed == 0 and rc17 == 0)
        print(f"[VERIFY-V5] seed={s_int}: {len(all_ext)} extension tasks + 2 P17 multi-agent envs -> {'PASS' if ok_all else 'FAIL'} ({len(all_ext) - failed}/{len(all_ext)})")
        return 0 if ok_all else 1
    if args.cmd == "verify-v6":
        s_int, _ = w1.resolve_seed(args.seed)
        from bench_tc.pillars.expansion_v6 import verify_expansion_v6
        return verify_expansion_v6(seed=s_int)
    if args.cmd == "verify-frontier":
        s_int, _ = w1.resolve_seed(args.seed)
        from bench_tc.agents.expansion_v6_envs import verify_frontier_ceiling
        return verify_frontier_ceiling(seed=s_int)
    if args.cmd == "agent-eval":
        from bench_tc.agents import envs_p12_p16 as w5
        from bench_tc.agents.external_agent import run_external_agent_episode
        s_int, _ = w1.resolve_seed(args.seed)
        pids = [x.strip() for x in args.pillars.split(",") if x.strip()]
        specs = [sp for pid in pids if pid in w5.TIER_B_BUILDERS for sp in w5.TIER_B_BUILDERS[pid](s_int)][: args.limit]
        passed_n = 0
        for sp in specs:
            ep = run_external_agent_episode(sp["env_factory"](), args.agent_cmd, task_id=sp["id"], pillar=sp["pillar"], seed=s_int, timeout_s=args.timeout_s)
            passed_n += int(ep.passed)
            print(f"  [AGENT-EVAL] {sp['id']}: passed={ep.passed} ({ep.wall_s}s) | {ep.details[:80]}")
        print(f"[AGENT-EVAL] Summary: {passed_n}/{len(specs)} passed.")
        return 0
    if args.cmd == "sandwich":
        s_int, _ = w1.resolve_seed(args.seed)
        from bench_tc.agents.p17_multi_agent import cmd_sandwich
        return cmd_sandwich(args.planner, args.worker, base_url=args.base_url, seed=s_int, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
