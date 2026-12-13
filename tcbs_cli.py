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
import dataclasses
import datetime
import json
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
            scores.append(sc)
            per_task.append({"task_id": t["id"], "family": t["family"], "score_10": sc, "justification": str(obj.get("justification", ""))[:220]})
        mean_100 = round(10.0 * sum(scores) / max(len(scores), 1), 2)
        judge_results.append({"model": model, "judge_model": judge_model, "preference_score_100": mean_100, "tasks": per_task})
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
        "| Rank | Model | Preference Score (0–100) | EQ-Bench | Design Arena | GDPval Memo |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for i, r in enumerate(judge_results, 1):
        tmap = {x["task_id"]: x["score_10"] for x in r["tasks"]}
        md.append(
            f"| {i} | `{r['model']}` | **{r['preference_score_100']:.1f}** | "
            f"{tmap.get('judge_eqbench_01', 0):.1f}/10 | {tmap.get('judge_design_arena_01', 0):.1f}/10 | {tmap.get('judge_gdpval_brief_01', 0):.1f}/10 |"
        )
    (out_dir / "judge_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Separate judge report written to: {out_dir / 'judge_report.md'}")
    return 0


# =============================================================================
# MASTER DISPATCH CLI
# =============================================================================


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=f"AFMBS / TCBS v{w1.AFMBS_VERSION} Unified CLI (All 16 Pillars · 260 Tasks · 873 Coverage)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Delegated Wave 1 & Wave 6 subcommands
    p_cov = sub.add_parser("coverage", help="Generate COVERAGE.md + coverage.json (873/873)")
    p_cov.add_argument("--source", type=pathlib.Path, default=ROOT_DIR / "benchmarks_source.md")
    p_cov.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR)

    sub.add_parser("list", help="List 16-pillar 260-task standard inventory")

    p_prb = sub.add_parser("probe", help="Detect host hardware/tools & optional live model capabilities")
    p_prb.add_argument("--host-only", action="store_true")
    p_prb.add_argument("--base-url", default=DEFAULT_OMLX_BASE_URL)
    p_prb.add_argument("--model", default=DEFAULT_MODELS_ORDERED[0])

    p_st = sub.add_parser("selftest", help="Run Wave 1 core selftests (coverage, SSE, graders, sandbox)")
    p_st.add_argument("--source", type=pathlib.Path, default=ROOT_DIR / "benchmarks_source.md")
    p_st.add_argument("--out-dir", type=pathlib.Path, default=ROOT_DIR)

    p_va = sub.add_parser("verify", help="Verify ALL 260 tasks (oracles=100%, negative controls=0%) + 873 coverage")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
