#!/usr/bin/env python3
"""
AFMBS / TCBS — Interactive Benchmark TUI
=========================================
A colorful, Claude-Code-style interactive CLI for the Train Cell Benchmark Suit.
Stdlib only (ANSI colors + ASCII art, no extra deps). Features:
  - ASCII-art banner and full-color output everywhere
  - /help detailing every command and feature
  - run the benchmark, judge mode, difficulty calibration, leaderboard trends
  - browse every benchmark-related Markdown document
  - save each run's full results to a Markdown file and into the Vault
  - search the Vault
Set TCBS_VAULT_DIR (or pass --vault-dir) to point at the Vault; defaults to ~/AI-Lab/vault.
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import tcbs_wave1 as w1  # noqa: E402
import tcbs_wave6 as w6  # noqa: E402

# ---------------------------------------------------------------------------
# ANSI color layer (disabled when not a TTY so piping stays clean)
# ---------------------------------------------------------------------------
_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


def bold(s): return _c("1", s)
def dim(s): return _c("2", s)
def red(s): return _c("31", s)
def green(s): return _c("32", s)
def yellow(s): return _c("33", s)
def blue(s): return _c("34", s)
def magenta(s): return _c("35", s)
def cyan(s): return _c("36", s)
def white(s): return _c("97", s)
def bblue(s): return _c("94", s)
def bmagenta(s): return _c("95", s)
def bcyan(s): return _c("96", s)


PILLAR_COLOR = {
    "p01": "94", "p02": "96", "p03": "95", "p04": "92", "p05": "93",
    "p06": "94", "p07": "96", "p08": "95", "p09": "92", "p10": "93",
    "p11": "94", "p12": "96", "p13": "95", "p14": "92", "p15": "93", "p16": "94",
}


def pillar_col(pid: str, s: str) -> str:
    return _c(PILLAR_COLOR.get(pid, "37"), s)


BANNER = r"""
 _____ _____ _____ _____      _   _  ___  ____  _____
|_   _|_   _|_   )|  ___|    / \ | |/ _ \|  _ \|  ___|
  | |   | |   | | | |___    / _ \| | | | | |_) | |___
  | |   | |   | | |  ___|  / ___ \ | |_| |  _ <|  ___|
  | |   | |   | | | |     / /   \ \|  _  | |_) | |___
  |_|   |_|   |_| |_|    /_/     \_\_| |_|____/|_____|
        Train Cell Benchmark Suit  ·  AFMBS v{ver}
"""

HELP_TEXT = """\
@H@AFMBS / TCBS Interactive Benchmark UI@/H@ — every command:

  @G@run@/G@        Run the full benchmark for a chosen model/profile/samples,
             then show live scoring: 5 indices, per-pillar scores + 95% CIs,
             telemetry (TTFT, decode tok/s, peak VRAM, prefix-cache hit), failures.
             Writes runs/<id>/leaderboard.md, report.html and ui_result.md.

  @G@judge@/G@      Preference-style judge evaluation (EQ-Bench / Design Arena /
             GDPval memo) with a fixed local judge model. Reports preference
             score AND intra-judge reliability (exact-agreement %). Separate
             from deterministic indices. Writes judge_report.md.

  @G@calibrate@/G@  Difficulty calibration: empirical per-task pass rate vs the
             20-70% frontier window; flags too_easy / too_hard tasks.
             Writes calibration.md + calibration.json.

  @G@trend@/G@      Leaderboard history: per-model Composite/Intelligence/Agentic
             time series across all saved runs, with ASCII sparklines.
             Writes trends.md.

  @G@docs@/G@       Browse every benchmark Markdown document (README, COVERAGE,
             TASK_INVENTORY, COVERAGE_AUDIT, leaderboards, calibration, trends,
             judge reports) with a colored pager.

  @G@vault save@/G@ Save the latest run's full results as a Markdown note into
             the Vault (benchmarks/tcbs/<run>.md).

  @G@vault find@/G@ Search the Vault's Markdown notes for a query.

  @G@help@/G@       Show this help.   @G@quit@/G@  Exit.

Environment: TCBS_VAULT_DIR (or --vault-dir) sets the Vault path;
default ~/AI-Lab/vault. NO_COLOR=1 disables color.
"""


def _help_colored() -> str:
    return (HELP_TEXT.replace("@H@", bmagenta("")).replace("@/H@", _c("0", ""))
            .replace("@G@", green("")).replace("@/G@", _c("0", "")))


def _fmt(v: Optional[float]) -> str:
    return f"{v:.2f}" if isinstance(v, (int, float)) else dim("—")


def _banner() -> None:
    print(cyan(BANNER.format(ver=w1.AFMBS_VERSION)))


def _prompt(s: str) -> str:
    try:
        return input(bmagenta(" tcbs❯ ") + s).strip()
    except (EOFError, KeyboardInterrupt):
        return "quit"


def _latest_result(out_dir: pathlib.Path) -> Optional[Dict[str, Any]]:
    cands = sorted(out_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        return None
    try:
        return json.loads(cands[0].read_text(encoding="utf-8"))
    except Exception:
        return None


def _print_scoring(mr: Dict[str, Any], summ: Dict[str, Any]) -> None:
    idx = summ["indices"]
    print()
    print(bblue("╭──────────────────────────── RESULTS " + "─" * 24))
    print(bblue("│ ") + bold(mr["model"]))
    print(bblue("╰────────────────────────────────────────────────────"))
    rows = [
        ("Composite Index", idx.get("composite"), "93"),
        ("Intelligence Index", idx.get("intelligence"), "96"),
        ("Agentic Index", idx.get("agentic"), "92"),
        ("Coding Index", idx.get("coding"), "94"),
        ("Multimodal Index", idx.get("multimodal"), "95"),
        ("pass^k headline", idx.get("pass_pow_k"), "96"),
    ]
    for label, val, code in rows:
        print(f"  {bold(label):<22}{_c(code, _fmt(val))}")
    print(f"  {bold('Scored tasks'):<22}{green(str(summ.get('scored_tasks')))}  {dim('skipped ' + str(summ.get('skipped_tasks')))}")
    print(bold("\n  Per-pillar scores (95% CI):"))
    ps = summ.get("pillar_scores") or {}
    cis = summ.get("pillar_cis_95") or {}
    for pid in w6.ALL_16_PILLARS:
        v = ps.get(pid)
        ci = cis.get(pid)
        ci_s = dim(f"[{ci[0]:.1f},{ci[1]:.1f}]") if ci else ""
        bar = "█" * int(round((v or 0) / 10)) if v is not None else ""
        print(f"    {pillar_col(pid, pid + ':'):<8}{_fmt(v):>7}  {green(bar)} {ci_s}")
    tel = summ.get("telemetry") or {}
    print(bold("\n  Telemetry:"))
    print(f"    TTFT p50 {tel.get('ttft_p50_s')}s · decode p50 {tel.get('decode_tps_p50')} tok/s · peak VRAM {tel.get('peak_vram_gb')} GB")
    print(f"    prefix-cache hit p50 {tel.get('prefix_cache_hit_rate_p50')} · cached tokens {tel.get('cached_tokens_total')} · energy {tel.get('total_energy_joules')} J")
    worst = sorted([t for t in mr.get("tasks", []) if t.get("pass_at_1") == 0.0], key=lambda t: t["task_id"])[:10]
    if worst:
        print(bold("\n  Sample failures: ") + red(", ".join(f"`{t['task_id']}`" for t in worst)))


def _write_ui_result_md(run_dir: pathlib.Path, mr: Dict[str, Any], summ: Dict[str, Any]) -> pathlib.Path:
    idx = summ["indices"]
    lines = [
        f"# AFMBS/TCBS UI Run — {mr['model']}",
        "",
        f"> Generated {datetime.datetime.now().isoformat(timespec='seconds')} · AFMBS v{w1.AFMBS_VERSION}",
        "",
        "## Indices",
        f"- Composite: {idx.get('composite')}",
        f"- Intelligence: {idx.get('intelligence')}",
        f"- Agentic: {idx.get('agentic')}",
        f"- Coding: {idx.get('coding')}",
        f"- Multimodal: {idx.get('multimodal')}",
        f"- pass^k: {idx.get('pass_pow_k')}",
        f"- Scored: {summ.get('scored_tasks')} · skipped: {summ.get('skipped_tasks')}",
        "",
        "## Per-pillar",
        "| Pillar | Score |",
        "| --- | ---: |",
    ]
    for pid in w6.ALL_16_PILLARS:
        v = (summ.get("pillar_scores") or {}).get(pid)
        if v is not None:
            lines.append(f"| {pid} | {v} |")
    tel = summ.get("telemetry") or {}
    lines += ["", "## Telemetry", f"- TTFT p50: {tel.get('ttft_p50_s')}s", f"- decode p50: {tel.get('decode_tps_p50')} tok/s",
              f"- peak VRAM: {tel.get('peak_vram_gb')} GB", f"- cache-hit p50: {tel.get('prefix_cache_hit_rate_p50')}",
              f"- energy: {tel.get('total_energy_joules')} J"]
    p = run_dir / "ui_result.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _act_run(base_url: str, out_dir: pathlib.Path, vault_dir: Optional[pathlib.Path]) -> None:
    roster = w1.DEFAULT_MODELS_ORDERED
    print(bold("\n  Models:"))
    for i, m in enumerate(roster, 1):
        print(f"   {cyan(f'[{i}]')} {m}")
    ch = _prompt("model # (or q): ")
    if ch.lower() in ("q", ""):
        return
    model = roster[int(ch) - 1] if ch.isdigit() and 1 <= int(ch) <= len(roster) else roster[0]
    prof = _prompt("profile [quick/standard/full] (standard): ") or "standard"
    if prof not in ("quick", "standard", "full"):
        prof = "standard"
    samp = _prompt("samples (1): ") or "1"
    samples = max(1, int(samp)) if samp.isdigit() else 1
    run_id = f"ui_{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
    run_dir = out_dir / run_id
    print(yellow(f"\n  ▶ Running {model} · {prof} · samples={samples}\n"))
    rc = w6.run_master_suite(models=[model], pillars=list(w6.ALL_16_PILLARS), profile=prof,
                             samples=samples, seed=42, temperature=0.2, base_url=base_url,
                             backend_name="omlx", run_dir=run_dir, desktop_report=None)
    if rc != 0:
        print(red("  run failed")); return
    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    mr = res["models"][0]
    summ = mr.get("summary") or w6.compute_all_indices(mr.get("tasks", []))
    _print_scoring(mr, summ)
    p = _write_ui_result_md(run_dir, mr, summ)
    print(dim(f"\n  wrote {p} · {run_dir/'report.html'} · {run_dir/'leaderboard.md'}"))
    if vault_dir:
        _vault_save(vault_dir, run_id, mr, summ)


def _act_judge(base_url: str, out_dir: pathlib.Path) -> None:
    import tcbs_cli  # lazy: avoid circular import
    models = list(w1.DEFAULT_MODELS_ORDERED)
    print(bold("\n  Judge models (candidate → judge):"))
    jm = _prompt("judge model (DaisyRose-27B-MLX-6bit): ") or "DaisyRose-27B-MLX-6bit"
    out = out_dir / "judge_pref"
    print(yellow("\n  ▶ Running judge suite...\n"))
    tcbs_cli.run_judge_suite(models, jm, base_url, out)
    jr = out / "judge_report.md"
    if jr.exists():
        print(green(f"\n  judge report: {jr}"))
        print(dim("  (preference score + intra-judge exact-agreement reliability)"))


def _act_calibrate(base_url: str, out_dir: pathlib.Path) -> None:
    import tcbs_cli
    roster = w1.DEFAULT_MODELS_ORDERED
    print(bold("\n  Models:"))
    for i, m in enumerate(roster, 1):
        print(f"   {cyan(f'[{i}]')} {m}")
    ch = _prompt("model # (1): ")
    model = roster[int(ch) - 1] if ch.isdigit() and 1 <= int(ch) <= len(roster) else roster[0]
    prof = _prompt("profile [quick/standard] (quick): ") or "quick"
    out = out_dir / "calibration"
    tcbs_cli.cmd_calibrate(model=model, profile=prof if prof in ("quick", "standard", "full") else "quick",
                           samples=1, base_url=base_url, out_dir=out, low=0.20, high=0.70, from_results=None)


def _act_trend(out_dir: pathlib.Path) -> None:
    import tcbs_cli
    tcbs_cli.cmd_trend(out_dir, None)
    t = out_dir / "trends.md"
    if t.exists():
        print(green(f"\n  {t}"))


def _md_docs() -> List[pathlib.Path]:
    pats = ["README.md", "COVERAGE.md", "TASK_INVENTORY.md", "COVERAGE_AUDIT.md", "ATTRIBUTION.md"]
    files = [ROOT / p for p in pats if (ROOT / p).exists()]
    files += sorted((ROOT / "runs").rglob("leaderboard.md"))
    files += sorted((ROOT / "runs").rglob("calibration.md"))
    files += sorted((ROOT / "runs").rglob("trends.md"))
    files += sorted((ROOT / "runs").rglob("judge_report.md"))
    files += sorted((ROOT / "runs").rglob("ui_result.md"))
    return [f for f in files if f.exists()]


def _act_docs() -> None:
    docs = _md_docs()
    if not docs:
        print(yellow("  no benchmark MD documents found")); return
    print(bold("\n  Benchmark documents:"))
    for i, f in enumerate(docs, 1):
        print(f"   {cyan(f'[{i}]')} {f.relative_to(ROOT)}")
    ch = _prompt("open # (or q): ")
    if not ch.isdigit() or not (1 <= int(ch) <= len(docs)):
        return
    f = docs[int(ch) - 1]
    txt = f.read_text(encoding="utf-8", errors="replace")
    print(dim(f"\n  ── {f.name} ({len(txt)} chars) ──\n"))
    for ln in txt.splitlines()[:120]:
        print(cyan("  │ ") + ln)
    if len(txt.splitlines()) > 120:
        print(dim(f"  … {len(txt.splitlines()) - 120} more lines"))


def _vault_save(vault_dir: pathlib.Path, run_id: str, mr: Dict[str, Any], summ: Dict[str, Any]) -> None:
    d = vault_dir / "benchmarks" / "tcbs"
    d.mkdir(parents=True, exist_ok=True)
    idx = summ["indices"]
    note = [
        f"# TCBS Run — {mr['model']} ({run_id})",
        "",
        f"AFMBS v{w1.AFMBS_VERSION} · {datetime.datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Composite {idx.get('composite')} · Intelligence {idx.get('intelligence')} · Agentic {idx.get('agentic')}",
        f"Coding {idx.get('coding')} · Multimodal {idx.get('multimodal')} · pass^k {idx.get('pass_pow_k')}",
        f"Scored {summ.get('scored_tasks')} / skipped {summ.get('skipped_tasks')}",
    ]
    p = d / f"{run_id}.md"
    p.write_text("\n".join(note) + "\n", encoding="utf-8")
    print(green(f"  vault: saved {p}"))


def _vault_find(vault_dir: pathlib.Path) -> None:
    q = _prompt("vault search: ").lower()
    if not q:
        return
    hits = 0
    for f in vault_dir.rglob("*.md"):
        try:
            txt = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if q in txt.lower():
            hits += 1
            for ln in txt.splitlines():
                if q in ln.lower():
                    print(f"  {green(f.relative_to(vault_dir))}: {ln.strip()[:100]}")
                    break
    print(dim(f"  {hits} files match '{q}'"))


def main(base_url: str, out_dir: pathlib.Path, vault_dir: Optional[pathlib.Path]) -> int:
    _banner()
    print(dim(f"  backend: {base_url}   vault: {vault_dir or '(unset — TCBS_VAULT_DIR)'}"))
    print(dim("  type 'help' for all commands, 'quit' to exit\n"))
    while True:
        cmd = _prompt("")
        low = cmd.lower()
        if low in ("q", "quit", "exit"):
            print(cyan("  bye.")); return 0
        if low in ("help", "/help", "?", "h"):
            print(_help_colored()); continue
        if low.startswith("run"):
            _act_run(base_url, out_dir, vault_dir)
        elif low.startswith("judge"):
            _act_judge(base_url, out_dir)
        elif low.startswith("calib"):
            _act_calibrate(base_url, out_dir)
        elif low.startswith("trend"):
            _act_trend(out_dir)
        elif low.startswith("doc"):
            _act_docs()
        elif low.startswith("vault save"):
            if not vault_dir:
                print(yellow("  vault dir unset")); continue
            res = _latest_result(out_dir)
            if not res:
                print(yellow("  no results yet — run first")); continue
            mr = res["models"][0]
            summ = mr.get("summary") or w6.compute_all_indices(mr.get("tasks", []))
            _vault_save(vault_dir, res.get("run_id", out_dir.name), mr, summ)
        elif low.startswith("vault find") or low.startswith("vault search"):
            if vault_dir:
                _vault_find(vault_dir)
            else:
                print(yellow("  vault dir unset"))
        elif low == "":
            continue
        else:
            print(dim(f"  unknown '{cmd}' — try 'help'"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=w1.DEFAULT_OMLX_BASE_URL)
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "runs")
    ap.add_argument("--vault-dir", type=pathlib.Path,
                    default=pathlib.Path(os.environ.get("TCBS_VAULT_DIR", str(pathlib.Path.home() / "AI-Lab" / "vault"))))
    a = ap.parse_args()
    sys.exit(main(a.base_url, a.out_dir, a.vault_dir))