#!/usr/bin/env python3
"""
bench-tc — Interactive Benchmark Menu & Terminal UI
===================================================
Fast-loading terminal UI (no heavy eager runner imports at import time):
- 0-argument friendly launcher with clear top-level choices:
  1) Μέτρηση ταχύτητας (`speed`)
  2) Ποιότητα (`run`)
  3) Σύγκριση (`compare`)
  4) Αποτελέσματα (`results` / `inspect` / `serve`)
- Preserves all legacy commands: `doctor`, `judge`, `calibrate`, `trend`,
  `graph`, `models`, `inspect`, `export`, `share`, `docs`, `vault save`,
  `vault find`, `help`, `clear`, `quit`.
Env: BENCH_TC_VAULT_DIR (or --vault-dir; legacy TCBS_VAULT_DIR also supported). NO_COLOR=1 disables color.
"""
from __future__ import annotations

import datetime
import itertools
import json
import os
import pathlib
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from bench_tc import __version__ as BENCH_TC_VERSION


def _resolve_root() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    if len(here.parents) > 2:
        cand = here.parents[2]
        if (cand / "pyproject.toml").exists() and (cand / "config").is_dir():
            return cand
    return pathlib.Path.cwd()


ROOT = _resolve_root()
ALL_16_PILLARS: Tuple[str, ...] = tuple(f"p{i:02d}" for i in range(1, 17))

# ---------------------------------------------------------------------------
# Color layer
# ---------------------------------------------------------------------------
_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


def bold(s: str) -> str: return _c("1", s)
def dim(s: str) -> str: return _c("2", s)
def red(s: str) -> str: return _c("31", s)
def green(s: str) -> str: return _c("32", s)
def yellow(s: str) -> str: return _c("33", s)
def cyan(s: str) -> str: return _c("36", s)
def bblue(s: str) -> str: return _c("94", s)
def bcyan(s: str) -> str: return _c("96", s)
def bgreen(s: str) -> str: return _c("92", s)
def byellow(s: str) -> str: return _c("93", s)
def bmagenta(s: str) -> str: return _c("95", s)


GRADIENT = ["96", "95", "94", "92", "93"]
PILLAR_COLOR = {f"p{i:02d}": GRADIENT[i % len(GRADIENT)] for i in range(1, 17)}


def pillar_col(pid: str, s: str) -> str:
    return _c(PILLAR_COLOR.get(pid, "37"), s)


LOGO = r"""
██████╗ ███████╗███╗   ██╗ ██████╗██╗  ██║   ████████╗ ██████╗
██╔══██╗██╔════╝████╗  ██║██╔════╝██║  ██║   ╚══██╔══╝██╔════╝
██████╔╝█████╗  ██╔██╗ ██║██║     ███████║█████╗██║   ██║
██╔══██╗██╔══╝  ██║╚██╗██║██║     ██╔══██║╚════╝██║   ██║
██████╔╝███████╗██║ ╚████║╚██████╗██║  ██║      ██║   ╚██████╗
╚═════╝ ╚══════╝╚═╝  ╚═══╝╚═════╝╚═╝  ╚═╝      ╚═╝    ╚═════╝
"""
LOGO_SUB = "B E N C H - T C   ·   L O C A L   S P E E D  &  F R O N T I E R   L L M   B E N C H M A R K"
LOGO_ROW_COLORS = ["38;5;25", "38;5;26", "38;5;32", "38;5;38", "38;5;117", "38;5;255"]
SEA_SUB = "38;5;73"
SEA_PANEL = "38;5;45"
TAGLINE = "bench-tc · local speed · deterministic quality · honest statistics"


def _gradient_logo() -> str:
    rows = [ln for ln in LOGO.splitlines() if ln.strip()]
    out = [_c(LOGO_ROW_COLORS[i % len(LOGO_ROW_COLORS)], ln) for i, ln in enumerate(rows)]
    out.append(_c(SEA_SUB, LOGO_SUB))
    return "\n".join(out)


def _strip(s: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", s)


def _box(lines: List[str], color: str = "96") -> str:
    w = max((len(_strip(ln)) for ln in lines), default=0) + 4
    top = _c(color, "╭" + "─" * (w - 2) + "╮")
    bot = _c(color, "╰" + "─" * (w - 2) + "╯")
    mid = [_c(color, "│") + " " + ln + " " * (w - 4 - len(_strip(ln))) + " " + _c(color, "│") for ln in lines]
    return "\n".join([top, *mid, bot])


def _quick_menu() -> str:
    items = [
        bold("Κύριο Μενού (επίλεξε 1–4 ή πληκτρολόγησε εντολή):"),
        f"  {cyan('[1]')} {bold('Μέτρηση ταχύτητας')}  {dim('(`speed` — TTFT, decode tok/s, throughput στο δικό σου μηχάνημα)')}",
        f"  {cyan('[2]')} {bold('Ποιότητα')}           {dim('(`run` — quick / screen 80 / standard 267 / full)')}",
        f"  {cyan('[3]')} {bold('Σύγκριση')}           {dim('(`compare` — 2 runs σε ταχύτητα ή ποιότητα με 95% CI)')}",
        f"  {cyan('[4]')} {bold('Αποτελέσματα')}       {dim('(`results` — προβολή saved runs, inspect, graph ή local dashboard)')}",
        f"  {cyan('[r]')} {bold('Επιδιόρθωση run')}    {dim('(`repair` — επανάληψη μόνο των infra_error/pending tasks)')}",
        f"  {cyan('[d]')} {bold('Έλεγχος περιβάλλοντος')} {dim('(`doctor --local-only` — hardware, live servers, εργαλεία)')}",
    ]
    return _box(items, "96")


def _hero(base_url: str, vault: Optional[pathlib.Path]) -> str:
    meta = [
        _c("96", "version") + "  " + bold(f"bench-tc v{BENCH_TC_VERSION}"),
        _c("96", "backend") + "  " + base_url,
        _c("96", "vault") + "    " + (str(vault) if vault else dim("(unset — BENCH_TC_VAULT_DIR)")),
        _c("96", "scope") + "    local speed (24 scenarios) · 267 standard tasks · 16 pillars · deterministic graders",
    ]
    return _gradient_logo() + "\n" + _box([dim(TAGLINE), *meta], SEA_PANEL) + "\n" + _quick_menu()


HELP_TEXT = """\
@H@bench-tc — Interactive Benchmark UI@/H@

  @G@speed@/G@  [1] Local speed benchmark (TTFT, per-request decode, total throughput).
  @G@run@/G@    [2] Quality benchmark for a model/profile (quick/screen/standard/full).
  @G@compare@/G@ [3] Compare two saved runs (speed and/or paired quality with 95% CI).
  @G@results@/G@ [4] Browse saved speed & quality runs, inspect failures or open dashboard.
  @G@repair@/G@  [r] Selectively retry ONLY infra_error/pending tasks in a saved run.
  @G@doctor@/G@  [d] Inspect local hardware, live servers, tools & configuration pitfalls.

  @G@judge@/G@      Preference judge eval (EQ-Bench / Design Arena / GDPval) — separate report.
  @G@calibrate@/G@  Difficulty calibration: per-task pass rate vs 20-70% window.
  @G@trend@/G@      Leaderboard history: per-model index time series + sparklines.
  @G@graph@/G@      Per-model performance graph: colored index bars + HTML chart.
  @G@models@/G@     List configured models + auto-discover live local servers.
  @G@inspect@/G@    Inspect failed tasks, thinking, tool traces & grader diffs.
  @G@export@/G@     Export retina PNG/SVG social cards (16x9, square, carousel).
  @G@share@/G@      Build turnkey share pack (<=280-char posts, Reddit MD, alt text & PNGs).
  @G@docs@/G@       Browse benchmark Markdown documents.
  @G@vault save@/G@ Save latest run results into the Vault (benchmarks/bench-tc/).
  @G@vault find@/G@ Search the Vault's Markdown notes.
  @G@help@/G@ this help · @G@clear@/G@ redraw · @G@quit@/G@ exit.
"""


def _help_colored() -> str:
    s = re.sub(r"@H@(.*?)@/H@", lambda m: bmagenta(m.group(1)), HELP_TEXT, flags=re.DOTALL)
    s = re.sub(r"@G@(.*?)@/G@", lambda m: green(m.group(1)), s, flags=re.DOTALL)
    return s


class Spinner:
    def __init__(self, label: str):
        self.label = label
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None

    def _run(self) -> None:
        for f in itertools.cycle(["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]):
            if self._stop.is_set():
                break
            sys.stdout.write(f"\r  {bcyan(f)} {dim(self.label)}   ")
            sys.stdout.flush()
            time.sleep(0.08)
        sys.stdout.write("\r" + " " * (len(self.label) + 8) + "\r")
        sys.stdout.flush()

    def __enter__(self) -> "Spinner":
        if _COLOR:
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=1)


def _fmt(v: Optional[float]) -> str:
    return f"{v:.2f}" if isinstance(v, (int, float)) else dim("—")


def _prompt(s: str) -> str:
    try:
        return input(bmagenta(" bench-tc ") + bcyan("❯ ") + s).strip()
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
    print(_box([
        bold(mr["model"]) + "  " + dim("· bench-tc v" + BENCH_TC_VERSION),
        "",
        f"  Composite   {_c('93', _fmt(idx.get('composite')))}   Intelligence  {_c('96', _fmt(idx.get('intelligence')))}",
        f"  Agentic     {_c('92', _fmt(idx.get('agentic')))}   Coding        {_c('94', _fmt(idx.get('coding')))}",
        f"  Multimodal  {_c('95', _fmt(idx.get('multimodal')))}   pass@k / pass^k  {_c('96', _fmt(idx.get('pass_at_k')))} / {_c('96', _fmt(idx.get('pass_pow_k')))}",
        f"  scored {green(str(summ.get('scored_tasks')))} · skipped {dim(str(summ.get('skipped_tasks')))}",
    ], "93"))
    print(bold("\n  Per-pillar (95% CI):"))
    ps = summ.get("pillar_scores") or {}
    cis = summ.get("pillar_cis_95") or {}
    for pid in ALL_16_PILLARS:
        v = ps.get(pid)
        ci = cis.get(pid)
        ci_s = dim(f"[{ci[0]:.1f},{ci[1]:.1f}]") if ci else ""
        val_txt = f"{v:6.2f}" if isinstance(v, (int, float)) else dim(f"{'—':>6}")
        bar = _c(PILLAR_COLOR.get(pid, "37"), "█" * int(round((v or 0) / 5))) if v is not None else ""
        print(f"    {pillar_col(pid, pid + ':')}  {val_txt}  {bar} {ci_s}")
    tel = summ.get("telemetry") or {}
    print(bold("\n  Telemetry:"))
    print(f"    TTFT p50 {tel.get('ttft_p50_s')}s · decode p50 {tel.get('decode_tps_p50')} tok/s · VRAM {tel.get('peak_vram_gb')} GB")
    print(f"    cache-hit p50 {tel.get('prefix_cache_hit_rate_p50')} · cached {tel.get('cached_tokens_total')} tok · energy {tel.get('total_energy_joules')} J")
    worst = sorted([t for t in mr.get("tasks", []) if t.get("pass_at_1") == 0.0], key=lambda t: t["task_id"])[:10]
    if worst:
        print(bold("\n  Failures: ") + red(", ".join(f"`{t['task_id']}`" for t in worst)))


def _write_ui_result_md(run_dir: pathlib.Path, mr: Dict[str, Any], summ: Dict[str, Any]) -> pathlib.Path:
    idx = summ["indices"]
    lines = [
        f"# bench-tc UI Run — {mr['model']}", "",
        f"> {datetime.datetime.now().isoformat(timespec='seconds')} · bench-tc v{BENCH_TC_VERSION}", "",
        "## Indices", f"- Composite: {idx.get('composite')}", f"- Intelligence: {idx.get('intelligence')}",
        f"- Agentic: {idx.get('agentic')}", f"- Coding: {idx.get('coding')}", f"- Multimodal: {idx.get('multimodal')}",
        f"- pass^k: {idx.get('pass_pow_k')}", f"- Scored: {summ.get('scored_tasks')} · skipped: {summ.get('skipped_tasks')}",
        "", "## Per-pillar", "| Pillar | Score |", "| --- | ---: |",
    ]
    for pid in ALL_16_PILLARS:
        v = (summ.get("pillar_scores") or {}).get(pid)
        if v is not None:
            lines.append(f"| {pid} | {v} |")
    tel = summ.get("telemetry") or {}
    lines += [
        "", "## Telemetry", f"- TTFT p50: {tel.get('ttft_p50_s')}s", f"- decode p50: {tel.get('decode_tps_p50')} tok/s",
        f"- VRAM: {tel.get('peak_vram_gb')} GB", f"- cache-hit p50: {tel.get('prefix_cache_hit_rate_p50')}",
        f"- energy: {tel.get('total_energy_joules')} J",
    ]
    p = run_dir / "ui_result.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _act_speed(base_url: str, out_dir: pathlib.Path) -> None:
    from bench_tc.core.doctor import run_doctor
    from bench_tc.core.speed_suite import cmd_speed

    doc = run_doctor(local_only=True, base_url=base_url)
    live = doc.get("discovered_models") or []
    print(bold("\n  Μέτρηση τοπικής ταχύτητας (`bench-tc speed`):"))
    if live:
        for i, m in enumerate(live, 1):
            print(f"   {cyan(f'[{i}]')} {m['id']}  {green('[' + m['backend'] + ']')}")
    else:
        print(yellow("   Δεν βρέθηκε live τοπικός server. Μπορείς να κάνεις dry-run ή να δώσεις model ID."))
    ch = _prompt("model # ή model id (Enter=auto, q=άκυρο): ")
    if ch.lower() == "q":
        return
    model: Optional[str] = None
    if ch.isdigit() and 1 <= int(ch) <= len(live):
        model = str(live[int(ch) - 1]["id"])
        base_url = str(live[int(ch) - 1]["base_url"])
    elif ch:
        model = ch
    prof = _prompt("profile [quick/standard/sustained] (quick): ") or "quick"
    if prof not in ("quick", "standard", "sustained"):
        prof = "quick"
    mode = _prompt("mode [my-machine/common-protocol] (my-machine): ") or "my-machine"
    if mode not in ("my-machine", "common-protocol"):
        mode = "my-machine"
    dry_s = _prompt("dry-run? [y/N]: ").lower()
    dry = dry_s in ("y", "yes", "ν", "ναι")
    cmd_speed(model=model, profile=prof, mode=mode, base_url=base_url, out_dir=out_dir, dry_run=dry)


def _act_compare(out_dir: pathlib.Path) -> None:
    from bench_tc import cli as tcbs_cli

    speed_runs = sorted(out_dir.rglob("speed_results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    qual_runs = sorted(out_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    all_runs = [("speed", p.parent) for p in speed_runs[:10]] + [("quality", p.parent) for p in qual_runs[:10]]
    if len(all_runs) < 2:
        print(yellow("  Χρειάζονται τουλάχιστον 2 saved runs για σύγκριση (ή δώσε paths)."))
    else:
        print(bold("\n  Πρόσφατα runs:"))
        for i, (kind, rdir) in enumerate(all_runs, 1):
            print(f"   {cyan(f'[{i}]')} [{kind}] {rdir.name}")
    a_in = _prompt("Run A (# ή path, q): ")
    if a_in.lower() in ("q", ""):
        return
    b_in = _prompt("Run B (# ή path, q): ")
    if b_in.lower() in ("q", ""):
        return
    path_a = all_runs[int(a_in) - 1][1] if (a_in.isdigit() and 1 <= int(a_in) <= len(all_runs)) else pathlib.Path(a_in)
    path_b = all_runs[int(b_in) - 1][1] if (b_in.isdigit() and 1 <= int(b_in) <= len(all_runs)) else pathlib.Path(b_in)
    tcbs_cli.cmd_compare(path_a, path_b, metric="all")


def _act_repair(base_url: str, out_dir: pathlib.Path) -> None:
    from bench_tc import runner as w6

    manifests = sorted(out_dir.rglob("run_manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
    if not manifests:
        print(yellow("  Δεν βρέθηκαν runs με run_manifest.json για επιδιόρθωση."))
        return
    print(bold("\n  Πρόσφατα runs για επιλεκτική επιδιόρθωση infra_error:"))
    for i, mp in enumerate(manifests, 1):
        print(f"   {cyan(f'[{i}]')} {mp.parent.name}")
    ch = _prompt("Run # ή path (q): ")
    if ch.lower() in ("q", ""):
        return
    target = manifests[int(ch) - 1].parent if (ch.isdigit() and 1 <= int(ch) <= len(manifests)) else pathlib.Path(ch)
    try:
        w6.repair_infra_errors(target, base_url=base_url)
    except Exception as exc:
        print(red(f"  repair error: {exc}"))


def _act_results(out_dir: pathlib.Path) -> None:
    speed_runs = sorted(out_dir.rglob("speed_results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    qual_runs = sorted(out_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    print(bold("\n  Αποθηκευμένα αποτελέσματα:"))
    print(f"    Speed runs:   {len(speed_runs)}")
    for p in speed_runs[:5]:
        print(f"      · {p.parent.name}  ({dim(str(p.parent / 'speed_report.html'))})")
    print(f"    Quality runs: {len(qual_runs)}")
    for p in qual_runs[:5]:
        print(f"      · {p.parent.name}  ({dim(str(p.parent / 'report.html'))})")
    ch = _prompt("Ενέργεια [inspect / graph / trend / serve / Enter]: ").lower()
    if ch == "inspect":
        from bench_tc.inspector import cmd_inspect
        cmd_inspect(out_dir, out_dir)
    elif ch == "graph":
        from bench_tc import cli as tcbs_cli
        tcbs_cli.cmd_graph(out_dir, None)
    elif ch == "trend":
        from bench_tc import cli as tcbs_cli
        tcbs_cli.cmd_trend(out_dir, None)
    elif ch == "serve":
        from bench_tc.reports.server import cmd_serve
        cmd_serve(out_dir)


def _act_run(base_url: str, out_dir: pathlib.Path, vault_dir: Optional[pathlib.Path]) -> None:
    from bench_tc.core import engine as w1
    from bench_tc import runner as w6

    live = w1.discover_live_models(
        extra_endpoints=[("server", base_url, w1.load_omlx_api_key())] if base_url else None,
        omlx_api_key=w1.load_omlx_api_key(),
    )
    roster: List[Tuple[str, str]] = []
    seen = set()
    for it in live:
        if it["id"] not in seen:
            seen.add(it["id"])
            roster.append((it["id"], f"live:{it['backend']}"))
    for m in w1.DEFAULT_MODELS_ORDERED:
        if m not in seen:
            seen.add(m)
            roster.append((m, "config"))
    print(bold("\n  Models (live discovered + configured):"))
    for i, (m, tag) in enumerate(roster, 1):
        badge = green(f"[{tag}]") if tag.startswith("live") else dim(f"[{tag}]")
        print(f"   {cyan(f'[{i}]')} {m}  {badge}")
    ch = _prompt("model # or model id (q): ")
    if ch.lower() in ("q", ""):
        return
    if ch.isdigit() and 1 <= int(ch) <= len(roster):
        model = roster[int(ch) - 1][0]
    else:
        model = ch
    prof = _prompt("profile [quick/screen/ceiling/standard/full] (screen): ") or "screen"
    if prof not in ("quick", "screen", "ceiling", "standard", "full"):
        prof = "screen"
    samp = _prompt("samples (1): ") or "1"
    samples = max(1, int(samp)) if samp.isdigit() else 1
    run_id = f"ui_{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"
    run_dir = out_dir / run_id
    print(yellow(f"\n  ▶ {model} · {prof} · samples={samples}\n"))
    rc = w6.run_master_suite(
        models=[model], pillars=list(ALL_16_PILLARS), profile=prof,
        samples=samples, seed=42, temperature=0.2, base_url=base_url,
        backend_name="omlx", run_dir=run_dir, desktop_report=None,
    )
    if rc != 0:
        print(red("  run failed"))
        return
    res_path = run_dir / "results.json"
    if not res_path.exists():
        print(yellow("  no results.json produced (model may have been skipped)"))
        return
    res = json.loads(res_path.read_text(encoding="utf-8"))
    if not (res.get("models") or []):
        print(yellow("  run produced no scored model results"))
        return
    mr = res["models"][0]
    summ = mr.get("summary") or w6.compute_all_indices(mr.get("tasks", []))
    _print_scoring(mr, summ)
    p = _write_ui_result_md(run_dir, mr, summ)
    print(green(f"\n  ✓ wrote {p} · report.html · leaderboard.md"))
    if vault_dir:
        _vault_save(vault_dir, run_id, mr, summ)


def _act_judge(base_url: str, out_dir: pathlib.Path) -> None:
    from bench_tc.core import engine as w1
    from bench_tc import cli as tcbs_cli

    jm = _prompt("judge model (DaisyRose-27B-MLX-6bit): ") or "DaisyRose-27B-MLX-6bit"
    out = out_dir / "judge_pref"
    print(yellow("\n  ▶ judge suite…\n"))
    tcbs_cli.run_judge_suite(list(w1.DEFAULT_MODELS_ORDERED), jm, base_url, out)
    jr = out / "judge_report.md"
    if jr.exists():
        print(green(f"\n  ✓ judge report: {jr}"))


def _act_calibrate(base_url: str, out_dir: pathlib.Path) -> None:
    from bench_tc.core import engine as w1
    from bench_tc import cli as tcbs_cli

    roster = w1.DEFAULT_MODELS_ORDERED
    print(bold("\n  Models:"))
    for i, m in enumerate(roster, 1):
        print(f"   {cyan(f'[{i}]')} {m}")
    ch = _prompt("model # (1): ")
    model = roster[int(ch) - 1] if ch.isdigit() and 1 <= int(ch) <= len(roster) else roster[0]
    prof = _prompt("profile [quick/screen/standard] (quick): ") or "quick"
    print(yellow(f"\n  ▶ calibrating {model} ({prof})…\n"))
    tcbs_cli.cmd_calibrate(
        model=model, profile=prof if prof in ("quick", "screen", "standard", "full") else "quick",
        samples=1, base_url=base_url, out_dir=out_dir / "calibration",
        low=0.20, high=0.70, from_results=None,
    )


def _act_trend(out_dir: pathlib.Path) -> None:
    from bench_tc import cli as tcbs_cli
    with Spinner("scanning run history…"):
        tcbs_cli.cmd_trend(out_dir, None)
    t = out_dir / "trends.md"
    if t.exists():
        print(green(f"\n  ✓ {t}"))


def _md_docs() -> List[pathlib.Path]:
    pats = ["README.md", "GETTING_STARTED.md", "COVERAGE.md", "TASK_INVENTORY.md", "COVERAGE_AUDIT.md", "ATTRIBUTION.md"]
    files = [ROOT / p for p in pats if (ROOT / p).exists()]
    for pat in ("leaderboard.md", "calibration.md", "trends.md", "judge_report.md", "ui_result.md"):
        files += sorted((ROOT / "runs").rglob(pat))
    return [f for f in files if f.exists()]


def _act_docs() -> None:
    docs = _md_docs()
    if not docs:
        print(yellow("  no benchmark MD documents found"))
        return
    print(bold("\n  Benchmark documents:"))
    for i, f in enumerate(docs, 1):
        print(f"   {cyan(f'[{i}]')} {f.relative_to(ROOT)}")
    ch = _prompt("open # (q): ")
    if not ch.isdigit() or not (1 <= int(ch) <= len(docs)):
        return
    f = docs[int(ch) - 1]
    txt = f.read_text(encoding="utf-8", errors="replace")
    print(_box([bold(f.name), dim(f"{len(txt)} chars")], "96"))
    for ln in txt.splitlines()[:120]:
        print(cyan("  │ ") + ln)
    if len(txt.splitlines()) > 120:
        print(dim(f"  … {len(txt.splitlines()) - 120} more lines"))


def _vault_save(vault_dir: pathlib.Path, run_id: str, mr: Dict[str, Any], summ: Dict[str, Any]) -> None:
    d = vault_dir / "benchmarks" / "bench-tc"
    d.mkdir(parents=True, exist_ok=True)
    idx = summ["indices"]
    note = [
        f"# bench-tc Run — {mr['model']} ({run_id})", "",
        f"bench-tc v{BENCH_TC_VERSION} · {datetime.datetime.now().isoformat(timespec='seconds')}", "",
        f"Composite {idx.get('composite')} · Intelligence {idx.get('intelligence')} · Agentic {idx.get('agentic')}",
        f"Coding {idx.get('coding')} · Multimodal {idx.get('multimodal')} · pass^k {idx.get('pass_pow_k')}",
        f"Scored {summ.get('scored_tasks')} / skipped {summ.get('skipped_tasks')}",
    ]
    p = d / f"{run_id}.md"
    p.write_text("\n".join(note) + "\n", encoding="utf-8")
    print(green(f"  ✓ vault: {p}"))


def _vault_find(vault_dir: pathlib.Path) -> None:
    if not vault_dir.exists():
        print(yellow(f"  vault directory does not exist: {vault_dir}"))
        return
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
                    print(f"  {green(str(f.relative_to(vault_dir)))}: {ln.strip()[:100]}")
                    break
    print(dim(f"  {hits} files match '{q}'"))


def main(base_url: str, out_dir: pathlib.Path, vault_dir: Optional[pathlib.Path]) -> int:
    print(_hero(base_url, vault_dir))
    print(dim("  επίλεξε 1–4, 'd' (doctor), 'help' ή 'quit'\n"))
    while True:
        cmd = _prompt("")
        low = cmd.lower()
        if low in ("q", "quit", "exit"):
            print(cyan("  bye."))
            return 0
        if low in ("clear", "cls"):
            os.system("clear" if os.name != "nt" else "cls")
            print(_hero(base_url, vault_dir))
            continue
        if low in ("help", "/help", "?", "h"):
            print(_box(_help_colored().splitlines(), SEA_PANEL))
            continue
        if low in ("1", "speed") or low.startswith("speed "):
            _act_speed(base_url, out_dir)
        elif low in ("2", "run") or low.startswith("run "):
            _act_run(base_url, out_dir, vault_dir)
        elif low in ("3", "compare") or low.startswith("compare "):
            _act_compare(out_dir)
        elif low in ("4", "results") or low.startswith("results "):
            _act_results(out_dir)
        elif low in ("r", "repair") or low.startswith("repair "):
            _act_repair(base_url, out_dir)
        elif low in ("d", "doctor") or low.startswith("doctor "):
            from bench_tc.core.doctor import cmd_doctor
            cmd_doctor(local_only=True, base_url=base_url)
        elif low.startswith("judge"):
            _act_judge(base_url, out_dir)
        elif low.startswith("calib"):
            _act_calibrate(base_url, out_dir)
        elif low.startswith("trend"):
            _act_trend(out_dir)
        elif low.startswith("graph"):
            from bench_tc import cli as tcbs_cli
            tcbs_cli.cmd_graph(out_dir, None)
        elif low.startswith("model"):
            from bench_tc import cli as tcbs_cli
            tcbs_cli.cmd_models(discover=True, base_url=base_url)
        elif low.startswith("inspect"):
            from bench_tc.inspector import cmd_inspect
            parts = cmd.split()
            tid = parts[1] if len(parts) > 1 else None
            cmd_inspect(out_dir, out_dir, task_id=tid)
        elif low.startswith("export"):
            cands = sorted(out_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not cands:
                print(yellow("  no results.json found yet — run first"))
            else:
                from bench_tc.reports.social_cards import cmd_export_social
                cmd_export_social(cands[0].parent)
        elif low.startswith("share"):
            cands = sorted(out_dir.rglob("results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not cands:
                print(yellow("  no results.json found yet — run first"))
            else:
                from bench_tc.reports.share_pack import cmd_share
                cmd_share(cands[0].parent)
        elif low.startswith("doc"):
            _act_docs()
        elif low.startswith("vault save"):
            if not vault_dir:
                print(yellow("  vault dir unset"))
                continue
            res = _latest_result(out_dir)
            if not res:
                print(yellow("  no results yet — run first"))
                continue
            from bench_tc import runner as w6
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
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "runs")
    ap.add_argument(
        "--vault-dir",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("BENCH_TC_VAULT_DIR") or os.environ.get("TCBS_VAULT_DIR") or str(pathlib.Path.home() / "vault")),
    )
    a = ap.parse_args()
    sys.exit(main(a.base_url, a.out_dir, a.vault_dir))
