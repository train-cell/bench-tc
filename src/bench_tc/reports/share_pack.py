"""
One-Command Share Pack (`bench-tc share`, ID-27).

Generates a turnkey social & community sharing folder (`<run>/share_pack/`):
  - `x_post.txt`       : <=280-char punchy data-driven tweet
  - `x_thread.txt`     : 3-tweet technical thread with radar, speed/cost & McNemar verdict
  - `reddit_post.md`   : r/LocalLLaMA / r/MachineLearning formatted Markdown table
  - `readme_badge.md`  : shields.io Markdown badge for model cards & READMEs
  - `cards/*.png|svg`  : retina 1600x900 social cards from `export_social_pack`
  - Optional `--gist`  : creates a public GitHub Gist via `gh gist create`
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import urllib.parse
from typing import Any, Dict, Optional

from bench_tc.core.stats import paired_comparison
from bench_tc.reports.social_cards import export_social_pack


def build_share_pack(
    run_path: pathlib.Path,
    *,
    out_dir: Optional[pathlib.Path] = None,
    theme: str = "dark",
    create_gist: bool = False,
) -> Dict[str, Any]:
    p = pathlib.Path(run_path)
    res_file = p / "results.json" if p.is_dir() else p
    base_dir = p if p.is_dir() else p.parent
    doc = json.loads(res_file.read_text(encoding="utf-8"))
    models = sorted(
        list(doc.get("models") or []),
        key=lambda m: -float((m.get("summary") or {}).get("indices", {}).get("composite") or 0.0),
    )
    if not models:
        raise ValueError(f"No scored models in {res_file}")

    sp_dir = pathlib.Path(out_dir) if out_dir else (base_dir / "share_pack")
    sp_dir.mkdir(parents=True, exist_ok=True)
    cards_res = export_social_pack(res_file, sp_dir / "cards", theme=theme, formats=("png", "svg"), aspect="16x9")

    def _fmt_num(v: Any, dec: int = 1) -> str:
        return f"{float(v):.{dec}f}" if isinstance(v, (int, float)) else "—"

    def _tel_cost(tel: Dict[str, Any]) -> float:
        raw = tel.get("total_cost_usd") if tel.get("total_cost_usd") is not None else tel.get("estimated_cost_usd")
        return float(raw or 0.0)

    top = models[0]
    t_idx = (top.get("summary") or {}).get("indices") or {}
    t_tel = (top.get("summary") or {}).get("telemetry") or {}
    t_comp = float(t_idx.get("composite") or 0.0)
    t_tps = t_tel.get("decode_tps_p50")
    t_cost = _tel_cost(t_tel)
    seed_lbl = str(doc.get("seed_label") or doc.get("seed") or "42")
    seed_short = seed_lbl.split()[0][:18]
    hw = doc.get("hardware") or {}
    hw_tag = f"{hw.get('chip', 'Local')}" + (f" {int(round(float(hw['ram_gb'])))}GB" if hw.get("ram_gb") else "")

    # 1. Tweet <= 280 chars
    short_m = top["model"][:34]
    speed_s = f" @ {float(t_tps):.1f} tok/s" if isinstance(t_tps, (int, float)) and t_tps > 0 else ""
    is_cloud = str(top.get("backend", "")).startswith("frontier_")
    cost_s = f" (${t_cost:.2f})" if t_cost > 0 else (" ($0)" if is_cloud else " ($0 local)")
    if len(models) >= 2:
        m2 = models[1]
        c2 = float((m2.get("summary") or {}).get("indices", {}).get("composite") or 0.0)
        tweet = (
            f"Benchmarked {short_m} ({t_comp:.1f}) vs {m2['model'][:26]} ({c2:.1f}) on bench-tc "
            f"(16 pillars · deterministic{speed_s}{cost_s}).\n"
            f"Hardware: {hw_tag} · Seed: {seed_short}\n"
            f"https://github.com/train-cell/bench-tc"
        )
    else:
        tweet = (
            f"Evaluated {short_m} on bench-tc: Composite {t_comp:.1f}/100{speed_s}{cost_s} "
            f"across 16 deterministic pillars.\n"
            f"Hardware: {hw_tag} · Seed: {seed_short}\n"
            f"https://github.com/train-cell/bench-tc"
        )
    if len(tweet) > 280:
        tweet = tweet[:277] + "..."
    (sp_dir / "x_post.txt").write_text(tweet + "\n", encoding="utf-8")

    # 2. 3-tweet thread
    m_word = "model" if len(models) == 1 else "models"
    t2_lines = [f"2/ Full breakdown ({len(models)} {m_word} · Seed {seed_short}):"]
    for i, mr in enumerate(models[:5], 1):
        ix = (mr.get("summary") or {}).get("indices") or {}
        tl = (mr.get("summary") or {}).get("telemetry") or {}
        t2_lines.append(
            f"#{i} {mr['model'][:28]}: Comp {_fmt_num(ix.get('composite'))} · Intel {_fmt_num(ix.get('intelligence'))} · Agentic {_fmt_num(ix.get('agentic'))} · {_fmt_num(tl.get('decode_tps_p50'))} t/s"
        )
    t3_parts = []
    if len(models) >= 2:
        cmp = paired_comparison(models[0]["model"], models[0].get("tasks") or [], models[1]["model"], models[1].get("tasks") or [])
        t3_parts.append(f"Pairwise Exact McNemar (#1 vs #2): p={cmp['mcnemar_p']} ({'significant' if cmp['significant_05'] else 'not significant'}).")
    t3_parts += [
        "Reproduce locally in 1 command:",
        "uv tool install git+https://github.com/train-cell/bench-tc && bench-tc auto",
        "Attach: cards/card_1_overview_radar.png & cards/card_3_pareto.png",
    ]
    t3 = "3/ " + "\n".join(t3_parts)
    thread_txt = f"1/ {tweet}\n\n" + "\n".join(t2_lines) + f"\n\n{t3}\n"
    (sp_dir / "x_thread.txt").write_text(thread_txt, encoding="utf-8")

    # 3. Reddit Markdown
    r_lines = [
        f"## bench-tc Evaluation ({doc.get('run_id', base_dir.name)} · {hw_tag} · Seed `{seed_short}`)",
        "",
        "| Rank | Model | Composite | Intelligence | Agentic | Coding | Multimodal | Decode tok/s | Cost (USD) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, mr in enumerate(models, 1):
        ix = (mr.get("summary") or {}).get("indices") or {}
        tl = (mr.get("summary") or {}).get("telemetry") or {}
        r_lines.append(
            f"| {i} | `{mr['model']}` | **{_fmt_num(ix.get('composite'), 2)}** | {_fmt_num(ix.get('intelligence'), 2)} | {_fmt_num(ix.get('agentic'), 2)} | "
            f"{_fmt_num(ix.get('coding'), 2)} | {_fmt_num(ix.get('multimodal'), 2)} | {_fmt_num(tl.get('decode_tps_p50'), 1)} | ${_tel_cost(tl):.4f} |"
        )
    r_lines += ["", "*Generated with [bench-tc](https://github.com/train-cell/bench-tc) (100% deterministic, MIT).*"]
    (sp_dir / "reddit_post.md").write_text("\n".join(r_lines) + "\n", encoding="utf-8")

    # 4. Shields.io README badge
    score_enc = urllib.parse.quote(f"{t_comp:.1f}/100")
    color = "16a34a" if t_comp >= 80 else ("eab308" if t_comp >= 60 else "ef4444")
    badge_md = f"[![bench-tc](https://img.shields.io/badge/bench--tc-{score_enc}-{color}?style=flat-square)](https://github.com/train-cell/bench-tc)\n"
    (sp_dir / "readme_badge.md").write_text(badge_md, encoding="utf-8")

    gist_url: Optional[str] = None
    if create_gist and shutil.which("gh"):
        r = subprocess.run(
            ["gh", "gist", "create", "--public", str(sp_dir / "reddit_post.md"), str(sp_dir / "x_thread.txt")],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0:
            gist_url = r.stdout.strip()

    return {"share_dir": str(sp_dir), "cards": cards_res["files"], "tweet": tweet, "gist_url": gist_url}


def cmd_share(run_path: pathlib.Path, out_dir: Optional[pathlib.Path] = None, theme: str = "dark", create_gist: bool = False) -> int:
    res = build_share_pack(run_path, out_dir=out_dir, theme=theme, create_gist=create_gist)
    print(f"[SHARE] Ready -> {res['share_dir']}")
    print(f"  Tweet ({len(res['tweet'])} chars): {res['tweet'].splitlines()[0]}")
    print(f"  Cards: {len(res['cards'])} PNG/SVG files in {res['share_dir']}/cards")
    if res["gist_url"]:
        print(f"  Gist: {res['gist_url']}")
    return 0
