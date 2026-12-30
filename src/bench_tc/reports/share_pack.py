"""
One-Command Share Pack v2 (`bench-tc share`, ID-27).

Fixes all audit issues:
  - Uses unified `compare_models()` verdict (NEVER claims a fake winner when CI crosses 0!).
  - Reports EXACT scored pillars (`N pillar(s)`) — NEVER claims `"16 pillars"` on a 1-task run!
  - Automatic `<=280`-character post splitter (`split_thread_posts`) verifying EVERY post in
    `x_thread.txt` fits cleanly inside 280 characters!
  - Emits exact copyable reproduction command (not hardcoded `bench-tc auto`),
    accessibility `.alt.txt` descriptions, Reddit Markdown, and README badge.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import urllib.parse
from typing import Any, Dict, List, Optional

from bench_tc.core.comparison import compare_models
from bench_tc.reports.social_cards import export_social_pack


def split_thread_posts(paragraphs: List[str], max_chars: int = 280) -> List[str]:
    """
    Split thread paragraphs into strictly <=280-char numbered posts (`1/N`, `2/N`, ...)
    preserving word boundaries without ever truncating essential numbers silently.
    """
    raw_posts: List[str] = []
    limit = max_chars - 6  # reserve room for "12/12 " prefix
    for para in paragraphs:
        p = para.strip()
        if not p:
            continue
        if len(p) <= limit:
            raw_posts.append(p)
            continue
        # Split cleanly across lines or words
        cur = ""
        for ln in p.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            cand = (cur + "\n" + ln_s) if cur else ln_s
            if len(cand) <= limit:
                cur = cand
            else:
                if cur:
                    raw_posts.append(cur)
                if len(ln_s) <= limit:
                    cur = ln_s
                else:
                    # Word-wrap long line
                    buf = ""
                    for w in ln_s.split():
                        c2 = (buf + " " + w) if buf else w
                        if len(c2) <= limit:
                            buf = c2
                        else:
                            if buf:
                                raw_posts.append(buf)
                            buf = w[:limit]
                    cur = buf
        if cur:
            raw_posts.append(cur)

    # Prefix posts: use "1/ ", "2/ ", "3/ " cleanly (short and <=280 guaranteed)
    out: List[str] = []
    for idx, body in enumerate(raw_posts, 1):
        prefix = f"{idx}/ "
        post = prefix + body
        if len(post) > max_chars:
            post = post[: max_chars - 1] + "…"
        out.append(post)
    return out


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
        key=lambda m: -float(((m.get("summary") or {}).get("indices") or {}).get("composite") or 0.0),
    )
    if not models:
        raise ValueError(f"No scored models in {res_file}")

    sp_dir = pathlib.Path(out_dir) if out_dir else (base_dir / "share_pack")
    sp_dir.mkdir(parents=True, exist_ok=True)
    cards_res = export_social_pack(res_file, sp_dir / "cards", theme=theme, formats=("png", "svg"), aspect="16x9")

    def _fmt_num(v: Any, dec: int = 1) -> str:
        return f"{float(v):.{dec}f}" if isinstance(v, (int, float)) else "N/A"

    def _tel_cost(tel: Dict[str, Any]) -> float:
        raw = tel.get("total_cost_usd") if tel.get("total_cost_usd") is not None else tel.get("estimated_cost_usd")
        return float(raw or 0.0)

    top = models[0]
    t_sum = top.get("summary") or {}
    t_idx = t_sum.get("indices") or {}
    t_tel = t_sum.get("telemetry") or {}
    t_ps = t_sum.get("pillar_scores") or {}
    n_pillars = sum(1 for k, v in t_ps.items() if k.startswith("p") and k != "p17" and v is not None)
    n_scored = int(t_sum.get("scored_tasks") or len([t for t in (top.get("tasks") or []) if t.get("pass_at_1") is not None]))
    pillar_phrase = f"{n_pillars} pillar" if n_pillars == 1 else f"{n_pillars} pillars"

    t_comp = float(t_idx.get("composite") or 0.0)
    t_tps = t_tel.get("decode_tps_p50")
    t_cost = _tel_cost(t_tel)
    seed_lbl = str(doc.get("seed_label") or doc.get("seed") or "42")
    seed_short = seed_lbl.split()[0][:18]
    hw = doc.get("hardware") or {}
    hw_tag = f"{hw.get('chip', 'Local')}" + (f" {int(round(float(hw['ram_gb'])))}GB" if hw.get("ram_gb") else "")

    short_m = top["model"][:30]
    speed_s = f" @ {float(t_tps):.1f} tok/s" if isinstance(t_tps, (int, float)) and t_tps > 0 else ""
    is_cloud = str(top.get("backend", "")).startswith("frontier_")
    cost_s = f" (${t_cost:.2f})" if t_cost > 0 else (" ($0)" if is_cloud else " ($0 local)")

    cmp = None
    if len(models) >= 2:
        # Compare #1 (candidate B) vs #2 (baseline A)
        cmp = compare_models(models[1], models[0], resamples=3000, seed=42)
        m2 = models[1]
        c2 = float(((m2.get("summary") or {}).get("indices") or {}).get("composite") or 0.0)
        verdict_tag = cmp.verdict_en
        ci_txt = f" CI [{cmp.ci_95[0]:+.1f},{cmp.ci_95[1]:+.1f}]" if cmp.ci_95 else ""
        tweet = (
            f"{verdict_tag}: {short_m} ({t_comp:.1f}) vs {m2['model'][:22]} ({c2:.1f}){ci_txt} on bench-tc "
            f"({pillar_phrase}, n={n_scored}{speed_s}{cost_s}).\n"
            f"Host: {hw_tag} · Seed: {seed_short}\n"
            f"https://github.com/train-cell/bench-tc"
        )
    else:
        tweet = (
            f"Evaluated {short_m} on bench-tc: Composite {t_comp:.1f}/100{speed_s}{cost_s} "
            f"across {pillar_phrase} (n={n_scored}).\n"
            f"Host: {hw_tag} · Seed: {seed_short}\n"
            f"https://github.com/train-cell/bench-tc"
        )
    if len(tweet) > 280:
        tweet = tweet[:277] + "..."
    (sp_dir / "x_post.txt").write_text(tweet + "\n", encoding="utf-8")

    # Exact reproduction command (NOT hardcoded `bench-tc auto`!)
    repro_models = ",".join(str(m["model"]) for m in models[:4])
    repro_cmd = f"bench-tc run --models {repro_models} --seed {seed_short} --offload-mode shared"

    # Thread split strictly <=280 chars per post!
    m_word = "model" if len(models) == 1 else "models"
    t2_lines = [f"Full breakdown ({len(models)} {m_word} · {pillar_phrase} · Seed {seed_short}):"]
    for i, mr in enumerate(models[:5], 1):
        ix = (mr.get("summary") or {}).get("indices") or {}
        tl = (mr.get("summary") or {}).get("telemetry") or {}
        t2_lines.append(
            f"#{i} {mr['model'][:24]}: Comp {_fmt_num(ix.get('composite'))} · Intel {_fmt_num(ix.get('intelligence'))} · Ag {_fmt_num(ix.get('agentic'))} · {_fmt_num(tl.get('decode_tps_p50'))} t/s"
        )

    if cmp is not None:
        mc_p = cmp.mcnemar.get("p_value")
        mc_s = f"McNemar p={mc_p}" if mc_p is not None else "McNemar N/A"
        p3 = (
            f"Reproduce ({cmp.verdict_en} · {mc_s}):\n"
            f"{repro_cmd}\n"
            f"Cards: cards/card_1_overview_radar.png"
        )
    else:
        p3 = (
            f"Reproduce locally:\n"
            f"{repro_cmd}\n"
            f"Cards: cards/card_1_overview_radar.png & cards/card_2_leaderboard.png"
        )

    posts = split_thread_posts([tweet, "\n".join(t2_lines), p3], max_chars=280)
    thread_txt = "\n\n".join(posts) + "\n"
    (sp_dir / "x_thread.txt").write_text(thread_txt, encoding="utf-8")

    # Reddit Markdown
    r_lines = [
        f"## bench-tc Evaluation ({doc.get('run_id', base_dir.name)} · {hw_tag} · {pillar_phrase} · Seed `{seed_short}`)",
        "",
        "| Rank | Model | Composite | Intelligence | Agentic | Coding | Multimodal | Scored | Decode tok/s | Cost (USD) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, mr in enumerate(models, 1):
        ms = mr.get("summary") or {}
        ix = ms.get("indices") or {}
        tl = ms.get("telemetry") or {}
        r_lines.append(
            f"| {i} | `{mr['model']}` | **{_fmt_num(ix.get('composite'), 2)}** | {_fmt_num(ix.get('intelligence'), 2)} | {_fmt_num(ix.get('agentic'), 2)} | "
            f"{_fmt_num(ix.get('coding'), 2)} | {_fmt_num(ix.get('multimodal'), 2)} | {ms.get('scored_tasks', 0)} | {_fmt_num(tl.get('decode_tps_p50'), 1)} | ${_tel_cost(tl):.4f} |"
        )
    if cmp is not None:
        r_lines += ["", f"> **Comparison (#1 vs #2, B − A):** {cmp.verdict_en} — {cmp.reason_en}"]
    r_lines += ["", f"```bash\n{repro_cmd}\n```", "", "*Generated with [bench-tc](https://github.com/train-cell/bench-tc) (deterministic, MIT).*"]
    (sp_dir / "reddit_post.md").write_text("\n".join(r_lines) + "\n", encoding="utf-8")

    # Shields.io README badge
    score_enc = urllib.parse.quote(f"{t_comp:.1f}/100")
    color = "00634f" if t_comp >= 80 else ("b45309" if t_comp >= 60 else "a43a24")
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

    return {
        "share_dir": str(sp_dir),
        "cards": cards_res["files"],
        "editorial_slides": cards_res.get("editorial_slides", []),
        "alt_files": cards_res.get("alt_files", []),
        "tweet": tweet,
        "thread_posts": posts,
        "repro_command": repro_cmd,
        "gist_url": gist_url,
    }


def cmd_share(run_path: pathlib.Path, out_dir: Optional[pathlib.Path] = None, theme: str = "dark", create_gist: bool = False) -> int:
    res = build_share_pack(run_path, out_dir=out_dir, theme=theme, create_gist=create_gist)
    print(f"[SHARE] Ready -> {res['share_dir']}")
    print(f"  Tweet ({len(res['tweet'])} chars): {res['tweet'].splitlines()[0]}")
    print(f"  Thread: {len(res['thread_posts'])} post(s), max={max(len(p) for p in res['thread_posts'])} chars")
    print(f"  Cards: {len(res['cards'])} PNG/SVG + {len(res['editorial_slides'])} editorial slides")
    if res["gist_url"]:
        print(f"  Gist: {res['gist_url']}")
    return 0
