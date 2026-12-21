"""
Head-to-Head Shootout (`bench-tc versus <modelA> <modelB>`, ID-23).

Runs two models on the exact same seed (or compares them from existing results.json),
computes Exact McNemar p-value, per-pillar Wins/Ties/Losses, top disagreements,
writes `versus.md`, and exports a 1600x900 Battle Card PNG + SVG!
"""
from __future__ import annotations

import datetime
import json
import pathlib
from typing import Any, Dict, List, Optional

from bench_tc import runner as w6
from bench_tc.core import engine as w1
from bench_tc.core.stats import paired_comparison
from bench_tc.reports.social_cards import render_versus_battle_card


def _find_model(doc: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    models = doc.get("models") or []
    for m in models:
        if m.get("model") == name:
            return m
    for m in models:
        if name.lower() in str(m.get("model", "")).lower():
            return m
    return None


def run_versus(
    model_a: str,
    model_b: str,
    *,
    profile: str = "quick",
    seed_raw: str = "42",
    base_url: str = w1.DEFAULT_OMLX_BASE_URL,
    out_dir: pathlib.Path,
    from_results: Optional[pathlib.Path] = None,
    theme: str = "dark",
    notify: Optional[str] = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_int, seed_lbl = w1.resolve_seed(seed_raw)

    if from_results is not None:
        p = pathlib.Path(from_results)
        if p.is_dir():
            p = p / "results.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        ma = _find_model(doc, model_a)
        mb = _find_model(doc, model_b)
        if not ma or not mb:
            raise ValueError(f"Could not find both '{model_a}' and '{model_b}' in {p}")
    else:
        rc = w6.run_master_suite(
            models=[model_a, model_b],
            pillars=list(w6.ALL_16_PILLARS),
            profile=profile,
            samples=1,
            seed=seed_int,
            temperature=0.0,
            base_url=base_url,
            backend_name="omlx",
            run_dir=out_dir,
            desktop_report=None,
            seed_label=seed_lbl,
        )
        if rc != 0:
            return rc
        doc = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        ma = _find_model(doc, model_a) or (doc.get("models") or [None])[0]
        mb = _find_model(doc, model_b) or (doc.get("models") or [None, None])[1]
        if not ma or not mb:
            raise RuntimeError("Versus run did not produce two model results.")

    cmp = paired_comparison(ma["model"], ma.get("tasks") or [], mb["model"], mb.get("tasks") or [])
    sa = float((ma.get("summary") or {}).get("indices", {}).get("composite") or 0.0)
    sb = float((mb.get("summary") or {}).get("indices", {}).get("composite") or 0.0)
    winner = ma["model"] if sa >= sb else mb["model"]

    ps_a = (ma.get("summary") or {}).get("pillar_scores") or {}
    ps_b = (mb.get("summary") or {}).get("pillar_scores") or {}
    wins_a = wins_b = ties = 0
    p_rows: List[str] = []
    for pid in w6.ALL_16_PILLARS:
        va, vb = ps_a.get(pid), ps_b.get(pid)
        if va is None or vb is None:
            continue
        if abs(va - vb) < 1e-6:
            ties += 1
            wtag = "TIE"
        elif va > vb:
            wins_a += 1
            wtag = ma["model"]
        else:
            wins_b += 1
            wtag = mb["model"]
        p_rows.append(f"| `{pid.upper()}` | {va:.2f} | {vb:.2f} | {va - vb:+.2f} | `{wtag}` |")

    tel_a = (ma.get("summary") or {}).get("telemetry") or {}
    tel_b = (mb.get("summary") or {}).get("telemetry") or {}
    tps_a = float(tel_a.get("decode_tps_p50") or 0.0)
    tps_b = float(tel_b.get("decode_tps_p50") or 0.0)
    cost_a = float(tel_a.get("total_cost_usd") or tel_a.get("estimated_cost_usd") or 0.0)
    cost_b = float(tel_b.get("total_cost_usd") or tel_b.get("estimated_cost_usd") or 0.0)
    vram_a = float(tel_a.get("peak_vram_gb") or 0.0)
    vram_b = float(tel_b.get("peak_vram_gb") or 0.0)
    spd_mult = f"{tps_a / tps_b:.2f}x" if (tps_a > 0 and tps_b > 0) else "N/A"
    cost_mult = f"{cost_a / cost_b:.2f}x" if (cost_a > 0 and cost_b > 0) else ("Local $0" if (cost_a == 0 and cost_b == 0) else "N/A")

    # Top Disagreement Tasks (A passed / B failed vs B passed / A failed)
    map_a = {t["task_id"]: t for t in (ma.get("tasks") or []) if t.get("pass_at_1") is not None}
    map_b = {t["task_id"]: t for t in (mb.get("tasks") or []) if t.get("pass_at_1") is not None}
    a_only: List[Dict[str, Any]] = []
    b_only: List[Dict[str, Any]] = []
    for tid in sorted(set(map_a) & set(map_b)):
        pa = float(map_a[tid]["pass_at_1"]) >= 1.0
        pb = float(map_b[tid]["pass_at_1"]) >= 1.0
        if pa and not pb:
            a_only.append({"task_id": tid, "pillar": map_a[tid].get("pillar", "?"), "fail_reason": map_b[tid].get("failure_reason", "wrong_answer")})
        elif pb and not pa:
            b_only.append({"task_id": tid, "pillar": map_b[tid].get("pillar", "?"), "fail_reason": map_a[tid].get("failure_reason", "wrong_answer")})

    md_lines = [
        f"# bench-tc Head-to-Head: `{ma['model']}` vs `{mb['model']}`",
        "",
        f"- **Winner:** **`{winner}`** (`{max(sa, sb):.2f}` vs `{min(sa, sb):.2f}`, delta `{abs(sa - sb):.2f}` pts)",
        f"- **Statistical Significance:** Exact McNemar `p={cmp['mcnemar_p']}` (**{'SIGNIFICANT (p < 0.05)' if cmp['significant_05'] else 'NOT SIGNIFICANT'}**) · 95% CI `{cmp['ci_95_pp']}`",
        f"- **Pillar Record:** `{ma['model']}` **{wins_a}W** · **{ties}T** · `{mb['model']}` **{wins_b}W**",
        f"- **Speed & Cost Multipliers (A / B):** Decode `{tps_a:.1f}` vs `{tps_b:.1f}` tok/s (`{spd_mult}`) · Cost `${cost_a:.4f}` vs `${cost_b:.4f}` (`{cost_mult}`) · Peak VRAM `{vram_a:.1f}G` vs `{vram_b:.1f}G`",
        f"- **Seed:** `{doc.get('seed_label') or seed_lbl}` · Generated `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        "",
        "| Pillar | Model A | Model B | A − B | Winner |",
        "| --- | ---: | ---: | ---: | --- |",
        *p_rows,
    ]
    if a_only or b_only:
        md_lines += ["", "## Top Disagreement Tasks"]
        if a_only:
            md_lines += [
                f"### `{ma['model']}` PASSED / `{mb['model']}` FAILED ({len(a_only)} tasks)",
                "| Task | Pillar | Model B Failure Reason |",
                "| --- | --- | --- |",
                *[f"| `{r['task_id']}` | `{str(r['pillar']).upper()}` | `{r['fail_reason']}` |" for r in a_only[:15]],
                "",
            ]
        if b_only:
            md_lines += [
                f"### `{mb['model']}` PASSED / `{ma['model']}` FAILED ({len(b_only)} tasks)",
                "| Task | Pillar | Model A Failure Reason |",
                "| --- | --- | --- |",
                *[f"| `{r['task_id']}` | `{str(r['pillar']).upper()}` | `{r['fail_reason']}` |" for r in b_only[:15]],
            ]
    (out_dir / "versus.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    cards = render_versus_battle_card(doc, ma, mb, out_dir / "battle_card", theme=theme, aspect="16x9", formats=("png", "svg"))
    print(f"[VERSUS] Winner: {winner} ({sa:.2f} vs {sb:.2f} | McNemar p={cmp['mcnemar_p']})")
    print(f"[VERSUS] Wrote {out_dir / 'versus.md'} & {[str(c) for c in cards]}")

    if notify:
        from bench_tc.automation.notify import send_notification
        send_notification(
            notify,
            f"bench-tc Versus: {winner} wins",
            f"{ma['model']} ({sa:.1f}) vs {mb['model']} ({sb:.1f}) · McNemar p={cmp['mcnemar_p']}",
            image_path=out_dir / "battle_card.png",
        )
    return 0
