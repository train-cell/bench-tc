"""
Head-to-Head Shootout (`bench-tc versus <modelA> <modelB>`, ID-23, v2).

Built on the unified `bench_tc.core.comparison.compare_models()` engine:
  - Identical verdict in CLI, Markdown, Social Cards v2, and Notification.
  - NEVER declares a false WINNER on statistical tie, zero-straddling CI,
    practical equivalence, protocol incompatibility, or incomplete evaluation!
  - Direction is explicitly `B - A` (or labeled clearly with model names).
"""
from __future__ import annotations

import datetime
import json
import pathlib
from typing import Any, Dict, List, Optional

from bench_tc import runner as w6
from bench_tc.core import engine as w1
from bench_tc.core.comparison import compare_models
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
    delta_threshold: float = 1.0,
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

    run_meta = {
        "protocol_version": doc.get("protocol_version") or doc.get("version"),
        "seed": doc.get("seed"),
        "grader_version": doc.get("grader_version"),
    }
    cmp = compare_models(
        ma,
        mb,
        run_meta_a=run_meta,
        run_meta_b=run_meta,
        delta_threshold=delta_threshold,
        resamples=20000,
        seed=42,
    )

    wins_a = wins_b = ties = 0
    p_rows: List[str] = []
    for pid in w6.ALL_16_PILLARS:
        pd = cmp.pillar_deltas.get(pid)
        if not pd:
            continue
        va, vb, d_ba = pd["a"], pd["b"], pd["delta"]
        if abs(d_ba) < 1e-6:
            ties += 1
            wtag = "TIE"
        elif d_ba > 0:
            wins_b += 1
            wtag = mb["model"]
        else:
            wins_a += 1
            wtag = ma["model"]
        p_rows.append(f"| `{pid.upper()}` | {va:.2f} | {vb:.2f} | {d_ba:+.2f} | {pd['n_pairs']} | `{wtag}` |")

    tel_a = (ma.get("summary") or {}).get("telemetry") or {}
    tel_b = (mb.get("summary") or {}).get("telemetry") or {}
    tps_a = tel_a.get("decode_tps_p50")
    tps_b = tel_b.get("decode_tps_p50")
    raw_ca = tel_a.get("total_cost_usd") if tel_a.get("total_cost_usd") is not None else tel_a.get("estimated_cost_usd")
    raw_cb = tel_b.get("total_cost_usd") if tel_b.get("total_cost_usd") is not None else tel_b.get("estimated_cost_usd")
    cost_a = float(raw_ca) if isinstance(raw_ca, (int, float)) else 0.0
    cost_b = float(raw_cb) if isinstance(raw_cb, (int, float)) else 0.0
    vram_a = float(tel_a.get("peak_vram_gb") or 0.0)
    vram_b = float(tel_b.get("peak_vram_gb") or 0.0)
    cost_mult = f"{cost_b / cost_a:.2f}x" if (cost_a > 0 and cost_b > 0) else ("Local $0" if (cost_a == 0 and cost_b == 0) else "N/A")

    sa_s = f"{cmp.score_a:.2f}" if cmp.score_a is not None else "N/A"
    sb_s = f"{cmp.score_b:.2f}" if cmp.score_b is not None else "N/A"
    d_s = f"{cmp.delta:+.2f} pts" if cmp.delta is not None else "N/A"
    ci_s = f"[{cmp.ci_95[0]:+.2f}, {cmp.ci_95[1]:+.2f}]" if cmp.ci_95 is not None else "N/A"
    mc = cmp.mcnemar
    mc_s = f"{mc['method']} `p={mc['p_value']}`" if mc.get("applicable") else "N/A (non-binary or empty)"
    seeds_str = " · ".join(str(s) for s in cmp.coverage.get("seeds") or [doc.get("seed") or seed_int])

    a_wins = cmp.disagreements["a_wins"]
    b_wins = cmp.disagreements["b_wins"]

    speed_mult = f"{tps_a / tps_b:.2f}x" if (tps_a and tps_b and tps_b > 0) else "N/A"
    md_lines = [
        f"# bench-tc Head-to-Head (`B − A`): `{mb['model']}` vs `{ma['model']}`",
        "",
        f"- **Decision:** **{cmp.verdict_en}** (`{cmp.verdict_code.value}`) — {cmp.reason_en}",
        f"- **Composite (`B − A`):** `{mb['model']}` **{sb_s}** vs `{ma['model']}` **{sa_s}** · Δ=`{d_s}` · Paired Stratified 95% CI `{ci_s}` (threshold ±{cmp.delta_threshold:.1f} pts)",
        f"- **Simple Accuracy ({cmp.coverage['common_tasks']} shared tasks):** `{cmp.simple_accuracy_b}%` vs `{cmp.simple_accuracy_a}%` (Δ `{cmp.simple_accuracy_delta_pp:+.2f} pp` if available) · McNemar {mc_s}",
        f"- **Coverage:** `{cmp.coverage['base_tasks']}` base tasks × `{cmp.coverage['n_seeds']}` seed(s) (`{seeds_str}`) = `{cmp.coverage['weighted_rows']}` weighted pairs across `{cmp.coverage['pillars_weighted_count']}` pillars"
        + (f" · `{cmp.coverage['p17_excluded_rows']}` P17 rows outside Composite" if cmp.coverage.get("p17_excluded_rows") else ""),
        f"- **Pillar Record:** `{ma['model']}` **{wins_a}W** · **{ties}T** · `{mb['model']}` **{wins_b}W**",
        f"- **Generated:** `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## Speed & Cost Multipliers (Observational Telemetry)",
        f"- **Decode Speed p50:** `{ma['model']}` `{tps_a if tps_a is not None else 'N/A'}` vs `{mb['model']}` `{tps_b if tps_b is not None else 'N/A'}` tok/s (`A/B = {speed_mult}`; use `bench-tc speed` for controlled latency benchmarks)",
        f"- **Estimated Cost:** `${cost_a:.4f}` vs `${cost_b:.4f}` (`B/A = {cost_mult}`) · **Peak VRAM:** `{vram_a:.1f}G` vs `{vram_b:.1f}G`",
        "",
        "| Pillar | Model A | Model B | B − A | Pairs | Leader |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        *p_rows,
    ]
    if a_wins or b_wins:
        md_lines += ["", "## Top Disagreement Tasks"]
        if b_wins:
            md_lines += [
                f"### `{mb['model']}` PASSED / `{ma['model']}` FAILED ({len(b_wins)} tasks)",
                "| Task | Pillar | Model A Failure Reason |",
                "| --- | --- | --- |",
                *[f"| `{r['task_id']}` | `{str(r['pillar']).upper()}` | `{r['reason_a']}` |" for r in b_wins[:15]],
                "",
            ]
        if a_wins:
            md_lines += [
                f"### `{ma['model']}` PASSED / `{mb['model']}` FAILED ({len(a_wins)} tasks)",
                "| Task | Pillar | Model B Failure Reason |",
                "| --- | --- | --- |",
                *[f"| `{r['task_id']}` | `{str(r['pillar']).upper()}` | `{r['reason_b']}` |" for r in a_wins[:15]],
            ]

    (out_dir / "versus.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(cmp.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    cards = render_versus_battle_card(doc, ma, mb, out_dir / "battle_card", theme=theme, aspect="16x9", formats=("png", "svg"))
    print(f"[VERSUS] {cmp.verdict_en} ({cmp.verdict_code.value}) | {ma['model']} ({sa_s}) vs {mb['model']} ({sb_s}) | B-A={d_s} CI95={ci_s}")
    print(f"[VERSUS] Wrote {out_dir / 'versus.md'}, comparison.json & {[str(c) for c in cards]}")

    if notify:
        from bench_tc.automation.notify import send_notification
        send_notification(
            notify,
            f"bench-tc Versus: {cmp.verdict_en}",
            f"{mb['model']} ({sb_s}) vs {ma['model']} ({sa_s}) · Δ={d_s} · 95% CI {ci_s}",
            image_path=out_dir / "battle_card.png",
        )
    return 0
