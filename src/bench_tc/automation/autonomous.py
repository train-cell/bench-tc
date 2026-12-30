"""
Zero-Config Autonomous Runner (`bench-tc auto`, ID-20) & Guided Wizard (ID-25).

Hardened local-only security contract:
  - By default (`include_cloud=False`), strictly local-only! Even when cloud API
    keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) are set in
    the environment and zero local servers respond, NEVER silently falls back to
    paid cloud APIs! Cloud models are included ONLY when `--include-cloud` is
    explicitly passed.
  - Preserves each model's own discovered `base_url` and `backend` rather than
    forcing all models onto `chosen[0]["base_url"]`!
"""
from __future__ import annotations

import datetime
import pathlib
from typing import Any, Dict, List, Optional

from bench_tc import runner as w6
from bench_tc.core import engine as w1
from bench_tc.core.doctor import is_loopback_url
from bench_tc.core.planner import parse_duration_seconds


def build_auto_plan(
    *,
    extra_base_url: Optional[str] = None,
    budget: Optional[str] = None,
    preset: Optional[str] = None,
    seed_raw: str = "weekly",
    include_cloud: bool = False,
) -> Dict[str, Any]:
    """Discover available local + (explicitly opted-in) cloud models and assemble a run plan."""
    omlx_key = w1.load_omlx_api_key()
    extra = None
    if extra_base_url:
        if not include_cloud and not is_loopback_url(extra_base_url):
            raise ValueError(
                f"Refusing non-loopback endpoint '{extra_base_url}' without `--include-cloud`."
            )
        extra = [("custom", extra_base_url, omlx_key if ":8000" in extra_base_url else "")]

    live = w1.discover_live_models(extra_endpoints=extra, omlx_api_key=omlx_key)

    selected: List[Dict[str, Any]] = []
    seen = set()
    for it in live:
        if it["id"] not in seen:
            seen.add(it["id"])
            selected.append(it)

    # STRICT SECURITY INVARIANT: NEVER auto-include cloud models unless `include_cloud=True`!
    if include_cloud:
        for mid, backend in w1.all_models_with_backends():
            if not backend.startswith("frontier_"):
                continue
            if w1.model_missing_api_key_env(mid) is None and mid not in seen:
                base, _, _ = w1.resolve_model_endpoint(mid)
                seen.add(mid)
                selected.append({
                    "id": mid,
                    "backend": backend,
                    "base_url": base,
                    "max_context": 128000,
                    "live": True,
                })

    budget_s = parse_duration_seconds(budget) if budget else None
    seed_int, seed_lbl = w1.resolve_seed(seed_raw)
    language = "all"
    if preset:
        ps = w1.resolve_preset(preset)
        pillars = list(ps["pillars"])
        profile = str(ps.get("profile") or "screen")
        language = str(ps.get("language") or "all")
    else:
        pillars = list(w6.ALL_16_PILLARS)
        profile = "quick" if (budget_s and budget_s <= 900) else "screen"

    return {
        "local_only": not include_cloud,
        "selected_models": selected,
        "pillars": pillars,
        "profile": profile,
        "language": language,
        "seed": seed_int,
        "seed_label": seed_lbl,
        "budget_seconds": budget_s,
    }


def cmd_auto(
    *,
    base_url: Optional[str] = None,
    budget: Optional[str] = None,
    preset: Optional[str] = None,
    seed_raw: str = "weekly",
    max_models: int = 3,
    include_cloud: bool = False,
    export_social: bool = True,
    notify: Optional[str] = None,
    out_dir: Optional[pathlib.Path] = None,
    dry_run: bool = False,
) -> int:
    plan = build_auto_plan(
        extra_base_url=base_url,
        budget=budget,
        preset=preset,
        seed_raw=seed_raw,
        include_cloud=include_cloud,
    )
    if not plan["selected_models"]:
        print(
            "[AUTO] No live local models discovered (local-only mode; zero cloud calls made). "
            "Start a local server (oMLX/Ollama/LM Studio/vLLM) or pass `--include-cloud` explicitly."
        )
        return 2

    chosen = plan["selected_models"][: max(1, int(max_models))]
    model_ids = [m["id"] for m in chosen]
    # Preserve per-model endpoint/backend mapping so multi-server discoveries never cross-wire!
    endpoint_map = {m["id"]: (m["base_url"], m.get("backend", "omlx")) for m in chosen}
    run_id = f"auto-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = (out_dir or (w1.ROOT_DIR / "runs")) / run_id

    print(
        f"[AUTO] Discovered {len(plan['selected_models'])} model(s) (local_only={plan['local_only']}); "
        f"running {model_ids} | profile={plan['profile']} | seed={plan['seed_label']}"
    )
    rc = w6.run_master_suite(
        models=model_ids,
        pillars=plan["pillars"],
        profile=plan["profile"],
        samples=1,
        seed=plan["seed"],
        temperature=0.0,
        base_url=base_url or chosen[0]["base_url"],
        backend_name=chosen[0].get("backend", "omlx"),
        run_dir=run_dir,
        desktop_report=None,
        dry_run=dry_run,
        tool_mode="auto",
        seed_label=plan["seed_label"],
        budget_seconds=plan["budget_seconds"],
        language=plan["language"],
        endpoint_overrides=endpoint_map,
    )
    if rc == 0 and not dry_run and (run_dir / "results.json").exists():
        img_p: Optional[pathlib.Path] = None
        if export_social:
            from bench_tc.reports.social_cards import export_social_pack
            export_social_pack(run_dir, run_dir / "social", theme="dark", formats=("png", "svg"))
            img_p = run_dir / "social" / "card_1_overview_radar.png"
        if notify:
            from bench_tc.automation.notify import send_notification
            send_notification(
                notify,
                f"bench-tc auto complete ({run_id})",
                f"Evaluated: {', '.join(model_ids)}",
                image_path=img_p,
                run_id=run_id,
            )
    return rc


def cmd_wizard() -> int:
    """3-step interactive setup wizard (ID-25) printing a ready-to-run command."""
    presets = w1.list_presets()
    print("\n  bench-tc Guided Setup Wizard\n")
    print("  Available presets:")
    for name, spec in sorted(presets.items()):
        print(f"    - {name:<16} {spec.get('description', '')}")
    try:
        preset = input("\n  Choose preset [coding/agentic/reasoning/long-context/greek/local-assistant] (local-assistant): ").strip() or "local-assistant"
        budget = input("  Time budget (e.g. 5m, 20m, blank=full): ").strip()
        social = input("  Export X/Twitter PNG+SVG graphs automatically? [Y/n]: ").strip().lower() != "n"
    except (EOFError, KeyboardInterrupt):
        return 0
    cmd = f"bench-tc auto --preset {preset}" + (f" --budget {budget}" if budget else "") + (" --export-social" if social else "")
    print(f"\n  Recommended command:\n    {cmd}\n")
    return 0
