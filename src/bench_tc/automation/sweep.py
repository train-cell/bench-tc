"""
Overnight Hands-Off Sweep & Model Watcher (`bench-tc sweep` / `bench-tc watch`, ID-21).

- `run_overnight_sweep`: processes a queue of local/cloud models sequentially with
  VRAM offload, per-model error isolation (one failure never aborts the sweep),
  thermal throttling cooldown check, and optional social card export + notification.
- `watch_for_new_models`: polls a local weights directory or inference `/v1/models`
  endpoint and detects newly arrived checkpoints/models for automated eval + diff.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import time
from typing import Any, Dict, List, Optional

from bench_tc import runner as w6
from bench_tc.core import engine as w1


def watch_for_new_models(
    *,
    weights_dir: Optional[pathlib.Path] = None,
    base_url: Optional[str] = None,
    state_file: pathlib.Path,
) -> List[str]:
    """Return newly discovered checkpoint/model identifiers not yet recorded in state_file."""
    seen: set[str] = set()
    if state_file.exists():
        try:
            seen = set(json.loads(state_file.read_text(encoding="utf-8")).get("seen") or [])
        except Exception:
            seen = set()

    current: List[str] = []
    if weights_dir and pathlib.Path(weights_dir).is_dir():
        for p in sorted(pathlib.Path(weights_dir).iterdir()):
            if p.name.startswith("."):
                continue
            if p.is_dir() or p.suffix.lower() in (".safetensors", ".gguf", ".bin", ".npz", ".mlx"):
                current.append(p.name)
    if base_url:
        live = w1.discover_live_models(
            extra_endpoints=[("watch", base_url, w1.load_omlx_api_key() if ":8000" in base_url else "")],
            omlx_api_key=w1.load_omlx_api_key(),
        )
        for it in live:
            current.append(it["id"])

    new_items = [x for x in dict.fromkeys(current) if x not in seen]
    seen.update(new_items)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({"updated_at": datetime.datetime.now().isoformat(timespec="seconds"), "seen": sorted(seen)}, indent=2), encoding="utf-8")
    return new_items


def cmd_sweep(
    *,
    models_file: Optional[pathlib.Path] = None,
    all_live: bool = False,
    profile: str = "standard",
    seed_raw: str = "42",
    base_url: str = w1.DEFAULT_OMLX_BASE_URL,
    cooldown_s: float = 0.0,
    out_dir: Optional[pathlib.Path] = None,
    export_social: bool = False,
    notify: Optional[str] = None,
    dry_run: bool = False,
) -> int:
    queue: List[str] = []
    if models_file and pathlib.Path(models_file).exists():
        queue += [ln.strip() for ln in pathlib.Path(models_file).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if all_live or not queue:
        live = w1.discover_live_models(omlx_api_key=w1.load_omlx_api_key())
        for it in live:
            if it["id"] not in queue:
                queue.append(it["id"])
    if not queue:
        queue = list(w1.DEFAULT_MODELS_ORDERED)

    seed_int, seed_lbl = w1.resolve_seed(seed_raw)
    sweep_id = f"sweep-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    sweep_dir = (out_dir or (w1.ROOT_DIR / "runs")) / sweep_id
    print(f"[SWEEP] {len(queue)} model(s) queued | profile={profile} | seed={seed_lbl} | cooldown={cooldown_s}s")
    if dry_run:
        for i, m in enumerate(queue, 1):
            print(f"  {i:02d}. {m}")
        return 0

    sweep_dir.mkdir(parents=True, exist_ok=True)
    combined_models: List[Dict[str, Any]] = []
    failures: List[str] = []
    for idx, mid in enumerate(queue, 1):
        print(f"\n[SWEEP {idx}/{len(queue)}] Running {mid}...", flush=True)
        try:
            m_dir = sweep_dir / f"m{idx:02d}"
            rc = w6.run_master_suite(
                models=[mid],
                pillars=list(w6.ALL_16_PILLARS),
                profile=profile,
                samples=1,
                seed=seed_int,
                temperature=0.0,
                base_url=base_url,
                backend_name="omlx",
                run_dir=m_dir,
                desktop_report=None,
                seed_label=seed_lbl,
            )
            if rc == 0 and (m_dir / "results.json").exists():
                doc = json.loads((m_dir / "results.json").read_text(encoding="utf-8"))
                combined_models.extend(doc.get("models") or [])
            else:
                failures.append(f"{mid} (rc={rc})")
        except Exception as exc:
            failures.append(f"{mid} ({type(exc).__name__}: {exc})")
        if cooldown_s > 0 and idx < len(queue):
            print(f"[SWEEP] Thermal cooldown pause ({cooldown_s:.0f}s)...", flush=True)
            time.sleep(cooldown_s)

    hw = w1.detect_host_hardware().__dict__
    (sweep_dir / "results.json").write_text(
        json.dumps({"run_id": sweep_id, "version": w1.BENCH_TC_VERSION, "seed": seed_int, "seed_label": seed_lbl, "hardware": hw, "models": combined_models, "failures": failures}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if combined_models:
        w6.render_reports(sweep_id, sweep_dir, combined_models, hw)
        img_p: Optional[pathlib.Path] = None
        if export_social:
            from bench_tc.reports.social_cards import export_social_pack
            export_social_pack(sweep_dir, sweep_dir / "social")
            img_p = sweep_dir / "social" / "card_1_overview_radar.png"
        if notify:
            from bench_tc.automation.notify import send_notification
            send_notification(notify, f"bench-tc sweep finished ({sweep_id})", f"{len(combined_models)}/{len(queue)} succeeded, {len(failures)} failed", image_path=img_p)
    print(f"[SWEEP] Finished: {len(combined_models)}/{len(queue)} models -> {sweep_dir}")
    return 0


def cmd_watch(
    *,
    weights_dir: Optional[pathlib.Path] = None,
    base_url: Optional[str] = None,
    baseline_run: Optional[pathlib.Path] = None,
    interval_s: float = 30.0,
    once: bool = False,
    detect_only: bool = False,
    profile: str = "quick",
    pillars: Optional[List[str]] = None,
    seed_raw: str = "42",
    out_dir: Optional[pathlib.Path] = None,
) -> int:
    out_root = out_dir or (w1.ROOT_DIR / "runs" / "watch")
    state_file = out_root / "watch_state.json"
    seed_int, seed_lbl = w1.resolve_seed(seed_raw)
    eff_pillars = list(pillars) if pillars else list(w6.ALL_16_PILLARS)
    print(f"[WATCH] Watching weights_dir={weights_dir} base_url={base_url} (once={once}, detect_only={detect_only})")
    while True:
        new_models = watch_for_new_models(weights_dir=weights_dir, base_url=base_url, state_file=state_file)
        if new_models:
            print(f"[WATCH] Detected new models/checkpoints: {new_models}", flush=True)
            if not detect_only and base_url:
                run_id = f"watch-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
                run_dir = out_root / run_id
                rc = w6.run_master_suite(
                    models=new_models,
                    pillars=eff_pillars,
                    profile=profile,
                    samples=1,
                    seed=seed_int,
                    temperature=0.0,
                    base_url=base_url,
                    backend_name="omlx",
                    run_dir=run_dir,
                    desktop_report=None,
                    seed_label=seed_lbl,
                )
                if rc == 0 and baseline_run and (run_dir / "results.json").exists():
                    from bench_tc.analysis.diff_gate import cmd_diff
                    cmd_diff(baseline_run, run_dir / "results.json", out_path=run_dir / "watch_diff.md")
        if once:
            return 0
        time.sleep(max(1.0, float(interval_s)))
