"""
Overnight Hands-Off Sweep & Model Watcher (`bench-tc sweep` / `bench-tc watch`, ID-21).

Hardened v2 state machine:
  - Resumable persistent queue state (`sweep_queue.json`) tracking each item as
    `pending` -> `running` -> `complete` | `failed` so interrupted sweeps resume
    cleanly without duplicating completed models.
  - Per-revision lockfile (`<revision_key>.lock`) preventing duplicate concurrent
    execution of the same model revision in `watch` or `sweep`.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import time
from typing import Any, Dict, List, Optional

from bench_tc import runner as w6
from bench_tc.core import engine as w1
from bench_tc.core.manifest import atomic_write_json


class RevisionLock:
    """Atomic filesystem lockfile per model revision preventing duplicate concurrent runs."""

    def __init__(self, lock_dir: pathlib.Path, revision_key: str) -> None:
        safe = hashlib.sha256(revision_key.encode("utf-8")).hexdigest()[:16]
        self.lock_path = pathlib.Path(lock_dir) / f".lock_{safe}.json"
        self.revision_key = revision_key
        self.acquired = False

    def acquire(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "pid": os.getpid(),
                        "revision": self.revision_key,
                        "acquired_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    },
                    fh,
                )
            self.acquired = True
            return True
        except FileExistsError:
            return False

    def release(self) -> None:
        if self.acquired:
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
            self.acquired = False

    def __enter__(self) -> "RevisionLock":
        self.acquire()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


def _load_queue_state(state_path: pathlib.Path, queue: List[str]) -> Dict[str, Any]:
    if state_path.exists():
        try:
            doc = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("items"), dict):
                # Recover any crashed 'running' item back to 'pending' on restart
                for mid, info in doc["items"].items():
                    if info.get("status") == "running":
                        info["status"] = "pending"
                for mid in queue:
                    doc["items"].setdefault(mid, {"status": "pending", "attempts": 0, "error": None})
                return doc
        except Exception:
            pass
    return {
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "items": {mid: {"status": "pending", "attempts": 0, "error": None} for mid in queue},
    }


def _save_queue_state(state_path: pathlib.Path, state: Dict[str, Any]) -> None:
    state["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    atomic_write_json(state_path, state)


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
        import urllib.request

        url = f"{base_url.rstrip('/')}/models"
        headers: Dict[str, str] = {}
        if ":8000" in base_url:
            k = w1.load_omlx_api_key()
            if k:
                headers["Authorization"] = f"Bearer {k}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("data") or []:
                if isinstance(item, dict) and item.get("id"):
                    current.append(str(item["id"]))
        except Exception:
            pass

    new_items = [x for x in dict.fromkeys(current) if x not in seen]
    seen.update(new_items)
    atomic_write_json(
        state_file,
        {"updated_at": datetime.datetime.now().isoformat(timespec="seconds"), "seen": sorted(seen)},
    )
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
    resume_sweep_dir: Optional[pathlib.Path] = None,
) -> int:
    queue: List[str] = []
    if models_file and pathlib.Path(models_file).exists():
        queue += [
            ln.strip()
            for ln in pathlib.Path(models_file).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    if all_live or not queue:
        live = w1.discover_live_models(omlx_api_key=w1.load_omlx_api_key())
        for it in live:
            if it["id"] not in queue:
                queue.append(it["id"])
    if not queue:
        queue = list(w1.DEFAULT_MODELS_ORDERED)

    seed_int, seed_lbl = w1.resolve_seed(seed_raw)
    sweep_dir = (
        pathlib.Path(resume_sweep_dir)
        if resume_sweep_dir
        else ((out_dir or (w1.ROOT_DIR / "runs")) / f"sweep-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}")
    )
    sweep_id = sweep_dir.name
    print(f"[SWEEP] {len(queue)} model(s) queued | profile={profile} | seed={seed_lbl} | cooldown={cooldown_s}s")
    if dry_run:
        for i, m in enumerate(queue, 1):
            print(f"  {i:02d}. {m}")
        return 0

    sweep_dir.mkdir(parents=True, exist_ok=True)
    queue_state_path = sweep_dir / "sweep_queue.json"
    q_state = _load_queue_state(queue_state_path, queue)
    _save_queue_state(queue_state_path, q_state)

    combined_models: List[Dict[str, Any]] = []
    failures: List[str] = []

    for idx, mid in enumerate(queue, 1):
        entry = q_state["items"][mid]
        m_dir = sweep_dir / f"m{idx:02d}"
        if entry.get("status") == "complete" and (m_dir / "results.json").exists():
            print(f"[SWEEP {idx}/{len(queue)}] Skipping already-complete {mid}", flush=True)
            doc = json.loads((m_dir / "results.json").read_text(encoding="utf-8"))
            combined_models.extend(doc.get("models") or [])
            continue

        rev_key = f"{mid}:{profile}:{seed_int}"
        with RevisionLock(sweep_dir / "locks", rev_key) as lk:
            if not lk.acquired:
                print(f"[SWEEP {idx}/{len(queue)}] Lock held for {mid} — skipping duplicate execution", flush=True)
                continue
            entry["status"] = "running"
            entry["attempts"] = int(entry.get("attempts") or 0) + 1
            _save_queue_state(queue_state_path, q_state)
            print(f"\n[SWEEP {idx}/{len(queue)}] Running {mid}...", flush=True)
            try:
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
                    entry["status"] = "complete"
                    entry["error"] = None
                else:
                    entry["status"] = "failed"
                    entry["error"] = f"rc={rc}"
                    failures.append(f"{mid} (rc={rc})")
            except Exception as exc:
                entry["status"] = "failed"
                entry["error"] = f"{type(exc).__name__}: {exc}"
                failures.append(f"{mid} ({type(exc).__name__}: {exc})")
            _save_queue_state(queue_state_path, q_state)

        if cooldown_s > 0 and idx < len(queue):
            print(f"[SWEEP] Thermal cooldown pause ({cooldown_s:.0f}s)...", flush=True)
            time.sleep(cooldown_s)

    hw = w1.detect_host_hardware().__dict__
    atomic_write_json(
        sweep_dir / "results.json",
        {
            "run_id": sweep_id,
            "version": w1.BENCH_TC_VERSION,
            "seed": seed_int,
            "seed_label": seed_lbl,
            "hardware": hw,
            "models": combined_models,
            "failures": failures,
            "queue_state": q_state["items"],
        },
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
            send_notification(
                notify,
                f"bench-tc sweep finished ({sweep_id})",
                f"{len(combined_models)}/{len(queue)} succeeded, {len(failures)} failed",
                image_path=img_p,
                run_id=sweep_id,
            )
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
                for mid in new_models:
                    rev_key = f"watch:{mid}:{profile}:{seed_int}"
                    with RevisionLock(out_root / "locks", rev_key) as lk:
                        if not lk.acquired:
                            continue
                        run_id = f"watch-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
                        run_dir = out_root / run_id
                        rc = w6.run_master_suite(
                            models=[mid],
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
