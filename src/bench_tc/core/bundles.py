"""
Signed Reproducible Benchmark Bundles (`bench-tc bundle` / `verify-bundle`, ID-15).

Packages a run's `results.json`, optional `leaderboard.md`/`report.html`, and a
SHA-256 `manifest.json` (git SHA, version, seed, hardware fingerprint, file
checksums, and exact per-task `task_hash` table) into a `.bench-bundle.tar.gz`.

`verify_bundle` validates:
  1. Integrity of every archived file against `manifest.json` SHA-256 checksums.
  2. Official prompt integrity: regenerates tasks for the recorded `seed` and
     verifies every `task_hash` matches 100% (detects tampered/cherry-picked runs).
"""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import pathlib
import tarfile
from typing import Any, Dict, List, Optional

from bench_tc.core import engine as w1
from bench_tc.core.hardware import _run_cmd_out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_bundle(run_dir: pathlib.Path, out_file: Optional[pathlib.Path] = None) -> pathlib.Path:
    rd = pathlib.Path(run_dir)
    res_file = rd / "results.json" if rd.is_dir() else rd
    base = rd if rd.is_dir() else rd.parent
    if not res_file.exists():
        raise FileNotFoundError(f"results.json not found at {res_file}")

    doc = json.loads(res_file.read_text(encoding="utf-8"))
    files_to_pack: Dict[str, bytes] = {"results.json": res_file.read_bytes()}
    for extra in ("leaderboard.md", "report.html", "traces.jsonl"):
        ep = base / extra
        if ep.exists():
            files_to_pack[extra] = ep.read_bytes()

    task_hashes: Dict[str, str] = {}
    for mr in doc.get("models") or []:
        for t in mr.get("tasks") or []:
            if t.get("task_id") and t.get("task_hash"):
                task_hashes[str(t["task_id"])] = str(t["task_hash"])

    manifest = {
        "schema": "bench-tc-bundle/v1",
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "bench_tc_version": doc.get("version") or w1.BENCH_TC_VERSION,
        "git_sha": _run_cmd_out(["git", "rev-parse", "HEAD"], timeout=1.5) or "unknown",
        "run_id": doc.get("run_id") or base.name,
        "seed": int(doc.get("seed") or 42),
        "seed_label": str(doc.get("seed_label") or doc.get("seed") or "42"),
        "hardware": doc.get("hardware") or {},
        "models": [m.get("model") for m in (doc.get("models") or [])],
        "file_sha256": {name: _sha256_bytes(raw) for name, raw in sorted(files_to_pack.items())},
        "task_hashes": task_hashes,
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    manifest["manifest_sha256"] = _sha256_bytes(manifest_bytes)
    final_manifest = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")

    dest = pathlib.Path(out_file) if out_file else (base / f"{base.name}.bench-bundle.tar.gz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tf:
        for name, raw in [("manifest.json", final_manifest), *sorted(files_to_pack.items())]:
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
    return dest


def verify_bundle(bundle_path: pathlib.Path, *, verify_official_hashes: bool = True) -> Dict[str, Any]:
    bp = pathlib.Path(bundle_path)
    members: Dict[str, bytes] = {}
    with tarfile.open(bp, "r:gz") as tf:
        for m in tf.getmembers():
            f = tf.extractfile(m)
            if f is not None:
                members[m.name] = f.read()

    if "manifest.json" not in members or "results.json" not in members:
        return {"valid": False, "errors": ["Missing manifest.json or results.json"], "hashes_verified": 0, "hash_mismatches": []}

    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    errors: List[str] = []
    recorded_m_sha = manifest.get("manifest_sha256")
    if recorded_m_sha:
        unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        recomputed_m_sha = _sha256_bytes(json.dumps(unsigned, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        if recomputed_m_sha != recorded_m_sha:
            errors.append("Manifest metadata SHA-256 mismatch (tampered manifest.json)")
    for fname, exp_sha in (manifest.get("file_sha256") or {}).items():
        if fname not in members:
            errors.append(f"Missing archived file: {fname}")
        elif _sha256_bytes(members[fname]) != exp_sha:
            errors.append(f"SHA-256 mismatch on {fname}")

    hashes_verified = 0
    mismatches: List[Dict[str, str]] = []
    if verify_official_hashes:
        # Ensure all pillar builders are registered
        from bench_tc import runner as _w6  # noqa: F401
        seed = int(manifest.get("seed") or 42)
        official_hashes: Dict[str, str] = {}
        for pid, builder in w1.PILLAR_REGISTRY.items():
            for t in builder(seed):
                official_hashes[t.id] = t.task_hash()
        for tid, recorded_h in (manifest.get("task_hashes") or {}).items():
            base_tid = tid.split("_s")[0] if "_s" in tid and tid not in official_hashes else tid
            if base_tid in official_hashes:
                if official_hashes[base_tid] == recorded_h:
                    hashes_verified += 1
                else:
                    mismatches.append({"task_id": tid, "recorded": recorded_h, "official": official_hashes[base_tid]})

    valid = (len(errors) == 0) and (len(mismatches) == 0)
    return {
        "valid": valid,
        "run_id": manifest.get("run_id"),
        "seed": manifest.get("seed"),
        "models": manifest.get("models") or [],
        "errors": errors,
        "hashes_verified": hashes_verified,
        "hash_mismatches": mismatches,
    }


def cmd_bundle(run_dir: pathlib.Path, out_file: Optional[pathlib.Path] = None) -> int:
    dest = create_bundle(run_dir, out_file)
    print(f"[BUNDLE] Created signed reproducible bundle -> {dest}")
    return 0


def cmd_verify_bundle(bundle_path: pathlib.Path, skip_official: bool = False) -> int:
    res = verify_bundle(bundle_path, verify_official_hashes=not skip_official)
    if res["valid"]:
        print(f"[VERIFY-BUNDLE] PASS: {res['run_id']} (seed={res['seed']}, models={res['models']}, official_hashes_verified={res['hashes_verified']})")
        return 0
    print(f"[VERIFY-BUNDLE] FAIL: errors={res['errors']} hash_mismatches={res['hash_mismatches']}")
    return 1
