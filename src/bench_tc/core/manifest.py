"""
Immutable Run Manifest, Atomic File I/O & Strict Resume Compatibility (ID-03 / ID-15).

Guarantees:
  - Atomic writes via temporary file + `fsync` + `os.replace` so crashes never
    leave half-written `run_manifest.json`, `results.json`, or response artifacts.
  - Immutable `run_manifest.json` created BEFORE the first model call with full
    protocol, seed, model revisions, sanitized endpoint, sampling, budget, and
    planned task manifest hash.
  - Strict resume compatibility check rejecting incompatible `--resume` attempts
    (e.g., seed 42 -> 99, profile mismatch, grader version mismatch, or model
    revision drift) with a clear structured diagnostic error.
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench_tc import __version__ as BENCH_TC_VERSION
from bench_tc.core.hardware import _run_cmd_out
from bench_tc.core.schema import (
    GRADER_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    sanitize_endpoint_url,
)


def atomic_write_bytes(path: pathlib.Path, data: bytes) -> pathlib.Path:
    """Write bytes atomically using temp file in same directory + fsync + os.replace."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    tmp_p = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(str(tmp_p), str(p))
    except Exception:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return p


def atomic_write_text(path: pathlib.Path, text: str) -> pathlib.Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: pathlib.Path, obj: Any, *, indent: int = 2) -> pathlib.Path:
    return atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False))


def build_run_manifest(
    *,
    run_id: str,
    models: Sequence[str],
    base_url: str,
    backend_name: str,
    profile: str,
    pillars: Sequence[str],
    language: str,
    seed: int,
    seed_label: str,
    samples: int,
    temperature: float,
    max_tokens_override: Optional[int],
    tool_mode: str,
    chaos_profile: Optional[str],
    offload_mode: str,
    budget_seconds: Optional[float],
    max_usd: Optional[float],
    strict_budget: bool,
    adaptive: bool,
    with_v5_extensions: bool,
    with_v6_expansion: bool,
    with_frontier_ceiling: bool = False,
    planned_task_ids: Sequence[str],
    task_manifest_hash: str,
    model_revisions: Optional[Dict[str, str]] = None,
    hardware: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "grader_protocol_version": GRADER_PROTOCOL_VERSION,
        "bench_tc_version": BENCH_TC_VERSION,
        "git_sha": _run_cmd_out(["git", "rev-parse", "HEAD"], timeout=1.5) or "unknown",
        "run_id": run_id,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "models": list(models),
        "model_revisions": dict(model_revisions or {}),
        "backend": backend_name,
        "sanitized_endpoint": sanitize_endpoint_url(base_url),
        "profile": profile,
        "pillars": list(pillars),
        "language": language,
        "seed": int(seed),
        "seed_label": str(seed_label),
        "samples": int(samples),
        "temperature": float(temperature),
        "max_tokens_override": max_tokens_override,
        "tool_mode": tool_mode,
        "chaos_profile": chaos_profile,
        "offload_mode": offload_mode,
        "budgets": {
            "wall_seconds": budget_seconds,
            "max_usd": max_usd,
            "strict_budget": bool(strict_budget),
        },
        "adaptive": bool(adaptive),
        "with_v5_extensions": bool(with_v5_extensions),
        "with_v6_expansion": bool(with_v6_expansion),
        "with_frontier_ceiling": bool(with_frontier_ceiling),
        "planned_tasks_count": len(planned_task_ids),
        "planned_task_ids": list(planned_task_ids),
        "task_manifest_hash": task_manifest_hash,
        "hardware_snapshot": hardware or {},
    }


def check_resume_compatibility(
    existing_manifest: Dict[str, Any],
    candidate_manifest: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """
    Strictly verify that a `--resume` invocation matches the immutable manifest
    of the existing run directory. Rejects silent seed/protocol/task/model drift!
    """
    mismatches: List[str] = []
    strict_fields = [
        ("seed", "Seed mismatch"),
        ("profile", "Profile mismatch"),
        ("language", "Language filter mismatch"),
        ("samples", "Sample count mismatch"),
        ("temperature", "Sampling temperature mismatch"),
        ("max_tokens_override", "max_tokens override mismatch"),
        ("chaos_profile", "Chaos fault profile mismatch"),
        ("grader_protocol_version", "Grader protocol version mismatch"),
        ("task_manifest_hash", "Planned task manifest hash mismatch"),
        ("with_v5_extensions", "v5 extensions flag mismatch"),
        ("with_v6_expansion", "v6 expansion flag mismatch"),
        ("with_frontier_ceiling", "Frontier ceiling pack flag mismatch"),
    ]
    for field, label in strict_fields:
        old_v = existing_manifest.get(field)
        new_v = candidate_manifest.get(field)
        if old_v != new_v:
            mismatches.append(f"{label}: existing={old_v!r} vs requested={new_v!r}")

    # Check model revision drift if both manifests record revisions for the same model
    old_revs = existing_manifest.get("model_revisions") or {}
    new_revs = candidate_manifest.get("model_revisions") or {}
    for mid in set(old_revs) & set(new_revs):
        if old_revs[mid] and new_revs[mid] and old_revs[mid] != new_revs[mid]:
            mismatches.append(f"Model revision mismatch for '{mid}': existing={old_revs[mid]!r} vs requested={new_revs[mid]!r}")

    return len(mismatches) == 0, mismatches


def load_or_create_manifest(
    run_dir: pathlib.Path,
    candidate_manifest: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    """
    If `run_manifest.json` exists in `run_dir`, strictly validate compatibility
    (raising `ValueError` on mismatch) and return `(existing_manifest, True)`.
    Otherwise atomically create `run_manifest.json` BEFORE any model call and
    return `(candidate_manifest, False)`.
    """
    mp = pathlib.Path(run_dir) / "run_manifest.json"
    if mp.exists():
        existing = json.loads(mp.read_text(encoding="utf-8"))
        ok, reasons = check_resume_compatibility(existing, candidate_manifest)
        if not ok:
            raise ValueError(
                f"Incompatible --resume for '{run_dir.name}': " + "; ".join(reasons)
            )
        return existing, True
    atomic_write_json(mp, candidate_manifest)
    return candidate_manifest, False
