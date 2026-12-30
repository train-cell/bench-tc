"""
Private Derivative Regrade Pipeline for bench-tc v2.

Allows re-evaluating stored raw responses with updated graders (e.g. `json_exact`)
into a NEW derivative `results.regraded.json` without EVER modifying or overwriting
original legacy runs, recording full provenance and explicitly listing every
non-recoverable row (truncated content, missing artifact, or mismatched hash)
without fabricating passes.
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

from bench_tc.core.schema import (
    GRADER_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
    SCHEMA_VERSION,
    extract_seed_from_task_id,
    strip_seed_suffix,
)


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _legacy_task_hash_v1(spec: Any) -> str:
    """Recompute the historical v5.0.0 TaskSpec.task_hash() for provenance matching on legacy runs."""
    payload = {
        "id": spec.id,
        "pillar": spec.pillar,
        "version": spec.version,
        "prompt": spec.prompt,
        "system": spec.system,
        "generator_ref": spec.generator_ref,
        "env_ref": spec.env_ref,
        "grader": spec.grader,
        "tools": spec.tools,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_artifact_content(base_dir: pathlib.Path, row: Dict[str, Any]) -> Tuple[Optional[str], bool, str]:
    """
    Retrieve full un-truncated response content for regrading.
    Returns (content, is_truncated_legacy, source_label).
    """
    art_ref = row.get("artifact_ref")
    if art_ref:
        art_p = base_dir / str(art_ref)
        if art_p.exists():
            try:
                art = json.loads(art_p.read_text(encoding="utf-8"))
                if "content" in art:
                    return str(art["content"]), False, f"artifact:{art_ref}"
            except Exception:
                pass
    if "content" in row and row["content"] is not None:
        c = str(row["content"])
        # Legacy runner truncated `content` at exactly 1200 chars
        if len(c) >= 1200:
            return c, True, "legacy_inline_possibly_truncated_1200"
        return c, False, "inline_content"
    return None, False, "missing"


def regrade_run_private(
    source_run_path: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    only_json_exact: bool = True,
    require_hash_match: bool = True,
) -> Dict[str, Any]:
    """
    Regrade a saved run into a NEW derivative directory (`out_dir`) with full provenance.
    NEVER modifies `source_run_path`!
    """
    from bench_tc import runner as w6
    from bench_tc.core import engine as w1
    from bench_tc.pillars.greek_v2 import build_greek_v2_tasks
    from bench_tc.pillars.multimodal_v2 import build_multimodal_v2_tasks
    from bench_tc.pillars.safety_plus import build_safety_plus_tasks

    src = pathlib.Path(source_run_path)
    res_file = src / "results.json" if src.is_dir() else src
    base_dir = src if src.is_dir() else src.parent
    if not res_file.exists():
        raise FileNotFoundError(f"results.json not found at {res_file}")
    if out_dir.resolve() == base_dir.resolve():
        raise ValueError("Refusing to overwrite original run directory! Pass a separate derivative out_dir.")

    doc = json.loads(res_file.read_text(encoding="utf-8"))
    parent_sha = _sha256_file(res_file)
    default_seed = int(doc.get("seed") or 42)

    # Collect all seeds referenced across all models
    all_seeds = {default_seed}
    for mr in doc.get("models") or []:
        for r in mr.get("tasks") or []:
            all_seeds.add(extract_seed_from_task_id(str(r.get("task_id") or ""), default_seed))

    # Build fresh task specs keyed by (seed, base_task_id) and (seed, instance_id)
    spec_by_key: Dict[Tuple[int, str], Any] = {}
    for s in sorted(all_seeds):
        builders = [*w1.PILLAR_REGISTRY.values(), build_greek_v2_tasks, build_multimodal_v2_tasks, build_safety_plus_tasks]
        for b in builders:
            for t in b(s):
                spec_by_key[(s, t.id)] = t
                if len(all_seeds) > 1:
                    spec_by_key[(s, f"{t.id}_s{s}")] = dataclasses.replace(t, id=f"{t.id}_s{s}")

    regraded_models: List[Dict[str, Any]] = []
    audit_log: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "grader_version": GRADER_PROTOCOL_VERSION,
        "regraded_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "parent_results_sha256": parent_sha,
        "parent_run_id": doc.get("run_id") or base_dir.name,
        "parent_version": doc.get("version"),
        "only_json_exact": only_json_exact,
        "require_hash_match": require_hash_match,
        "models": [],
    }

    for mr in doc.get("models") or []:
        m_name = str(mr.get("model") or "unknown")
        orig_comp = ((mr.get("summary") or {}).get("indices") or {}).get("composite")
        new_rows: List[Dict[str, Any]] = []
        changed_to_pass: List[str] = []
        changed_to_fail: List[str] = []
        unrecoverable: List[Dict[str, str]] = []
        evaluated_count = 0

        for row in mr.get("tasks") or []:
            rc = dict(row)
            tid = str(rc.get("task_id") or "")
            btid = strip_seed_suffix(tid)
            row_seed = extract_seed_from_task_id(tid, default_seed)
            spec = spec_by_key.get((row_seed, tid)) or spec_by_key.get((row_seed, btid))
            if spec is None or rc.get("pass_at_1") is None:
                new_rows.append(rc)
                continue

            gtype = str((spec.grader or {}).get("type") or "")
            if only_json_exact and gtype != "json_exact":
                new_rows.append(rc)
                continue

            # Check provenance hash against either new hash OR legacy hash (same prompt/expected semantics)
            rec_h = rc.get("task_hash")
            if require_hash_match and rec_h:
                # Reconstruct exact-grader legacy hash to verify task instance identity cleanly
                exp_val = (spec.grader.get("params") or {}).get("expected")
                legacy_exact_spec = dataclasses.replace(
                    spec,
                    id=tid,
                    grader={"type": "exact", "params": {"expected": exp_val if isinstance(exp_val, str) else json.dumps(exp_val, ensure_ascii=False, sort_keys=True), "extract": False}},
                )
                legacy_exact_spec_ascii = dataclasses.replace(
                    spec,
                    id=tid,
                    grader={"type": "exact", "params": {"expected": exp_val if isinstance(exp_val, str) else json.dumps(exp_val, sort_keys=True), "extract": False}},
                )
                legacy_exact_spec_unsorted = dataclasses.replace(
                    spec,
                    id=tid,
                    grader={"type": "exact", "params": {"expected": exp_val if isinstance(exp_val, str) else json.dumps(exp_val), "extract": False}},
                )
                valid_hashes = {
                    spec.task_hash(),
                    _legacy_task_hash_v1(spec),
                    _legacy_task_hash_v1(legacy_exact_spec),
                    _legacy_task_hash_v1(legacy_exact_spec_ascii),
                    _legacy_task_hash_v1(legacy_exact_spec_unsorted),
                }
                if rec_h not in valid_hashes:
                    unrecoverable.append({"task_id": tid, "reason": "task_hash_mismatch"})
                    new_rows.append(rc)
                    continue

            content, is_trunc, src_lbl = _load_artifact_content(base_dir, rc)
            if content is None:
                unrecoverable.append({"task_id": tid, "reason": "missing_response_content"})
                new_rows.append(rc)
                continue
            if is_trunc:
                # Never fabricate a pass from a truncated legacy response!
                unrecoverable.append({"task_id": tid, "reason": "truncated_legacy_content_1200_chars"})
                new_rows.append(rc)
                continue

            evaluated_count += 1
            out = w1.GraderRegistry.grade({"content": content}, spec.grader)
            old_pass = float(rc["pass_at_1"])
            new_pass = 1.0 if out.passed else 0.0
            rc["regrade_provenance"] = {
                "parent_pass_at_1": old_pass,
                "parent_failure_reason": rc.get("failure_reason"),
                "content_source": src_lbl,
                "grader_type": gtype,
                "grader_version": GRADER_PROTOCOL_VERSION,
                "format_compliant": out.submetrics.get("format_compliant"),
                "content_correct": out.submetrics.get("content_correct"),
            }
            if new_pass != old_pass:
                rc["pass_at_1"] = new_pass
                rc["partial_score"] = out.score
                rc["failure_reason"] = out.failure_reason.value
                rc["details"] = out.details
                if new_pass > old_pass:
                    changed_to_pass.append(tid)
                else:
                    changed_to_fail.append(tid)
            new_rows.append(rc)

        new_summary = w6.compute_all_indices(new_rows, seed=default_seed)
        new_comp = (new_summary.get("indices") or {}).get("composite")
        regraded_models.append({**mr, "tasks": new_rows, "summary": new_summary})
        audit_log["models"].append({
            "model": m_name,
            "evaluated_count": evaluated_count,
            "original_composite": orig_comp,
            "regraded_composite": new_comp,
            "delta_composite": round(new_comp - orig_comp, 2) if (isinstance(orig_comp, (int, float)) and isinstance(new_comp, (int, float))) else None,
            "changed_to_pass": changed_to_pass,
            "changed_to_fail": changed_to_fail,
            "unrecoverable": unrecoverable,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    derivative_doc = {
        **doc,
        "run_id": f"{doc.get('run_id') or base_dir.name}-regraded",
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "regrade_provenance": {
            "parent_run_id": doc.get("run_id") or base_dir.name,
            "parent_results_sha256": parent_sha,
            "parent_version": doc.get("version"),
            "grader_version": GRADER_PROTOCOL_VERSION,
            "regraded_at": audit_log["regraded_at"],
        },
        "models": regraded_models,
    }
    (out_dir / "results.json").write_text(json.dumps(derivative_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "regrade_provenance.json").write_text(json.dumps(audit_log, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit_log
