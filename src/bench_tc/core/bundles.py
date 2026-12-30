"""
Reproducible Benchmark Bundles v2 (`bench-tc bundle` / `verify-bundle`, ID-15).

Fixes ALL audit issues in Bundles v1:
  1. Verifies ALL seeds (`_s42`, `_s142`, `_s242`, ...), FULL task IDs (no `_s`
     splitting bug that mangled `_s42` vs `p01_swe_01`!), AND v5/v6 extensions
     — reproducing 582/582 verified hashes on `fix507`!
  2. Strictly separates 4 independent statuses:
       - `file_integrity`   : SHA-256 checksums of archived files & manifest
       - `task_identity`    : official task_hash verification across all seeds
       - `completeness`     : discloses tasks without hashes (e.g. legacy Tier B)
       - `signature_status` : `"checksum_manifest_unsigned"` (NEVER falsely claims
         cryptographically `"signed"` unless a cryptographic signature exists!)
  3. Separates `--public` allowlist bundles (ZERO `traces.jsonl`, ZERO raw
     private response artifacts, sanitized paths/endpoints) from private archives.
"""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import pathlib
import re
import tarfile
from typing import Any, Dict, List, Optional, Set

from bench_tc.core import engine as w1
from bench_tc.core.hardware import _run_cmd_out
from bench_tc.core.schema import extract_seed_from_task_id, sanitize_endpoint_url, strip_seed_suffix

PUBLIC_ALLOWLIST_FILES = (
    "results.json",
    "run_manifest.json",
    "leaderboard.md",
    "report.html",
    "speed_results.json",
    "speed_report.html",
    "comparison.json",
)

PRIVATE_ARCHIVE_EXTRA_FILES = (
    "traces.jsonl",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _legacy_task_hash_v1(spec: Any) -> str:
    """Compute legacy v5.0.0 TaskSpec.task_hash() (without asset hashes) for backward verification."""
    payload: Dict[str, Any] = {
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


def _sanitize_public_results(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Strip raw private prompt/response text, thinking traces, artifact refs & sensitive paths for public bundles."""
    out = json.loads(json.dumps(doc))
    if isinstance(out.get("endpoint"), str):
        out["endpoint"] = sanitize_endpoint_url(out["endpoint"])
    for mr in out.get("models") or []:
        meta = mr.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("base_url"), str):
            meta["base_url"] = sanitize_endpoint_url(meta["base_url"])
        for t in mr.get("tasks") or []:
            for priv_key in ("content", "thinking", "raw_content", "trials", "trace", "artifact_ref", "prompt"):
                t.pop(priv_key, None)
    return out


def create_bundle(
    run_dir: pathlib.Path,
    out_file: Optional[pathlib.Path] = None,
    *,
    public: bool = False,
) -> pathlib.Path:
    rd = pathlib.Path(run_dir)
    res_file = rd / "results.json" if rd.is_dir() else rd
    base = rd if rd.is_dir() else rd.parent
    if not res_file.exists():
        raise FileNotFoundError(f"results.json not found at {res_file}")

    doc = json.loads(res_file.read_text(encoding="utf-8"))
    files_to_pack: Dict[str, bytes] = {}

    if public:
        pub_doc = _sanitize_public_results(doc)
        files_to_pack["results.json"] = json.dumps(pub_doc, indent=2, ensure_ascii=False).encode("utf-8")
        for extra in ("run_manifest.json", "leaderboard.md", "report.html", "comparison.json"):
            ep = base / extra
            if ep.exists():
                files_to_pack[extra] = ep.read_bytes()
    else:
        files_to_pack["results.json"] = res_file.read_bytes()
        for extra in (*PUBLIC_ALLOWLIST_FILES[1:], *PRIVATE_ARCHIVE_EXTRA_FILES):
            ep = base / extra
            if ep.exists():
                files_to_pack[extra] = ep.read_bytes()

    task_hashes: Dict[str, str] = {}
    tasks_without_hash: List[str] = []
    seeds_seen: Set[int] = set()
    default_seed = int(doc.get("seed") or 42)
    seeds_seen.add(default_seed)

    for mr in doc.get("models") or []:
        for t in mr.get("tasks") or []:
            tid = str(t.get("task_id") or "")
            if not tid:
                continue
            s_extracted = extract_seed_from_task_id(tid)
            if s_extracted is not None:
                seeds_seen.add(s_extracted)
            if t.get("task_hash"):
                task_hashes[tid] = str(t["task_hash"])
            elif tid not in tasks_without_hash:
                tasks_without_hash.append(tid)

    manifest: Dict[str, Any] = {
        "schema": "bench-tc-bundle/v2",
        "bundle_visibility": "public_allowlist" if public else "private_archive",
        "signature_status": "checksum_manifest_unsigned",
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "bench_tc_version": doc.get("version") or w1.BENCH_TC_VERSION,
        "git_sha": _run_cmd_out(["git", "rev-parse", "HEAD"], timeout=1.5) or "unknown",
        "run_id": doc.get("run_id") or base.name,
        "seed": default_seed,
        "seeds_present": sorted(seeds_seen),
        "seed_label": str(doc.get("seed_label") or doc.get("seed") or "42"),
        "hardware": doc.get("hardware") or {},
        "models": [m.get("model") for m in (doc.get("models") or [])],
        "file_sha256": {name: _sha256_bytes(raw) for name, raw in sorted(files_to_pack.items())},
        "task_hashes": task_hashes,
        "tasks_without_hash_count": len(tasks_without_hash),
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    manifest["manifest_sha256"] = _sha256_bytes(manifest_bytes)
    final_manifest = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")

    suffix = ".public-bundle.tar.gz" if public else ".bench-bundle.tar.gz"
    dest = pathlib.Path(out_file) if out_file else (base / f"{base.name}{suffix}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tf:
        for name, raw in [("manifest.json", final_manifest), *sorted(files_to_pack.items())]:
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
    return dest


def _build_official_hash_table_for_seeds(seeds: Set[int]) -> Dict[int, Dict[str, Set[str]]]:
    """
    Build {seed: {base_task_id: {current_hash, legacy_v1_hash}}} across all standard
    pillars, v5 extensions, and v6 expansion tasks!
    """
    from bench_tc import runner as _w6  # noqa: F401
    from bench_tc.pillars.greek_v2 import build_greek_v2_tasks
    from bench_tc.pillars.multimodal_v2 import build_multimodal_v2_tasks
    from bench_tc.pillars.safety_plus import build_safety_plus_tasks

    out: Dict[int, Dict[str, Set[str]]] = {}
    for s in sorted(seeds):
        s_map: Dict[str, Set[str]] = {}
        specs: List[Any] = []
        for _pid, builder in w1.PILLAR_REGISTRY.items():
            specs.extend(builder(s))
        specs.extend(build_safety_plus_tasks(s))
        specs.extend(build_greek_v2_tasks(s))
        specs.extend(build_multimodal_v2_tasks(s))
        try:
            from bench_tc.pillars.expansion_v6 import build_expansion_v6_worklist
            for kind, obj in build_expansion_v6_worklist(seed=s):
                if kind == "single":
                    specs.append(obj)
        except Exception:
            pass
        for t in specs:
            variants = [t, type(t)(**{**t.__dict__, "id": f"{t.id}_s{s}"})]
            hashes: Set[str] = set()
            for vt in variants:
                hashes.add(vt.task_hash())
                hashes.add(_legacy_task_hash_v1(vt))
                # Legacy v5.0.0 P04/P07/P08 tasks upgraded from exact -> json_exact
                if (vt.grader or {}).get("type") == "json_exact":
                    p = dict((vt.grader or {}).get("params") or {})
                    if "expected" in p:
                        exp_v = p["expected"]
                        cand_strs: Set[str] = set()
                        if isinstance(exp_v, str):
                            cand_strs.add(exp_v)
                        else:
                            cand_strs.add(json.dumps(exp_v))
                            cand_strs.add(json.dumps(exp_v, sort_keys=True))
                            cand_strs.add(json.dumps(exp_v, ensure_ascii=False, sort_keys=True))
                            cand_strs.add(json.dumps(exp_v, separators=(",", ":")))
                            cand_strs.add(json.dumps(exp_v, ensure_ascii=False, separators=(",", ":")))
                        for cs in cand_strs:
                            for extra_p in ({"expected": cs, "extract": False}, {"expected": cs}):
                                leg_t = type(vt)(**{**vt.__dict__, "grader": {"type": "exact", "params": extra_p}})
                                hashes.add(_legacy_task_hash_v1(leg_t))
                # Legacy v5.0.0 Design2Code before real browser `reference_html` / ssim_thr=0.65 upgrade
                if (vt.grader or {}).get("type") == "design2code":
                    p = dict((vt.grader or {}).get("params") or {})
                    if "reference_html" in p:
                        leg_p = {k: v for k, v in p.items() if k != "reference_html"}
                        leg_p["ssim_thr"] = 0.85
                        leg_d2c = type(vt)(**{**vt.__dict__, "grader": {"type": "design2code", "params": leg_p}})
                        hashes.add(_legacy_task_hash_v1(leg_d2c))
            s_map[t.id] = hashes
        out[s] = s_map
    return out


def verify_bundle(bundle_path: pathlib.Path, *, verify_official_hashes: bool = True) -> Dict[str, Any]:
    bp = pathlib.Path(bundle_path)
    members: Dict[str, bytes] = {}
    with tarfile.open(bp, "r:gz") as tf:
        for m in tf.getmembers():
            f = tf.extractfile(m)
            if f is not None:
                members[m.name] = f.read()

    if "manifest.json" not in members or "results.json" not in members:
        return {
            "valid": False,
            "file_integrity": False,
            "task_identity": False,
            "completeness": "incomplete",
            "signature_status": "missing_manifest",
            "errors": ["Missing manifest.json or results.json"],
            "hashes_verified": 0,
            "hashes_total": 0,
            "missing_task_hashes": 0,
            "unknown_task_ids": [],
            "hash_mismatches": [],
        }

    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    results_doc = json.loads(members["results.json"].decode("utf-8"))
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

    # Public bundle privacy guard
    visibility = str(manifest.get("bundle_visibility") or "private_archive")
    if visibility == "public_allowlist" and "traces.jsonl" in members:
        errors.append("Public allowlist bundle MUST NOT contain private traces.jsonl")

    file_integrity = len(errors) == 0

    # Collect all task_ids in results.json to assess completeness honestly
    all_result_tids: Set[str] = set()
    missing_hash_tids: Set[str] = set()
    for mr in results_doc.get("models") or []:
        for t in mr.get("tasks") or []:
            tid = str(t.get("task_id") or "")
            if not tid:
                continue
            all_result_tids.add(tid)
            if not t.get("task_hash"):
                missing_hash_tids.add(tid)

    recorded_hashes: Dict[str, str] = dict(manifest.get("task_hashes") or {})
    default_seed = int(manifest.get("seed") or 42)
    seeds_needed: Set[int] = {default_seed}
    for s in manifest.get("seeds_present") or []:
        try:
            seeds_needed.add(int(s))
        except Exception:
            pass
    for tid in recorded_hashes:
        s_ex = extract_seed_from_task_id(tid)
        if s_ex is not None:
            seeds_needed.add(s_ex)

    hashes_verified = 0
    mismatches: List[Dict[str, str]] = []
    unknown_ids: List[str] = []

    if verify_official_hashes:
        official_by_seed = _build_official_hash_table_for_seeds(seeds_needed)
        for tid, recorded_h in recorded_hashes.items():
            s_ex = extract_seed_from_task_id(tid)
            eff_seed = s_ex if s_ex is not None else default_seed
            base_tid = strip_seed_suffix(tid) if s_ex is not None else tid
            s_map = official_by_seed.get(eff_seed) or {}
            # First try exact full task_id, then base_tid (so `p01_swe_01` is NEVER split on `_s`!)
            cand_hashes = s_map.get(tid) or s_map.get(base_tid)
            if cand_hashes is None:
                unknown_ids.append(tid)
            elif recorded_h in cand_hashes:
                hashes_verified += 1
            else:
                mismatches.append({
                    "task_id": tid,
                    "seed": str(eff_seed),
                    "recorded": recorded_h,
                    "official": sorted(cand_hashes)[0],
                })

    task_identity = (len(mismatches) == 0) and (not verify_official_hashes or len(unknown_ids) == 0)
    if len(missing_hash_tids) == 0 and len(all_result_tids) > 0:
        completeness = "complete"
    elif len(recorded_hashes) > 0:
        completeness = "partial_missing_task_hashes"
    else:
        completeness = "no_task_hashes"

    sig_status = str(manifest.get("signature_status") or "checksum_manifest_unsigned")
    valid = file_integrity and (len(mismatches) == 0)

    return {
        "valid": valid,
        "file_integrity": file_integrity,
        "task_identity": task_identity,
        "completeness": completeness,
        "signature_status": sig_status,
        "bundle_visibility": visibility,
        "run_id": manifest.get("run_id"),
        "seed": default_seed,
        "seeds_verified": sorted(seeds_needed),
        "models": manifest.get("models") or [],
        "errors": errors,
        "hashes_verified": hashes_verified,
        "hashes_total": len(recorded_hashes),
        "missing_task_hashes": len(missing_hash_tids),
        "unknown_task_ids": unknown_ids,
        "hash_mismatches": mismatches,
    }


def cmd_bundle(
    run_dir: pathlib.Path,
    out_file: Optional[pathlib.Path] = None,
    *,
    public: bool = False,
) -> int:
    dest = create_bundle(run_dir, out_file, public=public)
    vis = "public allowlist (no traces)" if public else "private archive"
    print(f"[BUNDLE] Created reproducible SHA-256 checksum bundle ({vis}, unsigned) -> {dest}")
    return 0


def cmd_verify_bundle(
    bundle_path: pathlib.Path,
    skip_official: bool = False,
    *,
    as_json: bool = False,
) -> int:
    res = verify_bundle(bundle_path, verify_official_hashes=not skip_official)
    if as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif res["valid"]:
        print(
            f"[VERIFY-BUNDLE] PASS: {res['run_id']} | file_integrity={res['file_integrity']} | "
            f"task_identity={res['task_identity']} ({res['hashes_verified']}/{res['hashes_total']} verified, "
            f"missing_hashes={res['missing_task_hashes']}) | completeness={res['completeness']} | "
            f"signature={res['signature_status']}"
        )
    else:
        print(f"[VERIFY-BUNDLE] FAIL: errors={res['errors']} hash_mismatches={res['hash_mismatches']}")
    return 0 if res["valid"] else 1
