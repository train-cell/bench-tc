"""
Unified Versioned Data Schema for bench-tc v2 (`TaskInstance -> Attempt -> Grade -> Comparison -> Export`).

Guarantees:
  - Explicit protocol & schema versioning so incompatible runs are NEVER merged.
  - Legacy results (`v2.0.0-wave1`, `v5.0.0`, etc.) can be loaded cleanly with
    explicit validity boundaries (`legacy_compat`) without mutating historical files.
  - Strict separation of `ExecutionStatus` (infra/timeout/skipped/unavailable)
    from `GradeStatus` (valid/invalid_grader/ungradeable/pending).
"""
from __future__ import annotations

import dataclasses
import datetime
import enum
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "2.0.0"
PROTOCOL_VERSION = "6.0.0"
GRADER_PROTOCOL_VERSION = "2.0.0"


class ExecutionStatus(str, enum.Enum):
    OK = "ok"
    INFRA_ERROR = "infra_error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    UNAVAILABLE = "unavailable"
    SKIPPED = "skipped"


class GradeStatus(str, enum.Enum):
    VALID = "valid"
    INVALID_GRADER = "invalid_grader"
    UNGRADEABLE = "ungradeable"
    PENDING = "pending"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


class VerdictCode(str, enum.Enum):
    B_SUPERIOR = "b_superior"
    A_SUPERIOR = "a_superior"
    PRACTICAL_EQUIVALENCE = "practical_equivalence"
    UNCERTAIN = "uncertain"
    INCOMPATIBLE = "incompatible"
    INCOMPLETE = "incomplete"


def strip_seed_suffix(task_id: str) -> str:
    """Return canonical base_task_id by stripping a trailing `_s<digits>` seed suffix only."""
    return re.sub(r"_s\d+$", "", str(task_id or ""))


def extract_seed_from_task_id(task_id: str, default_seed: int = 42) -> int:
    """Extract trailing `_s<digits>` seed from an instance task_id, else return default_seed."""
    m = re.search(r"_s(\d+)$", str(task_id or ""))
    return int(m.group(1)) if m else int(default_seed)


def sanitize_endpoint_url(url: str) -> str:
    """Strip embedded credentials or query API keys from an endpoint URL before storing in manifests."""
    s = str(url or "").strip()
    if not s:
        return ""
    # Strip user:pass@ in authority
    s = re.sub(r"(https?://)([^/@\s]+@)", r"\1", s)
    # Strip sensitive query params (key=, api_key=, token=)
    s = re.sub(r"([?&](?:api_?key|key|token|auth)=)[^&]+", r"\1REDACTED", s, flags=re.IGNORECASE)
    return s


@dataclasses.dataclass
class TaskInstance:
    instance_id: str
    base_task_id: str
    pillar: str
    seed: int
    suite_version: str = PROTOCOL_VERSION
    pack_id: str = "standard"
    language: str = "en"  # en | el | multi
    pair_id: Optional[str] = None
    difficulty: str = "frontier"  # sanity | hard | frontier | ceiling | unknown
    capabilities_required: List[str] = dataclasses.field(default_factory=list)
    grader_type: str = "exact"
    grader_version: str = GRADER_PROTOCOL_VERSION
    input_hash: str = ""
    asset_hashes: Dict[str, str] = dataclasses.field(default_factory=dict)
    prompt_tokens_target: Optional[int] = None
    needle_depth_pct: Optional[int] = None
    evaluation_mode: str = "direct"  # direct | proxy
    provenance: str = "bench-tc-original-mit"
    certified_ranking_eligible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Attempt:
    attempt_id: str
    instance_id: str
    sample_index: int
    model_id: str
    model_revision: str
    backend: str
    endpoint_sanitized: str
    execution_status: ExecutionStatus = ExecutionStatus.OK
    execution_error: Optional[str] = None
    retry_count: int = 0
    retry_history: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    telemetry: Dict[str, Any] = dataclasses.field(default_factory=dict)
    artifact_ref: Optional[str] = None
    raw_content_sha256: Optional[str] = None
    created_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["execution_status"] = self.execution_status.value
        return d


@dataclasses.dataclass
class Grade:
    grade_id: str
    attempt_id: str
    instance_id: str
    grader_type: str
    grader_version: str = GRADER_PROTOCOL_VERSION
    grade_status: GradeStatus = GradeStatus.VALID
    passed: Optional[bool] = None
    score: Optional[float] = None
    failure_reason: str = "none"
    content_correct: Optional[bool] = None
    format_compliant: Optional[bool] = None
    details: str = ""
    submetrics: Dict[str, Any] = dataclasses.field(default_factory=dict)
    regrade_of: Optional[str] = None
    graded_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["grade_status"] = self.grade_status.value
        return d


@dataclasses.dataclass
class Comparison:
    schema_version: str
    protocol_version: str
    metric_name: str
    direction: str  # ALWAYS "B - A"
    model_a: str
    model_b: str
    revision_a: str
    revision_b: str
    protocol_compatible: bool
    incompatibility_reasons: List[str]
    verdict_code: VerdictCode
    winner: Optional[str]
    verdict_en: str
    verdict_el: str
    reason_en: str
    reason_el: str
    delta_threshold: float
    score_a: Optional[float]
    score_b: Optional[float]
    unrounded_delta: Optional[float]
    delta: Optional[float]
    ci_95: Optional[List[float]]
    ci_method: str
    bootstrap_draws: int
    bootstrap_seed: int
    simple_accuracy_a: Optional[float]
    simple_accuracy_b: Optional[float]
    simple_accuracy_delta_pp: Optional[float]
    simple_accuracy_ci_95_pp: Optional[List[float]]
    mcnemar: Dict[str, Any]
    coverage: Dict[str, Any]
    pillar_deltas: Dict[str, Dict[str, Any]]
    disagreements: Dict[str, List[Dict[str, Any]]]
    p17_comparison: Optional[Dict[str, Any]] = None
    telemetry_deltas: Dict[str, Optional[float]] = dataclasses.field(default_factory=dict)
    holm_adjusted_p: Optional[float] = None
    family_size: int = 1
    legacy_warnings: List[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["verdict_code"] = self.verdict_code.value
        return d


@dataclasses.dataclass
class Export:
    export_id: str
    schema_version: str = SCHEMA_VERSION
    protocol_version: str = PROTOCOL_VERSION
    run_id: str = ""
    manifest_sha256: Optional[str] = None
    export_format: str = "json"
    completeness_status: str = "complete"  # complete | partial | incomplete
    public_sanitized: bool = False
    comparison_ref: Optional[str] = None
    created_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat(timespec="seconds"))
    artifacts: List[str] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def normalize_legacy_run(doc: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Read a legacy results.json (v2.0.0-wave1, v4, v5.0.0) without modifying it on disk,
    attaching explicit schema/protocol compatibility metadata and validity boundary warnings.
    """
    warnings: List[str] = []
    ver = str(doc.get("version") or "unknown")
    schema_ver = str(doc.get("schema_version") or "1.0-legacy")
    proto_ver = str(doc.get("protocol_version") or ver)
    is_legacy = schema_ver.startswith("1.0") or ver in ("2.0.0-wave1", "3.0.0", "4.0.0", "5.0.0")
    if is_legacy:
        warnings.append(f"legacy_protocol:{proto_ver} (read-only compatibility mode; do not merge with v{PROTOCOL_VERSION} rankings)")

    out = dict(doc)
    out["schema_version"] = schema_ver
    out["protocol_version"] = proto_ver
    out["legacy_compat"] = is_legacy
    out["legacy_warnings"] = warnings

    models_norm: List[Dict[str, Any]] = []
    for mr in doc.get("models") or []:
        mcopy = dict(mr)
        tasks_norm: List[Dict[str, Any]] = []
        missing_diff = 0
        missing_hash = 0
        infra_as_zero = 0
        for row in mr.get("tasks") or []:
            rc = dict(row)
            tid = str(rc.get("task_id") or "")
            rc.setdefault("base_task_id", strip_seed_suffix(tid))
            if "difficulty" not in rc or not rc.get("difficulty"):
                rc["difficulty"] = "unknown"
                missing_diff += 1
            if rc.get("pass_at_1") is not None and not rc.get("task_hash"):
                missing_hash += 1
            # Infer execution_status & grade_status cleanly for legacy rows
            if "execution_status" not in rc:
                st = str(rc.get("status") or "")
                fr = str(rc.get("failure_reason") or "")
                if rc.get("pass_at_1") is None:
                    if st.startswith("skipped"):
                        rc["execution_status"] = ExecutionStatus.SKIPPED.value
                        rc["grade_status"] = GradeStatus.SKIPPED.value
                    elif st == "unavailable":
                        rc["execution_status"] = ExecutionStatus.UNAVAILABLE.value
                        rc["grade_status"] = GradeStatus.UNAVAILABLE.value
                    else:
                        rc["execution_status"] = ExecutionStatus.SKIPPED.value
                        rc["grade_status"] = GradeStatus.SKIPPED.value
                elif fr == "server_error" or st == "harness_error":
                    rc["execution_status"] = ExecutionStatus.INFRA_ERROR.value
                    rc["grade_status"] = GradeStatus.PENDING.value
                    infra_as_zero += 1
                elif fr == "timeout":
                    rc["execution_status"] = ExecutionStatus.TIMEOUT.value
                    rc["grade_status"] = GradeStatus.VALID.value
                else:
                    rc["execution_status"] = ExecutionStatus.OK.value
                    rc["grade_status"] = GradeStatus.VALID.value
            else:
                rc.setdefault("grade_status", GradeStatus.VALID.value if rc.get("pass_at_1") is not None else GradeStatus.SKIPPED.value)
            tasks_norm.append(rc)
        if missing_diff:
            warnings.append(f"{mcopy.get('model', 'model')}: {missing_diff} task rows lack recorded difficulty (marked 'unknown')")
        if missing_hash:
            warnings.append(f"{mcopy.get('model', 'model')}: {missing_hash} scored rows lack task_hash (legacy agentic or pre-hash schema)")
        if infra_as_zero:
            warnings.append(f"{mcopy.get('model', 'model')}: {infra_as_zero} legacy rows recorded server/harness error as score 0")
        mcopy["tasks"] = tasks_norm
        models_norm.append(mcopy)
    out["models"] = models_norm
    return out, warnings


def stable_fingerprint(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]
