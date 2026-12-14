"""Clean modular facade for all 18 deterministic bench-tc graders (ID-05b)."""
from __future__ import annotations

from bench_tc.core.engine import (
    FailureReason,
    GradeOutcome,
    GraderRegistry,
    compute_bbox_iou,
    compute_cer_wer,
    extract_boxed_or_final,
)

__all__ = [
    "FailureReason",
    "GradeOutcome",
    "GraderRegistry",
    "compute_bbox_iou",
    "compute_cer_wer",
    "extract_boxed_or_final",
]
