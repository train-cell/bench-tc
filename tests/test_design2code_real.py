"""Real Isolated Headless Browser Design2Code Verification Tests."""
from __future__ import annotations

import dataclasses

from bench_tc import runner as w6
from bench_tc.core import engine as w1
from bench_tc.core.design2code_renderer import find_headless_browser


def test_design2code_hash_changes_without_image_and_plain_text_fails(monkeypatch) -> None:
    t = next(x for x in w6.build_p15_multimodal(42) if x.id == "p15_design2code_01")

    # 1. Removing the image from content_parts MUST change task_hash()
    alt = dataclasses.replace(t, budgets={**t.budgets, "content_parts": []})
    assert t.task_hash() != alt.task_hash()

    # 2. When no browser is available, grader MUST return explicit UNAVAILABLE (never fake PASS)
    monkeypatch.setenv("BENCH_TC_DISABLE_BROWSER", "1")
    unavail = w1.GraderRegistry.grade(t.oracle, t.grader)
    assert not unavail.passed
    assert unavail.failure_reason == w1.FailureReason.UNAVAILABLE
    assert "unavailable" in unavail.details.lower()
    monkeypatch.delenv("BENCH_TC_DISABLE_BROWSER", raising=False)

    # 3. When a local headless Chromium/Chrome browser IS available, run real isolated rendering!
    if find_headless_browser() is not None:
        o_res = w1.GraderRegistry.grade(t.oracle, t.grader)
        assert o_res.passed, f"Real browser Design2Code oracle failed: {o_res}"
        assert o_res.submetrics["renderer_available"] is True
        assert len(o_res.submetrics["viewports"]) == 2

        # Plain-text keyword stuffing exploit MUST FAIL under real browser rendering!
        req_txt = " ".join(t.grader["params"]["required_text"])
        bad = {"content": f"<html><body>dark blue card {req_txt}</body></html>"}
        b_res = w1.GraderRegistry.grade(bad, t.grader)
        assert not b_res.passed, f"Plain-text exploit unexpectedly passed: {b_res}"

        # All task negative controls MUST FAIL
        for neg in t.negative_controls:
            n_res = w1.GraderRegistry.grade(neg, t.grader)
            assert not n_res.passed, f"Negative control passed: {n_res}"
