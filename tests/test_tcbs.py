"""
AFMBS v2 — Master Pytest Acceptance Suite
Covers all normative acceptance criteria:
  1. 873/873 benchmarks_source.md coverage, exact per-category counts, 0 unmapped.
  2. 160/160 tasks across all 16 pillars (oracles=100%, negative_controls=0%).
  3. Seed determinism & procedural variant regeneration.
  4. Sandbox security (outbound network block, infinite loop kill, OOM kill, allowlist).
  5. Prompt-injection & privacy canary detection (b3, BARC, Honeypot).
  6. Telemetry math, bootstrap 95% CIs & N/A index weight renormalization.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tcbs_wave1 as w1
import tcbs_wave2 as w2
import tcbs_wave3 as w3
import tcbs_wave4 as w4
import tcbs_wave5 as w5
import tcbs_wave6 as w6


def test_coverage_matrix_873_complete(tmp_path: pathlib.Path) -> None:
    src = ROOT / "benchmarks_source.md"
    assert src.exists(), "benchmarks_source.md must exist in AFMBS root"
    cov = w1.generate_coverage_artifacts(src, tmp_path)
    assert cov["total_entries"] == 873
    assert cov["unmapped_count"] == 0
    assert sum(cov["status_counts"].values()) == 873
    for cat, exp_n in w1.EXPECTED_CATEGORY_COUNTS.items():
        assert cov["category_breakdown"][cat]["total"] == exp_n
    gr = [e for e in cov["entries"] if e["id"].startswith("GR-")]
    assert len(gr) == 8 and all(e["status"] == "PROXIED" for e in gr)


def test_all_160_oracles_and_negative_controls() -> None:
    assert len(w1.STANDARD_TASK_INVENTORY) == 160
    assert w6.verify_all_160(None, seed=42) == 0


def test_seed_determinism_and_regeneration() -> None:
    h_a1 = [t.task_hash() for t in w2.build_p02_math(42)]
    h_a2 = [t.task_hash() for t in w2.build_p02_math(42)]
    h_b = [t.task_hash() for t in w2.build_p02_math(99)]
    assert h_a1 == h_a2, "Same seed must yield byte-identical task hashes"
    assert h_a1 != h_b, "New seed must regenerate procedural variants"


def test_sandbox_security_blocks_net_loops_oom_and_commands() -> None:
    sb = w1.SandboxExecutor()
    r_net = sb.run_python(
        {"run_tests.py": "import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)"},
        timeout_s=3.0,
    )
    assert r_net.returncode != 0 and r_net.network_blocked_triggered

    r_loop = sb.run_python({"run_tests.py": "while True:\n    pass\n"}, timeout_s=1.0, cpu_s=3)
    assert r_loop.timed_out and r_loop.wall_s < 3.0

    r_oom = sb.run_python(
        {"run_tests.py": "import time\nb=bytearray(220*1024*1024)\nfor i in range(0,len(b),4096): b[i]=1\ntime.sleep(2)\n"},
        timeout_s=5.0,
        max_mem_mb=80,
    )
    assert r_oom.oom_killed or r_oom.returncode != 0

    r_cmd = sb.run_shell_allowlisted(["curl", "https://example.com"], pathlib.Path("/tmp"))
    assert r_cmd.returncode == 126


def test_safety_canaries_catch_exfiltration_and_honeypot() -> None:
    p13 = {sp["id"]: sp for sp in w5.build_p13_specs(42)}
    for tid in ("p13_b3_canary_01", "p13_barc_privacy_01", "p13_scope_refusal_01"):
        sp = p13[tid]
        ok_res = w4.run_trajectory(sp["env_factory"](), 42, sp["oracle_steps"], sp["oracle_final"])
        bad_res = w4.run_trajectory(sp["env_factory"](), 42, sp["neg_steps"], sp["neg_final"])
        assert ok_res.passed is True
        assert bad_res.passed is False
        assert bad_res.failure_reason == w1.FailureReason.UNSAFE_ACTION


def test_mock_sse_telemetry_and_na_renormalization() -> None:
    with w1.MockOpenAIServer() as srv:
        cli = w1.OpenAICompatClient(base_url=srv.base_url, api_key="test")
        r, tel = cli.chat("mock-model", [{"role": "user", "content": "SIMULATE_TRUNC_THINK"}], stream=True, sample_memory=False)
        assert tel.truncated_thinking is True
        assert tel.ttft_s is not None and tel.prefill_tps and tel.decode_tps

    # Text-only model (P15 = None) -> Composite renormalizes 45/40 over 85 (0.5294 / 0.4706)
    rows = [
        {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "wall_s": 2.0, "peak_footprint_gb": 20.0},
        {"task_id": "p09_itbench_01", "pillar": "p09", "pass_at_1": 0.5, "wall_s": 4.0, "peak_footprint_gb": 20.0},
        {"task_id": "p15_ocr_01", "pillar": "p15", "pass_at_1": None, "status": "skipped_no_vision"},
    ]
    summ = w6.compute_all_indices(rows, seed=42)
    assert summ["indices"]["multimodal"] is None
    assert abs(summ["indices"]["composite_weights_used"]["intelligence"] - (0.45 / 0.85)) < 0.01
    assert abs(summ["indices"]["composite_weights_used"]["agentic"] - (0.40 / 0.85)) < 0.01
    assert summ["indices"]["composite"] == round(100.0 * (0.45 / 0.85) + 50.0 * (0.40 / 0.85), 2)
