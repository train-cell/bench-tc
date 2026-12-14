"""TDD acceptance tests for Wave 4 (ID-07, ID-08, ID-09, ID-10, ID-15)."""
from __future__ import annotations

import json
import pathlib
import tarfile
import xml.etree.ElementTree as ET
from typing import Any

from bench_tc import cli as bench_cli
from bench_tc import runner as w6
from bench_tc.core import engine as w1


def _write_res(path: pathlib.Path, model: str, tasks: list[dict[str, Any]], *, seed: int = 42, vram: float = 24.0) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        t.setdefault("peak_footprint_gb", vram)
    mr = {"model": model, "backend": "omlx", "summary": w6.compute_all_indices(tasks), "tasks": tasks}
    path.write_text(json.dumps({"run_id": path.parent.name, "version": w1.BENCH_TC_VERSION, "seed": seed, "seed_label": str(seed), "hardware": {"chip": "Apple M5 Max", "ram_gb": 128}, "models": [mr]}, indent=2), encoding="utf-8")
    return path


def test_id07_quant_audit_retention_and_recommendation(tmp_path: pathlib.Path) -> None:
    """ID-07: Quantization profiler computes per-pillar retention, acc/GB & safe recommendation."""
    from bench_tc.analysis.quant_audit import analyze_quant_retention

    def _mk_tasks(math_ok: bool, code_ok: bool, greek_ok: bool, tps: float, vram: float) -> list[dict[str, Any]]:
        rows = []
        for pid, ok in [("p01", code_ok), ("p02", math_ok), ("p04", True), ("p08", greek_ok)]:
            for k in range(3):
                rows.append({"task_id": f"{pid}_t{k}", "pillar": pid, "pass_at_1": 1.0 if ok else 0.0, "decode_tps": tps, "peak_footprint_gb": vram, "estimated_cost_usd": 0.0})
        return rows

    f_bf16 = _write_res(tmp_path / "bf16" / "results.json", "Model-27B-BF16", _mk_tasks(True, True, True, 32.0, 54.0), vram=54.0)
    f_q6 = _write_res(tmp_path / "q6" / "results.json", "Model-27B-MLX-6bit", _mk_tasks(True, True, True, 68.0, 22.0), vram=22.0)
    f_q4 = _write_res(tmp_path / "q4" / "results.json", "Model-27B-MLX-4bit", _mk_tasks(False, True, False, 105.0, 15.0), vram=15.0)

    rep = analyze_quant_retention(f_bf16, [f_q6, f_q4])
    assert rep["reference"]["model"] == "Model-27B-BF16"
    q6_r = next(c for c in rep["candidates"] if "6bit" in c["model"])
    q4_r = next(c for c in rep["candidates"] if "4bit" in c["model"])
    assert q6_r["overall_retention_pct"] == 100.0
    assert q4_r["overall_retention_pct"] < 70.0
    assert "p02" in q4_r["degraded_pillars"]
    assert rep["recommended_safe_quant"] == "Model-27B-MLX-6bit"

    out_dir = tmp_path / "qa_out"
    assert bench_cli.main(["quant-audit", "--ref", str(f_bf16), "--candidates", str(f_q6), str(f_q4), "--out-dir", str(out_dir)]) == 0
    assert (out_dir / "quant_audit.md").exists()


def test_id08_effective_context_length_and_svg_heatmap(tmp_path: pathlib.Path) -> None:
    """ID-08: ECL@90, Lost-in-the-Middle dip & valid 2D SVG Needle-Depth Heatmap."""
    from bench_tc.analysis.ecl import build_ecl_analysis, render_ecl_svg_heatmap

    tasks = []
    for ctx in (8192, 32768, 65536, 131072):
        for depth in (10, 30, 50, 70, 90):
            # Model holds 100% at 8K & 32K, drops at middle depths in 64K & collapses at 128K
            if ctx <= 32768:
                ok = True
            elif ctx == 65536:
                ok = depth in (10, 90)
            else:
                ok = False
            tasks.append({
                "task_id": f"p06_ctx{ctx}_d{depth}",
                "pillar": "p06",
                "target_tokens": ctx,
                "needle_depth_pct": depth,
                "pass_at_1": 1.0 if ok else 0.0,
                "ttft_s": 0.2 * (ctx / 8192),
                "peak_footprint_gb": 16.0 + (ctx / 32768) * 4.0,
            })
    ecl = build_ecl_analysis(tasks)
    assert ecl["ecl_90_tokens"] == 32768
    assert ecl["lost_in_the_middle_dip_pp"] > 0
    svg = render_ecl_svg_heatmap(ecl, title="Test ECL")
    ET.fromstring(svg)  # strictly valid XML

    rf = _write_res(tmp_path / "ecl" / "results.json", "test-model", tasks)
    out_d = tmp_path / "ecl_out"
    assert bench_cli.main(["ecl", "--from-results", str(rf), "--out-dir", str(out_d)]) == 0
    assert (out_d / "ecl_heatmap.svg").exists() and (out_d / "ecl_report.md").exists()


def test_id09_engine_micro_profiler_itl_thermal_cache_energy(tmp_path: pathlib.Path) -> None:
    """ID-09: ITL jitter, cold-vs-warm prefix cache speedup, thermal throttling drift & Joules/solved-task."""
    from bench_tc.analysis.micro_profiler import compute_micro_profile

    tasks = []
    for i in range(20):
        # First 10 tasks warm & fast (100 t/s), last 10 thermally throttled (75 t/s)
        tps = 100.0 if i < 10 else 75.0
        cached = 0.0 if i % 2 == 0 else 0.6
        ttft = 1.2 if cached == 0.0 else 0.3
        tasks.append({
            "task_id": f"p01_t{i:02d}",
            "pillar": "p01",
            "pass_at_1": 1.0 if i < 15 else 0.0,
            "decode_tps": tps,
            "ttft_s": ttft,
            "prefix_cache_hit_rate": cached,
            "itl_ms_p50": 10.0,
            "itl_ms_p95": 28.0,
            "itl_ms_p99": 45.0,
            "stutter_count": 1 if i == 5 else 0,
            "energy_joules": 30.0,
        })
    mp = compute_micro_profile(tasks)
    assert mp["thermal_drift_pct"] <= -15.0
    assert mp["thermal_throttled"] is True
    assert mp["prefix_cache_speedup_x"] >= 3.0
    assert mp["joules_per_solved_task"] == 40.0  # 600J / 15 solved
    assert mp["itl_ms_p99_median"] == 45.0

    rf = _write_res(tmp_path / "mp" / "results.json", "test-model", tasks)
    assert bench_cli.main(["micro-profile", str(rf)]) == 0


def test_id10_canary_gmr_memorization_detector(tmp_path: pathlib.Path) -> None:
    """ID-10: Generalization-to-Memorization Ratio (GMR) & flip-rate detection."""
    from bench_tc.analysis.canary import compute_gmr

    t_can = [{"task_id": f"p02_t{i}", "pillar": "p02", "pass_at_1": 1.0 if i < 10 else 0.0} for i in range(10)]
    t_mut = [{"task_id": f"p02_t{i}", "pillar": "p02", "pass_at_1": 1.0 if i < 5 else 0.0} for i in range(10)]
    gmr = compute_gmr(t_can, t_mut)
    assert gmr["gmr"] == 0.5
    assert gmr["flip_rate_pct"] == 50.0
    assert gmr["overfit_warning"] is True

    f1 = _write_res(tmp_path / "s42" / "results.json", "m", t_can, seed=42)
    f2 = _write_res(tmp_path / "s99" / "results.json", "m", t_mut, seed=99)
    out = tmp_path / "canary.md"
    assert bench_cli.main(["canary", "--canonical", str(f1), "--mutated", str(f2), "--out", str(out)]) == 0
    assert "Overfit" in out.read_text(encoding="utf-8") or "GMR" in out.read_text(encoding="utf-8")


def test_id15_signed_reproducible_bundle_and_tamper_detection(tmp_path: pathlib.Path) -> None:
    """ID-15: bench-tc bundle creates SHA-256 signed tarball; verify-bundle passes & catches tampering."""
    from bench_tc.core.bundles import create_bundle, verify_bundle

    # Use real task hashes from P02 seed=42 so official hash verification succeeds!
    p02_tasks = w1.PILLAR_REGISTRY["p02"](42)[:3]
    rows = [
        {"task_id": t.id, "pillar": t.pillar, "task_hash": t.task_hash(), "pass_at_1": 1.0, "estimated_cost_usd": 0.0}
        for t in p02_tasks
    ]
    run_dir = tmp_path / "run_bundle"
    _write_res(run_dir / "results.json", "qwen4-unbound", rows, seed=42)

    bundle_path = tmp_path / "run.bench-bundle.tar.gz"
    assert bench_cli.main(["bundle", str(run_dir), "--out", str(bundle_path)]) == 0
    assert bundle_path.exists()

    # Official verification must pass 100%
    v_ok = verify_bundle(bundle_path, verify_official_hashes=True)
    assert v_ok["valid"] is True and v_ok["hashes_verified"] == 3
    assert bench_cli.main(["verify-bundle", str(bundle_path)]) == 0

    # Tamper with task_hash inside results.json -> must be caught!
    tampered_dir = tmp_path / "run_tampered"
    rows_bad = [dict(rows[0], task_hash="deadbeef00000000")]
    _write_res(tampered_dir / "results.json", "qwen4-unbound", rows_bad, seed=42)
    bad_bundle = tmp_path / "tampered.bench-bundle.tar.gz"
    create_bundle(tampered_dir, bad_bundle)
    v_bad = verify_bundle(bad_bundle, verify_official_hashes=True)
    assert v_bad["valid"] is False and len(v_bad["hash_mismatches"]) == 1
