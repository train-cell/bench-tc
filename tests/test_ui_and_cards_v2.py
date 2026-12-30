"""Section D comprehensive tests: Editorial HTML, Speed UI, Social Cards v2, Share Pack, Server & Pages."""
from __future__ import annotations

import json
import pathlib
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

import pytest
from PIL import Image

from bench_tc import runner as w6
from bench_tc.reports.editorial_report import render_editorial_report_html
from bench_tc.reports.pages_builder import build_pages_site
from bench_tc.reports.server import create_runs_server
from bench_tc.reports.share_pack import build_share_pack, split_thread_posts
from bench_tc.reports.social_cards import (
    export_social_pack,
    render_speed_single_card,
    render_speed_versus_card,
    render_versus_battle_card,
    unique_short_names,
)
from bench_tc.reports.speed_report import render_speed_report_html


def _mk_model(name: str, scores: Dict[str, float], *, cost: float = 0.0, vram: float = 24.0, tps: float = 75.0, ttft: float = 0.35) -> Dict[str, Any]:
    tasks: List[Dict[str, Any]] = []
    for pid, val in scores.items():
        tasks.append({
            "task_id": f"{pid}_t01",
            "pillar": pid,
            "pass_at_1": val,
            "execution_status": "ok",
            "grade_status": "valid",
            "ttft_s": ttft,
            "decode_tps": tps,
            "peak_footprint_gb": vram,
            "estimated_cost_usd": cost,
            "failure_reason": "none" if val >= 1.0 else "wrong_answer",
            "details": "ok" if val >= 1.0 else "miss",
        })
    return {
        "model": name,
        "backend": "omlx" if cost == 0 else "frontier_openai",
        "summary": w6.compute_all_indices(tasks),
        "tasks": tasks,
    }


def test_unique_short_names_preserves_quant_suffixes() -> None:
    names = [
        "Qwen4-35B-A3B-Unbound-Instruct-oQ6e-mtp",
        "Qwen4-35B-A3B-Unbound-Instruct-oQ8e-mtp",
        "Qwen4-35B-A3B-Unbound-Instruct-Q4_K_M-mtp",
        "Qwen4-35B-A3B-Unbound-Instruct-v1.4-oQ6e",
        "Qwen4-35B-A3B-Unbound-Instruct-v2.0-oQ6e",
    ]
    aliases = unique_short_names(names, maxlen=24)
    assert len(set(aliases.values())) == len(names), f"Collision in aliases: {aliases}"
    for orig, short in aliases.items():
        assert len(short) <= 24, f"Too long: {short}"
    assert "oQ6e" in aliases[names[0]] and "oQ8e" in aliases[names[1]]


def test_editorial_report_and_speed_ui_zero_cdn_bilingual(tmp_path: pathlib.Path) -> None:
    m1 = _mk_model("Qwen4-35B-oQ6e", {f"p{i:02d}": 1.0 if i % 2 == 0 else 0.0 for i in range(1, 15)}, vram=22.4, tps=92.0)
    m2 = _mk_model("Qwen4-35B-oQ8e", {f"p{i:02d}": 1.0 if i % 2 == 0 else 0.0 for i in range(1, 15)}, vram=29.1, tps=74.0)
    html = render_editorial_report_html("run_editorial_test", [m1, m2], {"chip": "Apple M4 Max", "ram_gb": 128})
    # Editorial palette, bilingual data-en/data-el, zero external CDN links, N/A preserved for P15/P16
    assert "#fcfcf8" in html and "#142734" in html and "#00634f" in html and "#112e3e" in html
    assert "data-en=" in html and "data-el=" in html
    assert "https://cdn" not in html and "fonts.googleapis.com" not in html
    assert "na-pill" in html
    assert "<th>pass@k</th><th>pass^k</th>" in html
    # SPA must NOT invent "frontier" difficulty for unknown tasks!
    assert '"diff": "unknown"' in html or '"diff":"unknown"' in html

    # Speed HTML UI (canonical speed_suite schema)
    speed_doc = {
        "run_id": "spd_test",
        "speed_suite_version": "1.0.0",
        "model": "Qwen4-35B-oQ6e",
        "profile": "quick",
        "mode": "my-machine",
        "validity_status": "complete",
        "client_host": {"chip": "Apple M4 Max", "ram_gb": 128},
        "inference_host": {"engine": "omlx", "endpoint": "http://127.0.0.1:8000/v1"},
        "headline": {
            "ttft_p50_ms": 185.0,
            "per_request_decode_tps_p50": 88.4,
            "total_output_tps_max": 245.0,
            "goodput_rpm_max": 42.0,
            "peak_footprint_gb": 22.8,
        },
        "scenarios": [
            {
                "scenario": {"scenario_id": "short_qa_c1", "concurrency": 1, "category": "chat"},
                "status": "complete",
                "ttft_ms": {"p50": 140.0, "p95": 190.0},
                "decode_tps_exact": {"p50": 92.0},
                "decode_tps_proxy": {"p50": 91.0},
                "window_throughput": {"total_output_tps": 92.0, "goodput_rpm": 28.0},
                "resources": {"peak_footprint_gb": 22.0},
            },
            {
                "scenario": {"scenario_id": "short_qa_c4", "concurrency": 4, "category": "chat"},
                "status": "complete",
                "ttft_ms": {"p50": 260.0, "p95": 380.0},
                "decode_tps_exact": {"p50": 62.0},
                "decode_tps_proxy": {"p50": 61.5},
                "window_throughput": {"total_output_tps": 245.0, "goodput_rpm": 42.0},
                "resources": {"peak_footprint_gb": 22.8},
            },
        ],
    }
    sp_html = render_speed_report_html(speed_doc)
    assert "#fcfcf8" in sp_html and "data-en=" in sp_html and "data-el=" in sp_html
    assert "88.4" in sp_html and "245.0" in sp_html and "short_qa_c4" in sp_html
    assert "https://cdn" not in sp_html


def test_social_cards_v2_honest_verdict_local_swap_pagination_and_bounds(tmp_path: pathlib.Path) -> None:
    # 1. Exact tie -> MUST NOT print fake "WINNER" badge on battle card!
    tie_scores = {f"p{i:02d}": 1.0 if i <= 8 else 0.0 for i in range(1, 17)}
    ma = _mk_model("Qwen4-35B-A3B-Unbound-oQ6e-mtp", tie_scores, cost=0.0, vram=22.4, tps=94.0)
    mb = _mk_model("Qwen4-35B-A3B-Unbound-oQ8e-mtp", tie_scores, cost=0.0, vram=28.8, tps=76.0)
    doc_tie = {"run_id": "tie_run", "version": "6.0.0", "seed": 42, "hardware": {"chip": "Apple M4 Max", "ram_gb": 128}, "models": [ma, mb]}
    p_tie = tmp_path / "tie.json"
    p_tie.write_text(json.dumps(doc_tie), encoding="utf-8")

    layout_rep: Dict[str, Any] = {}
    battle_files = render_versus_battle_card(doc_tie, ma, mb, tmp_path / "battle", theme="dark", aspect="16x9", formats=("png", "svg"), layout_reports=layout_rep)
    svg_txt = (tmp_path / "battle.svg").read_text(encoding="utf-8")
    assert "UNCERTAIN" in svg_txt
    assert ">WINNER<" not in svg_txt
    assert (tmp_path / "battle.alt.txt").exists()
    assert layout_rep["battle"]["out_of_bounds"] == []

    # 2. Local $0 pack -> card_3_pareto swaps Cost for Peak Memory + emits 3 editorial slides + .alt.txt
    pack = export_social_pack(p_tie, tmp_path / "social_tie", theme="dark", aspect="carousel", formats=("png", "svg"))
    assert len(pack["files"]) == 10
    assert len(pack["editorial_slides"]) == 6  # 3 slides x (png, svg)
    assert len(pack["alt_files"]) >= 8
    pareto_svg = (tmp_path / "social_tie" / "card_3_pareto.svg").read_text(encoding="utf-8")
    assert "Peak Memory" in pareto_svg
    # Check signature palette #101f2a in SVG
    assert "#101f2a" in pareto_svg
    for card_name, rep in pack["layout_verification"].items():
        assert rep["out_of_bounds"] == [], f"Out of bounds labels in {card_name}: {rep['out_of_bounds']}"

    # 3. 7-model & 20-model pagination check (>5 models -> emits paginated page 2+ without breaking `files` == 10)
    models_7 = [
        _mk_model(f"Qwen4-35B-Variant-{i:02d}-oQ{4 + (i % 4)}e", {f"p{p:02d}": 1.0 if p <= (16 - i) else 0.0 for p in range(1, 15)}, cost=0.0, vram=18.0 + i * 2.0, tps=110.0 - i * 8.0)
        for i in range(7)
    ]
    p7 = tmp_path / "seven.json"
    p7.write_text(json.dumps({"run_id": "seven", "version": "6.0.0", "seed": 42, "models": models_7}), encoding="utf-8")
    pack7 = export_social_pack(p7, tmp_path / "social_7", theme="dark", aspect="16x9", formats=("png", "svg"))
    assert len(pack7["files"]) == 10
    assert len(pack7["paginated_files"]) == 2  # page 2 png + svg
    # Heatmap must distinguish N/A (P15/P16 missing above!)
    hm_svg = (tmp_path / "social_7" / "card_4_pillar_heatmap.svg").read_text(encoding="utf-8")
    assert "N/A" in hm_svg
    for card_name, rep in pack7["layout_verification"].items():
        assert rep["out_of_bounds"] == [], f"7-model out of bounds in {card_name}: {rep['out_of_bounds']}"


def test_speed_cards_and_incompatible_refusal(tmp_path: pathlib.Path) -> None:
    spd_a = {
        "protocol_version": "2.0.0",
        "model": "Qwen4-35B-oQ6e",
        "hardware": {"chip": "Apple M4 Max"},
        "runtime": {"engine": "omlx"},
        "aggregates": {"ttft_p50_ms": 150.0, "decode_tps_p50": 95.0, "total_tps_max": 260.0, "goodput_pct": 98.0},
        "scenarios": [{"scenario_id": "s1", "status": "ok", "decode_tps_p50": 95.0, "total_tps": 95.0}],
    }
    spd_b_ok = {
        "protocol_version": "2.0.0",
        "model": "Qwen4-35B-oQ8e",
        "hardware": {"chip": "Apple M4 Max"},
        "runtime": {"engine": "omlx"},
        "aggregates": {"ttft_p50_ms": 190.0, "decode_tps_p50": 72.0, "total_tps_max": 198.0, "goodput_pct": 91.0},
        "scenarios": [{"scenario_id": "s1", "status": "ok", "decode_tps_p50": 72.0, "total_tps": 72.0}],
    }
    spd_b_bad = {
        "protocol_version": "2.0.0",
        "model": "Other-GPU-Model",
        "hardware": {"chip": "NVIDIA H100"},
        "runtime": {"engine": "vllm"},
        "aggregates": {"ttft_p50_ms": 90.0, "decode_tps_p50": 150.0, "total_tps_max": 400.0, "goodput_pct": 100.0},
        "scenarios": [{"scenario_id": "s1", "status": "ok", "decode_tps_p50": 150.0, "total_tps": 150.0}],
    }

    lr: Dict[str, Any] = {}
    f_single = render_speed_single_card(spd_a, tmp_path / "spd_single", layout_reports=lr)
    assert len(f_single) == 2 and (tmp_path / "spd_single.alt.txt").exists()
    with Image.open(tmp_path / "spd_single.png") as im:
        assert im.size == (1600, 900)
    assert lr["spd_single"]["out_of_bounds"] == []

    render_speed_versus_card(spd_a, spd_b_ok, tmp_path / "spd_h2h_ok", layout_reports=lr)
    assert "INCOMPATIBLE" not in (tmp_path / "spd_h2h_ok.svg").read_text(encoding="utf-8")

    render_speed_versus_card(spd_a, spd_b_bad, tmp_path / "spd_h2h_bad", layout_reports=lr)
    bad_svg = (tmp_path / "spd_h2h_bad.svg").read_text(encoding="utf-8")
    assert "INCOMPATIBLE SPEED RUNS" in bad_svg
    ET.parse(tmp_path / "spd_h2h_bad.svg")


def test_share_pack_one_task_no_fake_16_pillars_and_280_thread_split(tmp_path: pathlib.Path) -> None:
    one_task = _mk_model("tiny-local-model", {"p01": 1.0}, cost=0.0, vram=8.0, tps=120.0)
    p1 = tmp_path / "one.json"
    p1.write_text(json.dumps({"run_id": "one_task", "version": "6.0.0", "seed": 42, "models": [one_task]}), encoding="utf-8")
    sp = build_share_pack(p1, out_dir=tmp_path / "sp")
    tweet = (tmp_path / "sp" / "x_post.txt").read_text(encoding="utf-8").strip()
    thread = (tmp_path / "sp" / "x_thread.txt").read_text(encoding="utf-8")
    assert len(tweet) <= 280
    assert "16 pillars" not in tweet and "16 pillars" not in thread
    assert "1/16" in tweet or "1 pillar" in tweet
    # Every post in split_thread_posts must strictly satisfy <= 280 chars
    posts = split_thread_posts(["Short post", "Word " * 120, "Reproduce: bench-tc run --seed 42"])
    assert len(posts) >= 4
    for post in posts:
        assert len(post) <= 280, f"Thread post exceeded 280 chars ({len(post)}): {post}"


def test_server_loopback_guard_and_pages_legacy_separation(tmp_path: pathlib.Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    with pytest.raises(ValueError, match="non-loopback"):
        create_runs_server(runs_dir, host="0.0.0.0", port=0)

    bdir = tmp_path / "baselines"
    bdir.mkdir()
    m_cur = _mk_model("v6-model", {"p01": 1.0, "p09": 1.0})
    m_leg = _mk_model("legacy-v4-model", {"p01": 0.5})
    (bdir / "cur.json").write_text(json.dumps({"run_id": "cur", "protocol_version": "2.0.0", "version": "6.0.0", "models": [m_cur]}), encoding="utf-8")
    (bdir / "old.json").write_text(json.dumps({"run_id": "old", "version": "4.0.0", "models": [m_leg]}), encoding="utf-8")
    info = build_pages_site(bdir, tmp_path / "site")
    html = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "v6-model" in html and "legacy-v4-model" in html
    assert "Legacy Archive" in html or "legacy" in html.lower()
    assert info["models_count"] == 2


def test_social_cards_v2_greek_editorial_decision_and_all_aspects_zero_overlap(tmp_path: pathlib.Path) -> None:
    """Verify full-bleed iconic editorial slides (EL & EN) have zero overlaps/oob across all 3 aspects."""
    # Construct a realistic near-tie where CI includes zero
    scores_a = {f"p{i:02d}": 1.0 if i % 3 != 0 else 0.0 for i in range(1, 17)}
    scores_b = dict(scores_a)
    scores_b["p03"] = 1.0
    scores_b["p01"] = 0.0
    ma = _mk_model("Qwen4-35B-Unbound", scores_a, cost=0.0, vram=22.4, tps=88.0)
    mb = _mk_model("Qwen4-35B-Unbound-v20", scores_b, cost=0.0, vram=22.6, tps=90.0)
    doc = {"run_id": "el_test", "version": "6.0.0", "seed": 42, "models": [mb, ma]}
    p_doc = tmp_path / "el_test.json"
    p_doc.write_text(json.dumps(doc), encoding="utf-8")

    for lang in ("el", "en"):
        for aspect in ("carousel", "16x9", "square"):
            pack = export_social_pack(p_doc, tmp_path / f"pack_{aspect}_{lang}", aspect=aspect, lang=lang, formats=("png", "svg"))
            assert pack["lang"] == lang
            assert len(pack["editorial_slides"]) == 6
            s1_svg = (tmp_path / f"pack_{aspect}_{lang}" / "slides" / "slide_1_decision.svg").read_text(encoding="utf-8")
            if lang == "el":
                assert "Διαφορά στο Composite" in s1_svg
            else:
                assert "Composite difference" in s1_svg
            for cname, rep in pack["layout_verification"].items():
                assert rep["out_of_bounds"] == [], f"{aspect}/{lang}/{cname} oob: {rep['out_of_bounds']}"
                assert rep["overlaps"] == [], f"{aspect}/{lang}/{cname} overlaps: {rep['overlaps']}"


def test_editorial_report_disagreement_and_speed_sla_best_banner() -> None:
    m1 = _mk_model("Model-A", {f"p{i:02d}": 1.0 if i <= 10 else 0.0 for i in range(1, 17)}, vram=20.0, tps=90.0)
    m2 = _mk_model("Model-B", {f"p{i:02d}": 1.0 if i >= 5 else 0.0 for i in range(1, 17)}, vram=24.0, tps=75.0)
    html = render_editorial_report_html("run_dis", [m1, m2], {"chip": "Apple M4 Max", "ram_gb": 128})
    assert "PAIRED TASK DISAGREEMENTS" in html
    assert "Latency Tail (p50/p95)" in html

    speed_doc = {
        "run_id": "spd_sla",
        "speed_suite_version": "1.0.0",
        "model": "Local-Model",
        "quantization": "oQ6e",
        "profile": "quick",
        "mode": "my-machine",
        "validity_status": "complete",
        "client_host": {"chip": "Apple M4 Max", "unified_memory_gb": 128},
        "inference_host": {"engine": "omlx"},
        "headline": {"ttft_p50_ms": 140.0, "per_request_decode_tps_p50": 88.0, "peak_total_throughput_tps": 220.0, "goodput_rpm_median": 35.0},
        "scenarios": [
            {"scenario": {"scenario_id": "chat_c1", "concurrency": 1}, "status": "complete", "ttft_ms": {"p50": 120.0, "p95": 160.0, "n": 5}, "decode_tps_exact": {"p50": 88.0}, "window_throughput": {"total_output_tps": 88.0, "goodput_rpm": 35.0, "error_rate_pct": 0.0}},
        ],
    }
    sp_html = render_speed_report_html(speed_doc)
    assert 'id="slaBest"' in sp_html
    assert "quant=oQ6e" in sp_html
    assert "backend=omlx" in sp_html
