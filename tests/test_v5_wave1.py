"""TDD acceptance tests for Wave 1 (ID-03, ID-05a, ID-24, ID-25, ID-28)."""
from __future__ import annotations

import http.server
import json
import pathlib
import threading
from typing import Any, Dict

import pytest

from bench_tc import cli as bench_cli
from bench_tc import runner as w6
from bench_tc.core import engine as w1
from bench_tc.pillars import tier_a_coding as w3
from bench_tc.agents import envs_p12_p16 as w5


def test_id05a_100_percent_true_seed_variation() -> None:
    """ID-05a: All 267/267 tasks must vary their actual content hash between seed 42 and seed 99."""
    h42 = {t.id: t.task_hash() for pid in (*w3.TIER_A_PILLARS, "p15") for t in w1.PILLAR_REGISTRY[pid](42)}
    h99 = {t.id: t.task_hash() for pid in (*w3.TIER_A_PILLARS, "p15") for t in w1.PILLAR_REGISTRY[pid](99)}
    same_ac = [k for k in h42 if h42[k] == h99[k]]
    assert same_ac == [], f"Static Tier A+C tasks between seed 42 and 99: {same_ac}"

    b42 = {sp["id"]: (sp["env_factory"]().reset(42), sp["oracle_steps"], sp["oracle_final"]) for pid, fn in w5.TIER_B_BUILDERS.items() for sp in fn(42)}
    b99 = {sp["id"]: (sp["env_factory"]().reset(99), sp["oracle_steps"], sp["oracle_final"]) for pid, fn in w5.TIER_B_BUILDERS.items() for sp in fn(99)}
    same_b = [k for k in b42 if b42[k] == b99[k]]
    assert same_b == [], f"Static Tier B tasks between seed 42 and 99: {same_b}"


def test_id28_weekly_seed_resolution() -> None:
    """ID-28: --seed weekly and --seed YYYY-Www resolve deterministically."""
    from bench_tc.core.engine import resolve_seed

    s_num, lbl_num = resolve_seed("42")
    assert s_num == 42 and lbl_num == "42"

    s_w50_a, lbl_w50 = resolve_seed("2026-W50")
    s_w50_b, _ = resolve_seed("2026-W50")
    s_w51, lbl_w51 = resolve_seed("2026-W51")
    assert s_w50_a == s_w50_b
    assert s_w50_a != s_w51
    assert "2026-W50" in lbl_w50 and "2026-W51" in lbl_w51

    s_wk, lbl_wk = resolve_seed("weekly")
    assert isinstance(s_wk, int) and s_wk > 0
    assert "-W" in lbl_wk

    # CLI accepts --seed weekly on dry-run
    assert bench_cli.main(["run", "--models", "gpt-5.2", "--profile", "quick", "--seed", "weekly", "--dry-run"]) == 0


def test_id25_domain_presets() -> None:
    """ID-25: Built-in domain presets resolve cleanly and work with --preset."""
    from bench_tc.core.engine import resolve_preset

    for name in ("coding", "agentic", "reasoning", "long-context", "greek", "local-assistant"):
        spec = resolve_preset(name)
        assert spec["pillars"], f"Preset {name} has no pillars"
        assert spec["description"]

    assert "p01" in resolve_preset("coding")["pillars"]
    assert "p09" in resolve_preset("coding")["pillars"]
    assert "p08" in resolve_preset("greek")["pillars"]
    assert bench_cli.main(["run", "--models", "gpt-5.2", "--preset", "coding", "--dry-run"]) == 0


def test_id24_auto_model_and_hardware_fingerprinting() -> None:
    """ID-24: Automatic extraction of quant, params, MoE, engine, and hardware label."""
    from bench_tc.core.hardware import fingerprint_model_metadata

    fp1 = fingerprint_model_metadata(
        "Qwen4-35B-A3B-oQ6e-mtp",
        backend="omlx",
        base_url="http://127.0.0.1:8000/v1",
        hw={"chip": "Apple M5 Max", "ram_gb": 128.0, "os_name": "darwin"},
    )
    assert fp1["params"] == "35B"
    assert fp1["active_params"] == "3B"
    assert fp1["is_moe"] is True
    assert "Q6" in fp1["quantization"].upper()
    assert fp1["engine"] == "oMLX"
    assert "Apple M5 Max" in fp1["hardware_label"]

    fp2 = fingerprint_model_metadata(
        "DaisyRose-27B-MLX-6bit",
        backend="omlx",
        base_url="http://127.0.0.1:8000/v1",
        hw={"chip": "Apple M5 Max", "ram_gb": 128.0, "os_name": "darwin"},
    )
    assert fp2["params"] == "27B"
    assert fp2["is_moe"] is False
    assert "6-bit" in fp2["quantization"].lower() or "6bit" in fp2["quantization"].lower()

    fp3 = fingerprint_model_metadata(
        "claude-sonnet-4-5",
        backend="frontier_anthropic",
        base_url="https://api.anthropic.com/v1",
        hw={"chip": "Linux x86_64", "ram_gb": 64.0, "os_name": "linux"},
    )
    assert fp3["engine"] == "Anthropic API"
    assert fp3["quantization"] == "cloud-api"


def test_id03_unbiased_pass_at_k_and_sse_streaming_and_atomic_checkpoint(tmp_path: pathlib.Path) -> None:
    """ID-03: Unbiased pass@k, true SSE streaming for Anthropic & Gemini, atomic checkpointing & progress."""
    from bench_tc.core.stats import estimate_pass_at_k
    from bench_tc.runner import CheckpointStore, ProgressTracker

    # 1. Exact unbiased pass@k values (Chen et al. 2021)
    assert estimate_pass_at_k(5, 0, 1) == 0.0
    assert estimate_pass_at_k(5, 5, 1) == 1.0
    assert abs(estimate_pass_at_k(5, 1, 1) - 0.2) < 1e-9
    assert abs(estimate_pass_at_k(5, 1, 5) - 1.0) < 1e-9
    assert abs(estimate_pass_at_k(5, 2, 2) - 0.7) < 1e-9

    # 2. True SSE streaming on mock Anthropic Messages & Gemini streamGenerateContent
    class _SSEHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            if "/messages" in self.path and payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [
                    ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 100}}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "step 1"}}),
                    ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "FINAL_ANSWER: "}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "42"}}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 24}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                for ev, data in events:
                    self.wfile.write(f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            elif "streamGenerateContent" in self.path:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"candidates": [{"content": {"parts": [{"text": "FINAL_ANSWER: "}]}}]},
                    {
                        "candidates": [{"content": {"parts": [{"text": "42"}]}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 16},
                    },
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            else:
                self.send_response(400)
                self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}/v1"
        c_ant = w1.OpenAICompatClient(base_url=base, api_key="ant-key", protocol="anthropic")
        r_ant, t_ant = c_ant.chat("claude-sonnet-4-5", [{"role": "user", "content": "hi"}], stream=True, sample_memory=False)
        assert r_ant["error"] is None
        assert r_ant["content"] == "FINAL_ANSWER: 42"
        assert r_ant["reasoning"] == "step 1"
        assert t_ant.prompt_tokens == 100 and t_ant.completion_tokens == 24
        assert t_ant.ttft_s > 0.0 and t_ant.decode_tps > 0.0

        c_gem = w1.OpenAICompatClient(base_url=base, api_key="gem-key", protocol="gemini")
        r_gem, t_gem = c_gem.chat("gemini-2.5-pro", [{"role": "user", "content": "hi"}], stream=True, sample_memory=False)
        assert r_gem["error"] is None
        assert r_gem["content"] == "FINAL_ANSWER: 42"
        assert t_gem.prompt_tokens == 80 and t_gem.completion_tokens == 16
        assert t_gem.ttft_s > 0.0 and t_gem.decode_tps > 0.0
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Atomic checkpointing + reload
    ck = CheckpointStore(tmp_path / "checkpoint.jsonl")
    ck.append("model-X", {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "estimated_cost_usd": 0.01})
    ck.append("model-X", {"task_id": "p01_lcb_02", "pillar": "p01", "pass_at_1": 0.0, "estimated_cost_usd": 0.02})
    loaded = CheckpointStore(tmp_path / "checkpoint.jsonl").load_for_model("model-X")
    assert set(loaded.keys()) == {"p01_lcb_01", "p01_lcb_02"}
    assert loaded["p01_lcb_01"]["pass_at_1"] == 1.0

    # 4. ProgressTracker formats cleanly
    pt = ProgressTracker(total=10, model="model-X", enabled=False)
    line = pt.record(passed=True, pillar="p01", decode_tps=85.0, cost_usd=0.01)
    assert "1/10" in line and "100.0%" in line and "p01" in line
