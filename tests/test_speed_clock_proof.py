"""Clock-proof and SSE timing contract tests for bench-tc local speed measurement."""
from __future__ import annotations

import json
import pytest

from bench_tc.core.telemetry import (
    FakeMonotonicClock,
    ScriptedHTTPStreamServer,
    ScriptedSSEChunk,
    compute_window_throughput,
    consume_non_streaming_response,
    measure_harness_overhead,
    run_inprocess_scripted_stream,
    stream_openai_http_request,
)


def _sse_line(payload: dict) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def test_fake_clock_exact_ttft_itl_decode_and_e2e():
    """Exact clock proof: 0 send, 20ms keepalive, 100ms tok1, 150/200/250/300ms tok2..5."""
    chunks = [
        ScriptedSSEChunk(20.0, b": keepalive\n\n"),
        ScriptedSSEChunk(20.0, _sse_line({"choices": [{"delta": {"role": "assistant"}}]})),
        ScriptedSSEChunk(25.0, _sse_line({"choices": [{"delta": {"content": ""}}]})),
        ScriptedSSEChunk(100.0, _sse_line({"choices": [{"delta": {"content": "One"}}]})),
        ScriptedSSEChunk(150.0, _sse_line({"choices": [{"delta": {"content": " two"}}]})),
        ScriptedSSEChunk(200.0, _sse_line({"choices": [{"delta": {"content": " three"}}]})),
        ScriptedSSEChunk(250.0, _sse_line({"choices": [{"delta": {"content": " four"}}]})),
        ScriptedSSEChunk(300.0, _sse_line({"choices": [{"delta": {"content": " five"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}})),
        ScriptedSSEChunk(300.0, b"data: [DONE]\n\n"),
    ]
    rec = run_inprocess_scripted_stream(chunks, clock=FakeMonotonicClock(), request_id="proof-1", scenario_id="clock_proof")
    assert rec.status == "ok"
    assert rec.ttft_ms == pytest.approx(100.0, abs=1e-4)
    assert rec.ttft_first_visible_text_ms == pytest.approx(100.0, abs=1e-4)
    assert rec.tpot_ms == pytest.approx(50.0, abs=1e-4)
    assert rec.itl_ms == [pytest.approx(50.0, abs=1e-4)] * 4
    assert rec.decode_precision == "exact_per_token"
    assert rec.decode_tps == pytest.approx(20.0, abs=1e-4)
    assert rec.e2e_content_ms == pytest.approx(300.0, abs=1e-4)
    assert rec.e2e_stream_ms == pytest.approx(300.0, abs=1e-4)
    assert rec.tokens_per_e2e_s == pytest.approx(5.0 / 0.3, abs=1e-3)
    assert rec.token_sources["input"] == "server_usage"
    assert rec.token_sources["output"] == "server_usage"
    assert rec.content == "One two three four five"


def test_window_throughput_two_concurrent_100_tok_in_2s():
    """2 concurrent requests × 100 tokens in 2.0 s window => 100.0 tok/s total throughput."""
    r1 = consume_non_streaming_response(
        {"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 100}},
        request_id="c1", scenario_id="conc2",
        t_scheduled_ns=0, t_send_ns=0, t_end_ns=2_000_000_000,
    )
    r2 = consume_non_streaming_response(
        {"choices": [{"message": {"content": "b"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 100}},
        request_id="c2", scenario_id="conc2",
        t_scheduled_ns=0, t_send_ns=0, t_end_ns=2_000_000_000,
    )
    win = compute_window_throughput([r1, r2])
    assert win["window_wall_s"] == pytest.approx(2.0, abs=1e-4)
    assert win["total_output_tokens"] == 200
    assert win["total_output_tps"] == pytest.approx(100.0, abs=1e-3)
    assert win["goodput_rpm"] == pytest.approx(60.0, abs=1e-3)


def test_window_throughput_overlapping_unequal_calls():
    """Overlapping calls [0..1s, 40 tok] and [0.5..2.5s, 60 tok] => 100 / 2.5 = 40.0 tok/s; steady-state overlap [0.5..1.0s] = (20+15)/0.5 = 70.0 tok/s."""
    r1 = consume_non_streaming_response(
        {"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 40}},
        request_id="u1", scenario_id="overlap",
        t_scheduled_ns=0, t_send_ns=0, t_end_ns=1_000_000_000,
    )
    r2 = consume_non_streaming_response(
        {"choices": [{"message": {"content": "b"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 60}},
        request_id="u2", scenario_id="overlap",
        t_scheduled_ns=500_000_000, t_send_ns=500_000_000, t_end_ns=2_500_000_000,
    )
    win = compute_window_throughput([r1, r2])
    assert win["window_wall_s"] == pytest.approx(2.5, abs=1e-4)
    assert win["total_output_tps"] == pytest.approx(40.0, abs=1e-3)
    assert win["overlap_steady_tps"] == pytest.approx(70.0, abs=1e-2)


def test_split_utf8_greek_across_sse_chunks():
    """Greek UTF-8 multi-byte characters split mid-byte across TCP/SSE chunks decode intact."""
    full_line = _sse_line({"choices": [{"delta": {"content": "Αθήνα 2026"}}]})
    idx = full_line.index("Α".encode("utf-8")) + 1
    part1, part2 = full_line[:idx], full_line[idx:]
    chunks = [
        ScriptedSSEChunk(40.0, part1),
        ScriptedSSEChunk(50.0, part2),
        ScriptedSSEChunk(100.0, _sse_line({"choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}})),
        ScriptedSSEChunk(100.0, b"data: [DONE]\n\n"),
    ]
    rec = run_inprocess_scripted_stream(chunks, clock=FakeMonotonicClock(), request_id="utf8-1", scenario_id="utf8")
    assert rec.status == "ok"
    assert rec.content == "Αθήνα 2026!"
    assert rec.ttft_ms == pytest.approx(50.0, abs=1e-4)


def test_batched_multi_token_chunk_marks_proxy():
    """When server emits 10 completion tokens inside only 2 SSE chunks, decode MUST be labeled batched_proxy."""
    chunks = [
        ScriptedSSEChunk(100.0, _sse_line({"choices": [{"delta": {"content": "Alpha beta gamma delta epsilon"}}]})),
        ScriptedSSEChunk(200.0, _sse_line({"choices": [{"delta": {"content": " zeta eta theta iota kappa"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}})),
        ScriptedSSEChunk(200.0, b"data: [DONE]\n\n"),
    ]
    rec = run_inprocess_scripted_stream(chunks, clock=FakeMonotonicClock(), request_id="batch-1", scenario_id="batch")
    assert rec.decode_precision == "chunk_batched_proxy"
    assert rec.decode_tps is None
    assert rec.decode_tps_proxy == pytest.approx(90.0, abs=1e-3)


def test_reasoning_first_vs_visible_and_delayed_usage():
    """Reasoning triggers ttft_ms before visible text; delayed usage extends e2e_stream_ms but NOT e2e_content_ms."""
    chunks = [
        ScriptedSSEChunk(80.0, _sse_line({"choices": [{"delta": {"reasoning_content": "step 1"}}]})),
        ScriptedSSEChunk(120.0, _sse_line({"choices": [{"delta": {"reasoning_content": " step 2"}}]})),
        ScriptedSSEChunk(160.0, _sse_line({"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]})),
        ScriptedSSEChunk(220.0, _sse_line({"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 2}}})),
        ScriptedSSEChunk(220.0, b"data: [DONE]\n\n"),
    ]
    rec = run_inprocess_scripted_stream(chunks, clock=FakeMonotonicClock(), request_id="r-1", scenario_id="reason")
    assert rec.ttft_ms == pytest.approx(80.0, abs=1e-4)
    assert rec.ttft_first_visible_text_ms == pytest.approx(160.0, abs=1e-4)
    assert rec.e2e_content_ms == pytest.approx(160.0, abs=1e-4)
    assert rec.e2e_stream_ms == pytest.approx(220.0, abs=1e-4)
    assert rec.reasoning_tokens == 2
    assert rec.visible_tokens == 1


def test_tool_only_stream_triggers_ttft_tool():
    chunks = [
        ScriptedSSEChunk(60.0, _sse_line({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "get_weather", "arguments": "{\"city\":"}}]}}]})),
        ScriptedSSEChunk(110.0, _sse_line({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"Athens\"}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 25, "completion_tokens": 2}})),
        ScriptedSSEChunk(110.0, b"data: [DONE]\n\n"),
    ]
    rec = run_inprocess_scripted_stream(chunks, clock=FakeMonotonicClock(), request_id="tool-1", scenario_id="tool")
    assert rec.ttft_ms == pytest.approx(60.0, abs=1e-4)
    assert rec.ttft_first_tool_action_ms == pytest.approx(60.0, abs=1e-4)
    assert rec.ttft_first_visible_text_ms is None
    assert rec.tool_calls[0]["function"]["name"] == "get_weather"
    assert rec.tool_calls[0]["function"]["arguments"] == '{"city":"Athens"}'


def test_edge_cases_disconnect_timeout_cancel_zero_output_and_non_streaming():
    # Disconnect mid-stream (no [DONE] and no finish_reason)
    rec_disc = run_inprocess_scripted_stream(
        [ScriptedSSEChunk(50.0, _sse_line({"choices": [{"delta": {"content": "hel"}}]}))],
        clock=FakeMonotonicClock(), request_id="disc-1", scenario_id="edge",
    )
    assert rec_disc.status == "disconnected"

    # Timeout mid-stream
    rec_to = run_inprocess_scripted_stream(
        [ScriptedSSEChunk(50.0, _sse_line({"choices": [{"delta": {"content": "hel"}}]}))],
        clock=FakeMonotonicClock(), request_id="to-1", scenario_id="edge",
        raise_at_end=TimeoutError("read timed out"),
    )
    assert rec_to.status == "timeout"

    # Cancelled stream
    rec_cancel = run_inprocess_scripted_stream(
        [ScriptedSSEChunk(50.0, _sse_line({"choices": [{"delta": {"content": "hel"}}]}))],
        clock=FakeMonotonicClock(), request_id="can-1", scenario_id="edge",
        raise_at_end=KeyboardInterrupt(),
    )
    assert rec_cancel.status == "cancelled"

    # Zero-output stream
    rec_zero = run_inprocess_scripted_stream(
        [
            ScriptedSSEChunk(30.0, _sse_line({"choices": [{"delta": {"role": "assistant"}}]})),
            ScriptedSSEChunk(60.0, _sse_line({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 0}})),
            ScriptedSSEChunk(60.0, b"data: [DONE]\n\n"),
        ],
        clock=FakeMonotonicClock(), request_id="zero-1", scenario_id="edge",
    )
    assert rec_zero.status == "ok"
    assert rec_zero.ttft_ms is None
    assert rec_zero.decode_tps is None

    # Non-streaming response MUST leave ttft_ms as None
    rec_ns = consume_non_streaming_response(
        {"choices": [{"message": {"content": "Hello world"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        request_id="ns-1", scenario_id="edge",
        t_scheduled_ns=0, t_send_ns=0, t_end_ns=500_000_000,
    )
    assert rec_ns.streamed is False
    assert rec_ns.ttft_ms is None
    assert rec_ns.decode_tps is None
    assert rec_ns.decode_precision == "non_streaming_proxy"
    assert rec_ns.tokens_per_e2e_s == pytest.approx(4.0, abs=1e-3)


def test_real_loopback_scripted_http_sse_server_or_fallback():
    """Real localhost HTTP SSE server proving monotonic client timing end-to-end."""
    chunks_spec = [
        (0.005, b": keepalive\n\n"),
        (0.035, _sse_line({"choices": [{"delta": {"content": "T1"}}]})),
        (0.060, _sse_line({"choices": [{"delta": {"content": " T2"}}]})),
        (0.085, _sse_line({"choices": [{"delta": {"content": " T3"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 12, "completion_tokens": 3}})),
        (0.085, b"data: [DONE]\n\n"),
    ]
    try:
        with ScriptedHTTPStreamServer(lambda _req: (200, chunks_spec)) as srv:
            rec = stream_openai_http_request(
                base_url=srv.base_url,
                api_key="",
                model="test-local-model",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=16,
                request_id="http-1",
                scenario_id="http_sse",
            )
    except PermissionError:
        rec = run_inprocess_scripted_stream(
            [ScriptedSSEChunk(t * 1000.0, b) for t, b in chunks_spec],
            clock=FakeMonotonicClock(), request_id="http-fallback", scenario_id="http_sse",
        )

    assert rec.status == "ok"
    assert rec.ttft_ms is not None and 25.0 <= rec.ttft_ms <= 250.0
    assert rec.decode_tps is not None and rec.decode_tps > 0.0
    assert rec.content == "T1 T2 T3"


def test_harness_overhead_is_negligible():
    ov = measure_harness_overhead(repeats=7)
    assert ov["added_overhead_ms"] < 25.0
    assert ov["per_token_overhead_us"] < 500.0
