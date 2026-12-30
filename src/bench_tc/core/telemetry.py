"""
Precision Monotonic-Clock Streaming Telemetry & Proof Engine (bench-tc v2).

Implements the exact measurement contract across CLI, JSON, and UI:
  - Injectable monotonic clock (`clock_ns: () -> int`, defaults to `time.perf_counter_ns`).
  - Strictly ignores SSE comments/keepalives, HTTP headers, role-only deltas, empty
    content deltas, and final usage-only chunks when stamping TTFT and token gaps.
  - Handles split multi-byte UTF-8 sequences cleanly across chunk boundaries via
    `codecs.getincrementaldecoder("utf-8")`.
  - Records distinct milestones:
      * `ttft_ms` (first real token of any substantive output: visible, reasoning, or tool)
      * `ttft_first_content_ms` (first substantive streamed payload)
      * `ttft_first_visible_text_ms` (first non-empty visible text token)
      * `ttft_first_tool_action_ms` (first tool_call delta)
      * `e2e_content_ms` (last substantive content delta - send)
      * `e2e_stream_ms` (stream completion / `[DONE]` - send)
      * `grading_overhead_ms` (measured strictly outside the inference window!)
  - Decode rate (`decode_tps`):
      * Exact `(N - 1) / (t_last_content - t_first_real_token)` ONLY when N >= 2 AND
        token boundaries are verified (`token_boundaries_verified=True`, i.e., 1 token/chunk).
      * When chunks are batched (>1 token per chunk), usage missing, hidden tokens, or
        N <= 1: `decode_tps = None` (exact) and separate explicitly named `decode_tps_proxy`
        with `decode_precision` tag.
      * Separate `tokens_per_e2e_s = output_tokens / (e2e_stream_ms / 1000)`.
  - Prefill rate:
      * `prefill_tps_engine`: ONLY from server-reported prompt eval time when present.
      * `prefill_tps_client_proxy`: `prompt_tokens / (ttft_ms / 1000)` explicitly labeled proxy.
  - ITL vs Inter-Chunk Latency:
      * `itl_ms`: ONLY populated when per-token boundaries are verified; otherwise
        recorded as `inter_chunk_latency_ms`!
  - Token sources tracked SEPARATELY for input, output, cached, reasoning, visible.
  - Concurrent window throughput: total output tokens divided by common wall window
    (with overlap-aware fractional attribution for unequal overlapping calls; NEVER
    summing per-request rates!).
  - Includes `FakeMonotonicClock`, `ScriptedSSEEvent`, `InProcessScriptedTransport`,
    and `ScriptedHTTPStreamServer` for deterministic clock-proof tests.
"""
from __future__ import annotations

import codecs
import dataclasses
import http.server
import json
import math
import statistics
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


class FakeMonotonicClock:
    """Deterministic nanosecond monotonic clock for verifying exact TTFT/ITL/decode math."""

    def __init__(self, start_ms: float = 0.0) -> None:
        self._now_ns = int(round(start_ms * 1_000_000))

    def now_ns(self) -> int:
        return self._now_ns

    def set_ms(self, ms: float) -> None:
        target = int(round(ms * 1_000_000))
        if target < self._now_ns:
            raise ValueError(f"Monotonic clock cannot move backwards ({target} < {self._now_ns})")
        self._now_ns = target

    def advance_ms(self, delta_ms: float) -> None:
        if delta_ms < 0:
            raise ValueError("Cannot advance monotonic clock by negative delta")
        self._now_ns += int(round(delta_ms * 1_000_000))


@dataclasses.dataclass
class ScriptedSSEChunk:
    """One scripted byte chunk arriving at an exact timestamp (ms relative to request send)."""
    at_ms: float
    raw_bytes: bytes


@dataclasses.dataclass
class RequestTimingRecord:
    request_id: str
    scenario_id: str
    streamed: bool
    status: str  # ok | error | timeout | cancelled | disconnected | dropped_before_send
    error: Optional[str]
    stop_reason: str
    # Monotonic timestamps (ns) — all in client monotonic timebase, never mixed with server wall clock!
    t_scheduled_ns: int
    t_send_ns: int
    t_first_real_token_ns: Optional[int]
    t_first_visible_text_ns: Optional[int]
    t_first_tool_action_ns: Optional[int]
    t_last_content_ns: Optional[int]
    t_stream_end_ns: int
    t_grade_end_ns: Optional[int] = None
    # Derived latencies (ms)
    queue_wait_ms: float = 0.0
    ttft_ms: Optional[float] = None
    ttft_first_content_ms: Optional[float] = None
    ttft_first_visible_text_ms: Optional[float] = None
    ttft_first_tool_action_ms: Optional[float] = None
    e2e_content_ms: Optional[float] = None
    e2e_stream_ms: float = 0.0
    grading_overhead_ms: Optional[float] = None
    # Rates & precision labels
    decode_tps: Optional[float] = None
    decode_tps_proxy: Optional[float] = None
    decode_precision: str = "unavailable"  # exact_per_token | chunk_batched_proxy | insufficient_tokens | non_streaming_proxy | unavailable
    tokens_per_e2e_s: Optional[float] = None
    prefill_tps_engine: Optional[float] = None
    prefill_tps_client_proxy: Optional[float] = None
    tpot_ms: Optional[float] = None
    # Token gaps: strictly separate verified per-token ITL vs inter-chunk latency!
    itl_ms: List[float] = dataclasses.field(default_factory=list)
    inter_chunk_latency_ms: List[float] = dataclasses.field(default_factory=list)
    substantive_chunk_count: int = 0
    token_boundaries_verified: bool = False
    # Token counts & per-field sources (NEVER hide estimates as exact!)
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    visible_tokens: Optional[int] = None
    token_sources: Dict[str, str] = dataclasses.field(default_factory=dict)
    # Content & verification
    content: str = ""
    reasoning: str = ""
    tool_calls: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    quality_passed: Optional[bool] = None
    quality_details: str = ""
    retry_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def linear_quantile(xs: Sequence[float], q: float) -> Optional[float]:
    """Standard linear-interpolation quantile (R-7 / NumPy default, explicit definition)."""
    if not xs:
        return None
    s = sorted(float(v) for v in xs)
    n = len(s)
    if n == 1:
        return round(s[0], 4)
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    val = s[lo] * (1.0 - frac) + s[hi] * frac
    return round(val, 4)


def summarize_distribution(
    xs: Sequence[float],
    *,
    unit: str,
    source: str,
    min_n_for_p99: int = 20,
    min_n_for_p95: int = 10,
) -> Dict[str, Any]:
    """
    Summarize a metric sample with explicit `n`, linear-interpolated p50/p90/p95/p99,
    reliability flags (NEVER present max of 3 calls as reliable p99!), unit, and source.
    """
    vals = [float(v) for v in xs if v is not None and not math.isnan(float(v))]
    n = len(vals)
    if n == 0:
        return {
            "n": 0, "unit": unit, "source": source, "quantile_method": "linear_r7",
            "p50": None, "p90": None, "p95": None, "p99": None, "mean": None,
            "p95_reliable": False, "p99_reliable": False,
        }
    return {
        "n": n,
        "unit": unit,
        "source": source,
        "quantile_method": "linear_r7",
        "mean": round(sum(vals) / n, 4),
        "p50": linear_quantile(vals, 0.50),
        "p90": linear_quantile(vals, 0.90),
        "p95": linear_quantile(vals, 0.95) if n >= min_n_for_p95 else None,
        "p95_provisional_max": linear_quantile(vals, 0.95) if n < min_n_for_p95 else None,
        "p99": linear_quantile(vals, 0.99) if n >= min_n_for_p99 else None,
        "p99_provisional_max": linear_quantile(vals, 0.99) if n < min_n_for_p99 else None,
        "p95_reliable": n >= min_n_for_p95,
        "p99_reliable": n >= min_n_for_p99,
    }


def _extract_cached_tokens(usage: Dict[str, Any]) -> Optional[int]:
    if not isinstance(usage, dict):
        return None
    det = usage.get("prompt_tokens_details") or {}
    for k in ("cached_tokens", "cache_read_input_tokens", "prompt_cache_hit_tokens"):
        v = det.get(k) if isinstance(det, dict) else None
        if v is None:
            v = usage.get(k)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return None


def _extract_reasoning_tokens(usage: Dict[str, Any]) -> Optional[int]:
    if not isinstance(usage, dict):
        return None
    det = usage.get("completion_tokens_details") or {}
    for k in ("reasoning_tokens", "thinking_tokens"):
        v = det.get(k) if isinstance(det, dict) else None
        if v is None:
            v = usage.get(k)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return None


def _extract_engine_prefill_tps(obj: Dict[str, Any], prompt_tokens: Optional[int]) -> Optional[float]:
    """Extract TRUE engine-side prefill tok/s ONLY when explicitly reported by server timings."""
    timings = obj.get("timings")
    if isinstance(timings, dict):
        if isinstance(timings.get("prompt_per_second"), (int, float)) and timings["prompt_per_second"] > 0:
            return round(float(timings["prompt_per_second"]), 2)
        if isinstance(timings.get("prompt_ms"), (int, float)) and timings["prompt_ms"] > 0 and prompt_tokens:
            return round(prompt_tokens / (float(timings["prompt_ms"]) / 1000.0), 2)
    # Ollama style `prompt_eval_duration` (ns) + `prompt_eval_count`
    ped = obj.get("prompt_eval_duration")
    pec = obj.get("prompt_eval_count") or prompt_tokens
    if isinstance(ped, (int, float)) and ped > 0 and pec:
        return round(int(pec) / (float(ped) / 1e9), 2)
    return None


def consume_openai_sse_stream(
    raw_byte_iter: Iterable[bytes],
    *,
    request_id: str,
    scenario_id: str,
    t_scheduled_ns: int,
    t_send_ns: int,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    local_token_counter: Optional[Callable[[str], int]] = None,
    assume_verified_1tok_per_chunk: Optional[bool] = None,
) -> RequestTimingRecord:
    """
    Parse an OpenAI-compatible SSE byte stream using incremental UTF-8 decoding
    and monotonic timestamps, strictly enforcing the bench-tc v2 timing contract.
    """
    utf8_dec = codecs.getincrementaldecoder("utf-8")("replace")
    line_buf = ""

    t_first_real_ns: Optional[int] = None
    t_first_vis_ns: Optional[int] = None
    t_first_tool_ns: Optional[int] = None
    t_last_content_ns: Optional[int] = None
    substantive_ts_ns: List[int] = []

    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    streamed_tc_by_idx: Dict[int, Dict[str, Any]] = {}
    finish_reason = "unknown"
    saw_done = False

    srv_in_tok: Optional[int] = None
    srv_out_tok: Optional[int] = None
    srv_cached_tok: Optional[int] = None
    srv_reason_tok: Optional[int] = None
    engine_prefill_tps: Optional[float] = None
    stream_error: Optional[str] = None
    status = "ok"

    def _process_sse_line(line: str, now_ns: int) -> bool:
        nonlocal t_first_real_ns, t_first_vis_ns, t_first_tool_ns, t_last_content_ns
        nonlocal finish_reason, saw_done, srv_in_tok, srv_out_tok, srv_cached_tok, srv_reason_tok, engine_prefill_tps
        s = line.strip()
        # Ignore empty lines, SSE comments/keepalives (": keepalive"), event:/id:/retry: headers
        if not s or s.startswith(":") or not s.startswith("data:"):
            return True
        data_s = s[5:].strip()
        if not data_s:
            return True
        if data_s == "[DONE]":
            saw_done = True
            return False
        try:
            chunk = json.loads(data_s)
        except json.JSONDecodeError:
            return True
        if not isinstance(chunk, dict):
            return True

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                srv_in_tok = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                srv_out_tok = int(usage["completion_tokens"])
            ct = _extract_cached_tokens(usage)
            if ct is not None:
                srv_cached_tok = ct
            rt = _extract_reasoning_tokens(usage)
            if rt is not None:
                srv_reason_tok = rt

        ep = _extract_engine_prefill_tps(chunk, srv_in_tok)
        if ep is not None:
            engine_prefill_tps = ep

        choices = chunk.get("choices") or []
        if not choices:
            return True
        ch = choices[0] or {}
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta") or {}

        # Strictly ignore role-only deltas (e.g. {"role": "assistant"}) and empty "" strings!
        rc_val = delta.get("reasoning_content")
        cc_val = delta.get("content")
        tc_deltas = delta.get("tool_calls") or []

        has_reasoning = isinstance(rc_val, str) and len(rc_val) > 0
        has_visible = isinstance(cc_val, str) and len(cc_val) > 0
        has_tool = False
        for tcd in tc_deltas:
            if not isinstance(tcd, dict):
                continue
            fn_d = tcd.get("function") or {}
            if tcd.get("id") or fn_d.get("name") or fn_d.get("arguments"):
                has_tool = True

        if has_reasoning or has_visible or has_tool:
            if t_first_real_ns is None:
                t_first_real_ns = now_ns
            if has_visible and t_first_vis_ns is None:
                t_first_vis_ns = now_ns
            if has_tool and t_first_tool_ns is None:
                t_first_tool_ns = now_ns
            t_last_content_ns = now_ns
            substantive_ts_ns.append(now_ns)

        if has_reasoning:
            reasoning_parts.append(str(rc_val))
        if has_visible:
            content_parts.append(str(cc_val))
        for tcd in tc_deltas:
            if not isinstance(tcd, dict):
                continue
            idx = int(tcd.get("index", 0))
            acc = streamed_tc_by_idx.setdefault(
                idx,
                {"id": tcd.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tcd.get("id"):
                acc["id"] = str(tcd["id"])
            fn_d = tcd.get("function") or {}
            if fn_d.get("name"):
                acc["function"]["name"] += str(fn_d["name"])
            if fn_d.get("arguments"):
                acc["function"]["arguments"] += str(fn_d["arguments"])
        return True

    try:
        for raw_chunk in raw_byte_iter:
            now_ns = clock_ns()
            if not raw_chunk:
                continue
            decoded = utf8_dec.decode(raw_chunk, final=False)
            line_buf += decoded
            while "\n" in line_buf:
                ln, line_buf = line_buf.split("\n", 1)
                if not _process_sse_line(ln, now_ns):
                    break
            if saw_done:
                break
        tail = utf8_dec.decode(b"", final=True)
        if tail:
            line_buf += tail
        if line_buf.strip() and not saw_done:
            _process_sse_line(line_buf, clock_ns())
    except TimeoutError as exc:
        status = "timeout"
        stream_error = f"TimeoutError: {exc}"
    except KeyboardInterrupt:
        status = "cancelled"
        stream_error = "Cancelled by user"
    except ConnectionError as exc:
        status = "disconnected"
        stream_error = f"ConnectionError: {exc}"
    except Exception as exc:
        status = "error"
        stream_error = f"{type(exc).__name__}: {exc}"

    t_stream_end_ns = clock_ns()
    if status == "ok" and not saw_done and finish_reason == "unknown":
        status = "disconnected"
        stream_error = "Stream closed before finish_reason or [DONE]"

    content_str = "".join(content_parts)
    reasoning_str = "".join(reasoning_parts)
    tool_calls = [streamed_tc_by_idx[k] for k in sorted(streamed_tc_by_idx)]

    # Token count provenance (NEVER hide char estimation as exact!)
    token_sources: Dict[str, str] = {}
    if srv_in_tok is not None:
        in_tok: Optional[int] = srv_in_tok
        token_sources["input"] = "server_usage"
    else:
        in_tok = None
        token_sources["input"] = "unavailable"

    if srv_out_tok is not None:
        out_tok: Optional[int] = srv_out_tok
        token_sources["output"] = "server_usage"
    elif local_token_counter is not None and (content_str or reasoning_str):
        out_tok = int(local_token_counter(reasoning_str + content_str))
        token_sources["output"] = "local_tokenizer"
    else:
        out_tok = None
        token_sources["output"] = "unavailable"

    if srv_cached_tok is not None:
        token_sources["cached"] = "server_usage"
    else:
        token_sources["cached"] = "unavailable"

    if srv_reason_tok is not None:
        reason_tok: Optional[int] = srv_reason_tok
        token_sources["reasoning"] = "server_usage"
    elif not reasoning_str:
        reason_tok = 0
        token_sources["reasoning"] = "observed_zero"
    elif local_token_counter is not None:
        reason_tok = int(local_token_counter(reasoning_str))
        token_sources["reasoning"] = "local_tokenizer"
    else:
        reason_tok = None
        token_sources["reasoning"] = "unavailable"

    if out_tok is not None and reason_tok is not None and not tool_calls:
        vis_tok: Optional[int] = max(0, out_tok - reason_tok)
        token_sources["visible"] = "derived_server_minus_reasoning" if token_sources["output"] == "server_usage" else token_sources["output"]
    elif not content_str:
        vis_tok = 0
        token_sources["visible"] = "observed_zero"
    elif local_token_counter is not None:
        vis_tok = int(local_token_counter(content_str))
        token_sources["visible"] = "local_tokenizer"
    else:
        vis_tok = None
        token_sources["visible"] = "unavailable"

    # Compute exact timing metrics
    queue_wait_ms = max(0.0, (t_send_ns - t_scheduled_ns) / 1e6)
    ttft_ms = ((t_first_real_ns - t_send_ns) / 1e6) if t_first_real_ns is not None else None
    ttft_vis_ms = ((t_first_vis_ns - t_send_ns) / 1e6) if t_first_vis_ns is not None else None
    ttft_tool_ms = ((t_first_tool_ns - t_send_ns) / 1e6) if t_first_tool_ns is not None else None
    e2e_content_ms = ((t_last_content_ns - t_send_ns) / 1e6) if t_last_content_ns is not None else None
    e2e_stream_ms = max(0.0, (t_stream_end_ns - t_send_ns) / 1e6)

    chunk_count = len(substantive_ts_ns)
    raw_gaps_ms = [
        round((substantive_ts_ns[i] - substantive_ts_ns[i - 1]) / 1e6, 4)
        for i in range(1, chunk_count)
    ]

    # Are token boundaries verified?
    # True ONLY when confirmed output_tokens == substantive_chunk_count >= 2 (1 token per event)
    # OR caller explicitly verified per-token SSE framing with matching count!
    if assume_verified_1tok_per_chunk is not None:
        verified_tok_bounds = bool(assume_verified_1tok_per_chunk and out_tok is not None and out_tok >= 2 and out_tok == chunk_count)
    else:
        verified_tok_bounds = bool(
            out_tok is not None
            and token_sources.get("output") in ("server_usage", "local_tokenizer")
            and out_tok >= 2
            and chunk_count == out_tok
            and not tool_calls
        )

    decode_tps: Optional[float] = None
    decode_tps_proxy: Optional[float] = None
    decode_precision = "unavailable"
    tpot_ms: Optional[float] = None
    itl_ms: List[float] = []
    inter_chunk_ms: List[float] = []

    if verified_tok_bounds and t_first_real_ns is not None and t_last_content_ns is not None and t_last_content_ns > t_first_real_ns and out_tok is not None:
        span_s = (t_last_content_ns - t_first_real_ns) / 1e9
        decode_tps = round((out_tok - 1) / span_s, 4)
        tpot_ms = round(((t_last_content_ns - t_first_real_ns) / 1e6) / (out_tok - 1), 4)
        decode_precision = "exact_per_token"
        itl_ms = raw_gaps_ms
    else:
        inter_chunk_ms = raw_gaps_ms
        if out_tok is None or out_tok <= 0:
            decode_precision = "zero_or_missing_output"
        elif out_tok == 1:
            decode_precision = "insufficient_tokens"
        elif t_first_real_ns is not None and t_last_content_ns is not None and t_last_content_ns > t_first_real_ns:
            span_s = (t_last_content_ns - t_first_real_ns) / 1e9
            decode_tps_proxy = round((out_tok - 1) / span_s, 4)
            decode_precision = "chunk_batched_proxy"
        elif e2e_stream_ms > 0:
            decode_tps_proxy = round(out_tok / (e2e_stream_ms / 1000.0), 4)
            decode_precision = "single_chunk_e2e_proxy"

    tokens_per_e2e_s = round(out_tok / (e2e_stream_ms / 1000.0), 4) if (out_tok is not None and out_tok > 0 and e2e_stream_ms > 0) else None
    prefill_client_proxy = round(in_tok / (ttft_ms / 1000.0), 2) if (in_tok is not None and in_tok > 0 and ttft_ms is not None and ttft_ms > 0.05) else None

    return RequestTimingRecord(
        request_id=request_id,
        scenario_id=scenario_id,
        streamed=True,
        status=status,
        error=stream_error,
        stop_reason=finish_reason,
        t_scheduled_ns=t_scheduled_ns,
        t_send_ns=t_send_ns,
        t_first_real_token_ns=t_first_real_ns,
        t_first_visible_text_ns=t_first_vis_ns,
        t_first_tool_action_ns=t_first_tool_ns,
        t_last_content_ns=t_last_content_ns,
        t_stream_end_ns=t_stream_end_ns,
        queue_wait_ms=round(queue_wait_ms, 4),
        ttft_ms=round(ttft_ms, 4) if ttft_ms is not None else None,
        ttft_first_content_ms=round(ttft_ms, 4) if ttft_ms is not None else None,
        ttft_first_visible_text_ms=round(ttft_vis_ms, 4) if ttft_vis_ms is not None else None,
        ttft_first_tool_action_ms=round(ttft_tool_ms, 4) if ttft_tool_ms is not None else None,
        e2e_content_ms=round(e2e_content_ms, 4) if e2e_content_ms is not None else None,
        e2e_stream_ms=round(e2e_stream_ms, 4),
        decode_tps=decode_tps,
        decode_tps_proxy=decode_tps_proxy,
        decode_precision=decode_precision,
        tokens_per_e2e_s=tokens_per_e2e_s,
        prefill_tps_engine=engine_prefill_tps,
        prefill_tps_client_proxy=prefill_client_proxy,
        tpot_ms=tpot_ms,
        itl_ms=itl_ms,
        inter_chunk_latency_ms=inter_chunk_ms,
        substantive_chunk_count=chunk_count,
        token_boundaries_verified=verified_tok_bounds,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_tokens=srv_cached_tok,
        reasoning_tokens=reason_tok,
        visible_tokens=vis_tok,
        token_sources=token_sources,
        content=content_str,
        reasoning=reasoning_str,
        tool_calls=tool_calls,
    )


def consume_non_streaming_response(
    obj: Dict[str, Any],
    *,
    request_id: str,
    scenario_id: str,
    t_scheduled_ns: int,
    t_send_ns: int,
    t_end_ns: int,
) -> RequestTimingRecord:
    """
    Non-streaming timing contract: TTFT MUST remain `None` (unknown) unless the server
    explicitly returns a verified server-side TTFT measurement!
    """
    ch = ((obj.get("choices") or [{}])[0]) or {}
    msg = ch.get("message") or {}
    usage = obj.get("usage") or {}
    in_tok = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else None
    out_tok = int(usage["completion_tokens"]) if usage.get("completion_tokens") is not None else None
    cached_tok = _extract_cached_tokens(usage)
    reason_tok = _extract_reasoning_tokens(usage)
    e2e_ms = max(0.0, (t_end_ns - t_send_ns) / 1e6)
    e2e_tps = round(out_tok / (e2e_ms / 1000.0), 4) if (out_tok and e2e_ms > 0) else None
    # Server-reported TTFT only if explicitly present in timings
    raw_timings = obj.get("timings")
    timings: Dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}
    srv_ttft_ms = float(timings["prompt_ms"]) if isinstance(timings.get("prompt_ms"), (int, float)) else None
    return RequestTimingRecord(
        request_id=request_id,
        scenario_id=scenario_id,
        streamed=False,
        status="ok",
        error=None,
        stop_reason=str(ch.get("finish_reason") or "stop"),
        t_scheduled_ns=t_scheduled_ns,
        t_send_ns=t_send_ns,
        t_first_real_token_ns=None,
        t_first_visible_text_ns=None,
        t_first_tool_action_ns=None,
        t_last_content_ns=t_end_ns,
        t_stream_end_ns=t_end_ns,
        queue_wait_ms=round(max(0.0, (t_send_ns - t_scheduled_ns) / 1e6), 4),
        ttft_ms=round(srv_ttft_ms, 4) if srv_ttft_ms is not None else None,
        e2e_content_ms=round(e2e_ms, 4),
        e2e_stream_ms=round(e2e_ms, 4),
        decode_tps=None,
        decode_tps_proxy=e2e_tps,
        decode_precision="non_streaming_proxy" if e2e_tps is not None else "unavailable",
        tokens_per_e2e_s=e2e_tps,
        prefill_tps_engine=_extract_engine_prefill_tps(obj, in_tok),
        prefill_tps_client_proxy=None,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_tokens=cached_tok,
        reasoning_tokens=reason_tok,
        visible_tokens=(max(0, out_tok - reason_tok) if (out_tok is not None and reason_tok is not None) else None),
        token_sources={
            "input": "server_usage" if in_tok is not None else "unavailable",
            "output": "server_usage" if out_tok is not None else "unavailable",
            "cached": "server_usage" if cached_tok is not None else "unavailable",
            "reasoning": "server_usage" if reason_tok is not None else "unavailable",
            "visible": "derived_server_minus_reasoning" if (out_tok is not None and reason_tok is not None) else "unavailable",
        },
        content=str(msg.get("content") or ""),
        reasoning=str(msg.get("reasoning_content") or ""),
        tool_calls=list(msg.get("tool_calls") or []),
    )


def compute_window_throughput(
    records: Sequence[RequestTimingRecord],
    *,
    scheduled_total: Optional[int] = None,
    sla_max_ttft_ms: Optional[float] = None,
    sla_max_e2e_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute concurrent throughput over the REAL common wall window (NEVER summing
    individual per-request speeds!), plus overlap-aware steady-state window throughput
    and Goodput / failure rates using total `scheduled_total` as denominator.
    """
    denom = int(scheduled_total) if scheduled_total is not None else len(records)
    valid = [r for r in records if r.status == "ok"]
    if not records:
        return {
            "scheduled_requests": denom,
            "completed_ok": 0,
            "window_wall_s": 0.0,
            "total_output_tokens": 0,
            "total_output_tps": None,
            "overlap_steady_tps": None,
            "requests_per_s": None,
            "per_user_decode_tps_p50": None,
            "goodput_rpm": 0.0,
            "goodput_passed": 0,
            "error_rate_pct": 0.0,
            "timeout_rate_pct": 0.0,
            "truncated_rate_pct": 0.0,
            "retry_rate_pct": 0.0,
            "dropped_before_send_rate_pct": 0.0,
        }

    active = [r for r in records if r.status != "dropped_before_send"]
    t_start_ns = min(r.t_send_ns for r in active) if active else 0
    t_end_ns = max(r.t_stream_end_ns for r in active) if active else 0
    window_s = max(0.0, (t_end_ns - t_start_ns) / 1e9)

    tot_out = sum(int(r.output_tokens or 0) for r in valid)
    total_tps = round(tot_out / window_s, 4) if (window_s > 1e-6 and tot_out > 0) else None
    reqs_per_s = round(len(valid) / window_s, 4) if window_s > 1e-6 else None

    # Overlap-aware steady-state window for unequal overlapping calls:
    # W_ov = [max(t_send), min(t_end)]; attribute each request's proportional output inside W_ov
    overlap_tps: Optional[float] = None
    if len(valid) >= 2:
        ov_start = max(r.t_send_ns for r in valid)
        ov_end = min(r.t_stream_end_ns for r in valid)
        if ov_end > ov_start:
            ov_s = (ov_end - ov_start) / 1e9
            attr_tokens = 0.0
            for r in valid:
                r_span = max(1, r.t_stream_end_ns - r.t_send_ns)
                inter = max(0, min(r.t_stream_end_ns, ov_end) - max(r.t_send_ns, ov_start))
                attr_tokens += float(r.output_tokens or 0) * (inter / r_span)
            overlap_tps = round(attr_tokens / ov_s, 4) if ov_s > 1e-6 else None

    per_user_decodes = [r.decode_tps for r in valid if r.decode_tps is not None]
    per_user_p50 = linear_quantile(per_user_decodes, 0.50) if per_user_decodes else None

    # Goodput: valid requests meeting latency SLA + quality check per minute
    good_n = 0
    for r in valid:
        if r.quality_passed is False:
            continue
        if sla_max_ttft_ms is not None and (r.ttft_ms is None or r.ttft_ms > sla_max_ttft_ms):
            continue
        if sla_max_e2e_ms is not None and r.e2e_stream_ms > sla_max_e2e_ms:
            continue
        good_n += 1
    goodput_rpm = round(good_n / (window_s / 60.0), 3) if window_s > 1e-6 else 0.0

    err_n = sum(1 for r in records if r.status in ("error", "disconnected"))
    to_n = sum(1 for r in records if r.status == "timeout")
    trunc_n = sum(1 for r in valid if r.stop_reason == "length")
    retry_n = sum(1 for r in records if r.retry_count > 0)
    drop_n = sum(1 for r in records if r.status == "dropped_before_send")
    d_safe = max(denom, 1)

    return {
        "scheduled_requests": denom,
        "completed_ok": len(valid),
        "window_wall_s": round(window_s, 4),
        "total_output_tokens": tot_out,
        "total_output_tps": total_tps,
        "overlap_steady_tps": overlap_tps,
        "requests_per_s": reqs_per_s,
        "per_user_decode_tps_p50": per_user_p50,
        "goodput_passed": good_n,
        "goodput_rpm": goodput_rpm,
        "error_rate_pct": round(100.0 * err_n / d_safe, 2),
        "timeout_rate_pct": round(100.0 * to_n / d_safe, 2),
        "truncated_rate_pct": round(100.0 * trunc_n / d_safe, 2),
        "retry_rate_pct": round(100.0 * retry_n / d_safe, 2),
        "dropped_before_send_rate_pct": round(100.0 * drop_n / d_safe, 2),
    }


def run_inprocess_scripted_stream(
    events: Sequence[ScriptedSSEChunk],
    *,
    clock: Optional[FakeMonotonicClock] = None,
    request_id: str = "req_0",
    scenario_id: str = "scripted",
    send_at_ms: float = 0.0,
    scheduled_at_ms: float = 0.0,
    end_at_ms: Optional[float] = None,
    raise_at_end: Optional[Exception] = None,
) -> RequestTimingRecord:
    """
    In-process fallback for environments where socket bind is forbidden!
    Drives `consume_openai_sse_stream` with exact FakeMonotonicClock timestamps.
    """
    clk = clock if clock is not None else FakeMonotonicClock()
    clk.set_ms(scheduled_at_ms)
    t_sched = clk.now_ns()
    clk.set_ms(send_at_ms)
    t_send = clk.now_ns()

    def _gen() -> Iterable[bytes]:
        for ev in events:
            clk.set_ms(ev.at_ms)
            yield ev.raw_bytes
        if end_at_ms is not None and end_at_ms > (events[-1].at_ms if events else send_at_ms):
            clk.set_ms(end_at_ms)
        if raise_at_end is not None:
            raise raise_at_end

    return consume_openai_sse_stream(
        _gen(),
        request_id=request_id,
        scenario_id=scenario_id,
        t_scheduled_ns=t_sched,
        t_send_ns=t_send,
        clock_ns=clk.now_ns,
    )


class ScriptedHTTPStreamServer:
    """Local HTTP SSE scripted server for real-socket streaming timing tests."""

    def __init__(self, script_fn: Callable[[Dict[str, Any]], Tuple[int, List[Tuple[float, bytes]]]]) -> None:
        self.script_fn = script_fn
        self._server: Optional[http.server.ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.base_url: str = ""

    def __enter__(self) -> "ScriptedHTTPStreamServer":
        outer = self

        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    body = json.dumps({"data": [{"id": "scripted-local-model", "max_model_len": 65536}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                req_obj = json.loads(self.rfile.read(n).decode("utf-8"))
                code, chunks = outer.script_fn(req_obj)
                self.send_response(code)
                if code == 200:
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.end_headers()
                    t0 = time.perf_counter()
                    for delay_s, payload in chunks:
                        rem = delay_s - (time.perf_counter() - t0)
                        if rem > 0:
                            time.sleep(rem)
                        self.wfile.write(payload)
                        self.wfile.flush()
                else:
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": f"HTTP {code}"}).encode("utf-8"))

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


def stream_openai_http_request(
    *,
    base_url: str,
    api_key: str = "",
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    seed: Optional[int] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_s: float = 120.0,
    request_id: str = "req_0",
    scenario_id: str = "speed",
    t_scheduled_ns: Optional[int] = None,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> RequestTimingRecord:
    """Execute one real HTTP OpenAI-compatible SSE streaming request with monotonic telemetry."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if tools:
        payload["tools"] = tools

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t_sched = t_scheduled_ns if t_scheduled_ns is not None else clock_ns()
    t_send = clock_ns()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            def _byte_chunks() -> Iterable[bytes]:
                while True:
                    chunk = resp.readline()
                    if not chunk:
                        break
                    yield chunk

            return consume_openai_sse_stream(
                _byte_chunks(),
                request_id=request_id,
                scenario_id=scenario_id,
                t_scheduled_ns=t_sched,
                t_send_ns=t_send,
                clock_ns=clock_ns,
            )
    except urllib.error.HTTPError as e:
        t_end = clock_ns()
        body = e.read().decode("utf-8", errors="replace")[:200]
        return RequestTimingRecord(
            request_id=request_id, scenario_id=scenario_id, streamed=True,
            status="error", error=f"HTTP {e.code}: {body}", stop_reason="http_error",
            t_scheduled_ns=t_sched, t_send_ns=t_send,
            t_first_real_token_ns=None, t_first_visible_text_ns=None,
            t_first_tool_action_ns=None, t_last_content_ns=None, t_stream_end_ns=t_end,
            queue_wait_ms=round(max(0.0, (t_send - t_sched) / 1e6), 4),
            e2e_stream_ms=round(max(0.0, (t_end - t_send) / 1e6), 4),
        )
    except TimeoutError as e:
        t_end = clock_ns()
        return RequestTimingRecord(
            request_id=request_id, scenario_id=scenario_id, streamed=True,
            status="timeout", error=f"TimeoutError: {e}", stop_reason="timeout",
            t_scheduled_ns=t_sched, t_send_ns=t_send,
            t_first_real_token_ns=None, t_first_visible_text_ns=None,
            t_first_tool_action_ns=None, t_last_content_ns=None, t_stream_end_ns=t_end,
            queue_wait_ms=round(max(0.0, (t_send - t_sched) / 1e6), 4),
            e2e_stream_ms=round(max(0.0, (t_end - t_send) / 1e6), 4),
        )
    except Exception as e:
        t_end = clock_ns()
        return RequestTimingRecord(
            request_id=request_id, scenario_id=scenario_id, streamed=True,
            status="error", error=f"{type(e).__name__}: {e}", stop_reason="error",
            t_scheduled_ns=t_sched, t_send_ns=t_send,
            t_first_real_token_ns=None, t_first_visible_text_ns=None,
            t_first_tool_action_ns=None, t_last_content_ns=None, t_stream_end_ns=t_end,
            queue_wait_ms=round(max(0.0, (t_send - t_sched) / 1e6), 4),
            e2e_stream_ms=round(max(0.0, (t_end - t_send) / 1e6), 4),
        )


def measure_harness_overhead(repeats: int = 15) -> Dict[str, Any]:
    """Measure bench-tc's own SSE parser + timing overhead on a fixed scripted fixture."""
    chunks = [
        ScriptedSSEChunk(0.0, b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'),
        *[
            ScriptedSSEChunk(float(i + 1), f'data: {{"choices":[{{"delta":{{"content":"t{i} "}},"finish_reason":null}}]}}\n\n'.encode("utf-8"))
            for i in range(64)
        ],
        ScriptedSSEChunk(65.0, b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":256,"completion_tokens":64}}\n\n'),
        ScriptedSSEChunk(66.0, b"data: [DONE]\n\n"),
    ]
    raw_lines = [c.raw_bytes for c in chunks]

    # Measure parsing WITH timing vs bare json.loads loop WITHOUT telemetry bookkeeping
    with_tel_ms: List[float] = []
    bare_ms: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        consume_openai_sse_stream(raw_lines, request_id="oh", scenario_id="oh", t_scheduled_ns=t0, t_send_ns=t0)
        with_tel_ms.append((time.perf_counter_ns() - t0) / 1e6)

        t1 = time.perf_counter_ns()
        for ln in raw_lines:
            s = ln.decode("utf-8").strip()
            if s.startswith("data:") and s[5:].strip() != "[DONE]":
                json.loads(s[5:].strip())
        bare_ms.append((time.perf_counter_ns() - t1) / 1e6)

    med_with = round(statistics.median(with_tel_ms), 4)
    med_bare = round(statistics.median(bare_ms), 4)
    return {
        "fixture_tokens": 64,
        "repeats": repeats,
        "with_telemetry_median_ms": med_with,
        "without_telemetry_median_ms": med_bare,
        "added_overhead_ms": round(max(0.0, med_with - med_bare), 4),
        "per_token_overhead_us": round(max(0.0, med_with - med_bare) * 1000.0 / 64.0, 2),
    }
