"""
Independent Versioned Local Speed Benchmark Suite (`bench-tc speed` & `bench-tc compare --metric speed`).

Strictly separates:
  1. Evaluation harness speed (overhead),
  2. Inference engine speed (24 fixed-token grid scenarios + cache/concurrency/sustained),
  3. Model quality / Goodput (7 verifiable fixed-text EL/EN/code/JSON/tools/multi-turn/long-ctx tasks).

24 Grid Scenarios (`SPEED_SUITE_VERSION = "1.0.0"`):
  - Input lengths:  256, 2048, 8192, 32768 tokens (4)
  - Output targets: 64, 512 tokens (2)
  - Concurrency:    1, 2, 4 active requests (3)
  -> 4 x 2 x 3 = 24 versioned conditions (`spd_in{N}_out{M}_c{C}`)

Profiles:
  - `quick`     : high-signal subset targeting <= 3 min when hardware permits (provisional_partial if budget expires)
  - `standard`  : full 24-scenario grid + fixed-text fixtures + warmup + paired prefix-reuse check
  - `sustained` : steady-state fixed workload across time windows (`--budget 15m`) without false thermal attribution
  - `stress`    : explicit opt-in (`--allow-stress`), supporting closed-loop concurrency & open-loop `--arrival-rate`

Modes:
  - `my-machine`      («Στο μηχάνημά μου»): safe adaptive plan within declared host limits; stops concurrency escalation cleanly on OOM/429/5xx
  - `common-protocol` («Κοινό πρωτόκολλο»): locked inputs/seed/budgets/cache/concurrency; records `unsupported` when device cannot fit, NEVER silently downgrades!
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime
import hashlib
import json
import pathlib
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bench_tc.core.doctor import detect_client_host_profile, is_loopback_url, run_doctor
from bench_tc.core.hardware import MemorySampler, fingerprint_model_metadata
from bench_tc.core.planner import parse_duration_seconds
from bench_tc.core.schema import SCHEMA_VERSION, sanitize_endpoint_url
from bench_tc.core.telemetry import (
    RequestTimingRecord,
    compute_window_throughput,
    linear_quantile,
    stream_openai_http_request,
    summarize_distribution,
)

SPEED_SUITE_VERSION = "1.0.0"
GRID_INPUT_TOKENS: Tuple[int, ...] = (256, 2048, 8192, 32768)
GRID_OUTPUT_TOKENS: Tuple[int, ...] = (64, 512)
GRID_CONCURRENCIES: Tuple[int, ...] = (1, 2, 4)


@dataclasses.dataclass
class SpeedScenario:
    scenario_id: str
    suite_version: str
    workload_kind: str  # fixed_token_grid | fixed_text_task | prefix_reuse_pair
    language: str
    input_tokens_target: int
    output_tokens_target: int
    concurrency: int
    repeats: int
    warmup_calls: int
    cache_policy: str  # unique_prefix | shared_prefix_reuse
    tokenizer_spec: str
    padding_policy: str
    truncation_policy: str
    chat_template: str
    special_tokens_policy: str
    seed: int
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    expected_answer: Optional[str] = None
    sla_max_ttft_ms: Optional[float] = None
    sla_max_e2e_ms: Optional[float] = None
    input_hash: str = ""

    def __post_init__(self) -> None:
        if not self.input_hash:
            raw = json.dumps(
                {
                    "id": self.scenario_id,
                    "suite_version": self.suite_version,
                    "messages": self.messages,
                    "tools": self.tools,
                    "output_tokens_target": self.output_tokens_target,
                    "cache_policy": self.cache_policy,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
            self.input_hash = hashlib.sha256(raw).hexdigest()[:16]

    def metadata_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "suite_version": self.suite_version,
            "workload_kind": self.workload_kind,
            "language": self.language,
            "input_tokens_target": self.input_tokens_target,
            "output_tokens_target": self.output_tokens_target,
            "concurrency": self.concurrency,
            "repeats": self.repeats,
            "warmup_calls": self.warmup_calls,
            "cache_policy": self.cache_policy,
            "tokenizer_spec": self.tokenizer_spec,
            "padding_policy": self.padding_policy,
            "truncation_policy": self.truncation_policy,
            "chat_template": self.chat_template,
            "special_tokens_policy": self.special_tokens_policy,
            "seed": self.seed,
            "input_hash": self.input_hash,
            "sla_max_ttft_ms": self.sla_max_ttft_ms,
            "sla_max_e2e_ms": self.sla_max_e2e_ms,
        }


def _build_filler_prompt(target_tokens: int, seed: int, unique_tag: str = "") -> str:
    """Deterministic repeatable filler calibrated ~4 chars/token with verifiable checksum marker."""
    rng = random.Random(seed + target_tokens * 31)
    # Reserve ~45 tokens for header + instruction
    body_tokens = max(32, target_tokens - 45)
    words = [
        "latency", "throughput", "memory", "kernel", "scheduler", "kvcache",
        "quantized", "deterministic", "pipeline", "telemetry", "batch", "token",
        "stream", "window", "context", "matrix", "vector", "prefill", "decode", "metric",
    ]
    lines: List[str] = []
    if unique_tag:
        lines.append(f"[PREFIX_SALT={unique_tag}]")
    code = f"SPD-{rng.randint(1000, 9999)}"
    lines.append(f"BENCH_ANCHOR={code}")
    # ~10 words per line (~12 tokens per line)
    n_lines = max(4, body_tokens // 12)
    for i in range(n_lines):
        w_row = " ".join(words[(i * 7 + j + seed) % len(words)] for j in range(10))
        lines.append(f"L{i:04d}: {w_row}.")
    lines.append(f"Respond with a concise technical summary mentioning BENCH_ANCHOR ({code}) and key metrics.")
    return "\n".join(lines)


def build_speed_grid_24(seed: int = 42, *, repeats: int = 3, warmup_calls: int = 1) -> List[SpeedScenario]:
    """Build the 24 canonical versioned speed scenarios (4 input x 2 output x 3 concurrency)."""
    scenarios: List[SpeedScenario] = []
    for in_tok in GRID_INPUT_TOKENS:
        for out_tok in GRID_OUTPUT_TOKENS:
            for conc in GRID_CONCURRENCIES:
                sid = f"spd_in{in_tok}_out{out_tok}_c{conc}"
                prompt = _build_filler_prompt(in_tok, seed)
                scenarios.append(
                    SpeedScenario(
                        scenario_id=sid,
                        suite_version=SPEED_SUITE_VERSION,
                        workload_kind="fixed_token_grid",
                        language="en",
                        input_tokens_target=in_tok,
                        output_tokens_target=out_tok,
                        concurrency=conc,
                        repeats=max(1, int(repeats)),
                        warmup_calls=max(0, int(warmup_calls)),
                        cache_policy="unique_prefix",
                        tokenizer_spec="server_reported_preferred_else_calibrated_4cpt",
                        padding_policy="deterministic_filler_to_target_tokens",
                        truncation_policy="never_truncate_mark_unsupported_if_exceeds_ctx",
                        chat_template="server_default_openai_chat",
                        special_tokens_policy="server_default",
                        seed=seed,
                        messages=[
                            {"role": "system", "content": "You are a concise technical assistant. Follow the user prompt directly."},
                            {"role": "user", "content": prompt},
                        ],
                        sla_max_ttft_ms=5000.0 if in_tok <= 8192 else 30000.0,
                        sla_max_e2e_ms=30000.0 if out_tok <= 64 else 120000.0,
                    )
                )
    assert len(scenarios) == 24
    return scenarios


def build_fixed_text_fixtures(seed: int = 42) -> List[SpeedScenario]:
    """
    7 shared fixed-text workload fixtures (distinct from fixed-token grid so different
    tokenizers are compared fairly on time-to-correct-answer on identical tasks!):
      EL chat, EN chat, Python code, structured JSON, tool call, multi-turn, long-context needle.
    """
    rng = random.Random(seed + 9091)
    n_a, n_b = rng.randint(12, 48), rng.randint(13, 49)
    prod = n_a * n_b
    needle = f"FIX-{rng.randint(1000, 9999)}"
    filler = "\n".join(f"Log #{i}: node={i%8} ok=1 latency_ms={15 + i%20}" for i in range(240))
    mid = len(filler) // 2
    lc_prompt = f"Find EXACT_NEEDLE in the log and reply with ONLY that code.\n\n{filler[:mid]}\nEXACT_NEEDLE={needle}\n{filler[mid:]}"

    def _mk(sid: str, lang: str, in_est: int, out_t: int, msgs: List[Dict[str, Any]], exp: str, tools: Optional[List[Dict[str, Any]]] = None) -> SpeedScenario:
        return SpeedScenario(
            scenario_id=sid,
            suite_version=SPEED_SUITE_VERSION,
            workload_kind="fixed_text_task",
            language=lang,
            input_tokens_target=in_est,
            output_tokens_target=out_t,
            concurrency=1,
            repeats=2,
            warmup_calls=0,
            cache_policy="unique_prefix",
            tokenizer_spec="fixed_text_tokenizer_agnostic",
            padding_policy="none_fixed_text",
            truncation_policy="never_truncate",
            chat_template="server_default_openai_chat",
            special_tokens_policy="server_default",
            seed=seed,
            messages=msgs,
            tools=tools,
            expected_answer=exp,
            sla_max_ttft_ms=5000.0,
            sla_max_e2e_ms=30000.0,
        )

    return [
        _mk(
            "fix_el_chat", "el", 96, 128,
            [{"role": "system", "content": "Απάντησε σύντομα στα ελληνικά και τελείωσε με FINAL_ANSWER: <αριθμός>."},
             {"role": "user", "content": f"Πόσο κάνει {n_a} επί {n_b}; Δώσε σύντομη εξήγηση και το ακριβές αποτέλεσμα."}],
            str(prod),
        ),
        _mk(
            "fix_en_chat", "en", 96, 128,
            [{"role": "system", "content": "Answer concisely in English and end with FINAL_ANSWER: <integer>."},
             {"role": "user", "content": f"Compute {n_a} * {n_b} and explain in one sentence."}],
            str(prod),
        ),
        _mk(
            "fix_code_py", "en", 120, 256,
            [{"role": "system", "content": "Return a clean Python function `mul_pair(a, b)` inside ```python```."},
             {"role": "user", "content": "Write `def mul_pair(a: int, b: int) -> int:` returning `a * b`."}],
            "def mul_pair",
        ),
        _mk(
            "fix_structured_json", "en", 110, 128,
            [{"role": "system", "content": 'Return ONLY raw JSON: {"a": int, "b": int, "product": int}.'},
             {"role": "user", "content": f"Produce the JSON object for a={n_a}, b={n_b}, product={prod}."}],
            json.dumps({"a": n_a, "b": n_b, "product": prod}),
        ),
        _mk(
            "fix_tool_call", "en", 140, 128,
            [{"role": "system", "content": "Use the `lookup_metric` tool."},
             {"role": "user", "content": f"Look up metric `ttft_p50` for node `n{n_a}`."}],
            f"lookup_metric:n{n_a}",
            tools=[{
                "type": "function",
                "function": {
                    "name": "lookup_metric",
                    "description": "Lookup telemetry metric for a node.",
                    "parameters": {
                        "type": "object",
                        "required": ["node", "metric"],
                        "properties": {"node": {"type": "string"}, "metric": {"type": "string"}},
                    },
                },
            }],
        ),
        _mk(
            "fix_multi_turn", "en", 180, 128,
            [
                {"role": "system", "content": "Track state across turns. End final reply with FINAL_ANSWER: <integer>."},
                {"role": "user", "content": f"Start counter at {n_a}."},
                {"role": "assistant", "content": f"Counter is {n_a}."},
                {"role": "user", "content": f"Add {n_b} and report the exact sum."},
            ],
            str(n_a + n_b),
        ),
        _mk(
            "fix_long_context", "en", 2048, 64,
            [{"role": "system", "content": "Extract the exact code."},
             {"role": "user", "content": lc_prompt}],
            needle,
        ),
    ]


def verify_fixture_quality(scenario: SpeedScenario, rec: RequestTimingRecord) -> Tuple[Optional[bool], str]:
    """Fast deterministic quality check for fixed-text fixtures (runs strictly AFTER stream end!)."""
    if scenario.expected_answer is None:
        return None, "no_quality_oracle"
    if rec.status != "ok":
        return False, f"request_status={rec.status}"
    exp = scenario.expected_answer
    if scenario.scenario_id == "fix_tool_call":
        for tc in rec.tool_calls:
            fn = tc.get("function") or {}
            if fn.get("name") == "lookup_metric" and exp.split(":")[1] in str(fn.get("arguments") or ""):
                return True, "tool_call_matched"
        return False, f"expected tool call {exp}"
    if scenario.scenario_id == "fix_structured_json":
        try:
            got_obj = json.loads(rec.content.strip())
            exp_obj = json.loads(exp)
            ok = got_obj == exp_obj
            return ok, "json_exact_match" if ok else f"got={got_obj}"
        except Exception as e:
            return False, f"invalid_json:{e}"
    ok = exp.lower() in (rec.content or "").lower()
    return ok, "expected_substring_found" if ok else f"missing:{exp}"


def select_speed_plan(
    *,
    model: str,
    profile: str = "quick",
    mode: str = "my-machine",
    seed: int = 42,
    budget_seconds: Optional[float] = None,
    model_context_limit: Optional[int] = None,
    allow_stress: bool = False,
    arrival_rate_rps: Optional[float] = None,
    host_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a complete, inspectable pre-flight speed plan before any inference runs.
    Strictly enforces `my-machine` vs `common-protocol` rules:
      - In `common-protocol`, never silently downgrades workload; flags over-context
        scenarios as `unsupported` with explicit reason.
      - In `my-machine`, adapts plan within declared host memory/context bounds.
    """
    if profile == "stress" and not allow_stress:
        raise ValueError("Stress profile requires explicit opt-in (`--allow-stress`).")

    grid = build_speed_grid_24(
        seed=seed,
        repeats=2 if profile == "quick" else 3,
        warmup_calls=1,
    )
    fixtures = build_fixed_text_fixtures(seed=seed)

    if profile == "quick":
        # High-signal subset targeting <= 3 min: 256/2048/8192 x 64/512 across c=1,2 + 3 core fixtures
        chosen_ids = {
            "spd_in256_out64_c1",
            "spd_in256_out512_c1",
            "spd_in2048_out64_c1",
            "spd_in2048_out512_c1",
            "spd_in8192_out64_c1",
            "spd_in2048_out64_c2",
        }
        selected = [s for s in grid if s.scenario_id in chosen_ids]
        selected += [f for f in fixtures if f.scenario_id in ("fix_el_chat", "fix_en_chat", "fix_structured_json")]
        default_budget = 180.0
    elif profile == "standard":
        selected = list(grid) + list(fixtures)
        default_budget = 1800.0
    elif profile == "sustained":
        # Steady fixed workload across time windows (e.g., 15m)
        base_s = next(s for s in grid if s.scenario_id == "spd_in2048_out512_c1")
        selected = [dataclasses.replace(base_s, scenario_id="spd_sustained_in2048_out512_c1", repeats=20, warmup_calls=2)]
        default_budget = 900.0
    elif profile == "stress":
        selected = [s for s in grid if s.input_tokens_target in (2048, 8192) and s.concurrency in (1, 2, 4)]
        default_budget = 600.0
    else:
        raise ValueError(f"Unknown speed profile '{profile}'. Choose quick | standard | sustained | stress.")

    eff_budget = budget_seconds if budget_seconds is not None else default_budget
    hp = host_profile or detect_client_host_profile()
    mem_gb = hp.get("unified_memory_gb") or hp.get("discrete_vram_gb") or hp.get("system_ram_gb")

    planned_entries: List[Dict[str, Any]] = []
    unsupported_entries: List[Dict[str, Any]] = []
    adaptations: List[str] = []

    for sc in selected:
        req_ctx = sc.input_tokens_target + sc.output_tokens_target + 128
        if model_context_limit and req_ctx > model_context_limit:
            unsupported_entries.append({
                "scenario_id": sc.scenario_id,
                "status": "unsupported",
                "reason": f"required_tokens={req_ctx} exceeds model context_limit={model_context_limit}",
            })
            continue
        if mode == "my-machine" and isinstance(mem_gb, (int, float)) and mem_gb < 24.0 and sc.concurrency > 2:
            adaptations.append(f"{sc.scenario_id}: capped concurrency {sc.concurrency}->2 due to host memory {mem_gb} GB (my-machine mode)")
            sc = dataclasses.replace(sc, concurrency=2)
        planned_entries.append({
            "scenario": sc,
            "metadata": sc.metadata_dict(),
        })

    # Conservative pre-flight estimate (assuming ~35 tok/s local decode, ~400 tok/s prefill)
    total_requests = sum((e["scenario"].warmup_calls + e["scenario"].repeats * e["scenario"].concurrency) for e in planned_entries)
    total_in_tokens = sum(e["scenario"].input_tokens_target * (e["scenario"].warmup_calls + e["scenario"].repeats * e["scenario"].concurrency) for e in planned_entries)
    total_out_tokens = sum(e["scenario"].output_tokens_target * (e["scenario"].warmup_calls + e["scenario"].repeats * e["scenario"].concurrency) for e in planned_entries)
    est_s = sum(
        (e["scenario"].warmup_calls + e["scenario"].repeats) * (
            e["scenario"].input_tokens_target / 400.0 + e["scenario"].output_tokens_target / 35.0 + 0.35
        )
        for e in planned_entries
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "speed_suite_version": SPEED_SUITE_VERSION,
        "model": model,
        "profile": profile,
        "mode": mode,
        "seed": seed,
        "budget_seconds": eff_budget,
        "arrival_mode": "open_loop_arrival_rate" if arrival_rate_rps else "closed_loop_concurrency",
        "arrival_rate_rps": arrival_rate_rps,
        "total_scenarios": len(planned_entries),
        "unsupported_scenarios": unsupported_entries,
        "adaptations": adaptations,
        "total_requests_planned": total_requests,
        "total_warmup_calls": sum(e["scenario"].warmup_calls for e in planned_entries),
        "estimated_input_tokens": total_in_tokens,
        "estimated_output_tokens": total_out_tokens,
        "estimated_duration_s": round(est_s, 1),
        "estimated_duration_min": round(est_s / 60.0, 2),
        "host_memory_gb": mem_gb,
        "entries": planned_entries,
    }


def _execute_scenario(
    sc: SpeedScenario,
    *,
    model: str,
    base_url: str,
    api_key: str,
    request_fn: Callable[..., RequestTimingRecord],
    deadline_ts: Optional[float],
    arrival_rate_rps: Optional[float] = None,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
    sample_memory: bool = True,
) -> Dict[str, Any]:
    """Execute warmups (excluded from sample!) + measured repeats + post-window quality grading."""
    warmups: List[RequestTimingRecord] = []
    for w_i in range(sc.warmup_calls):
        if deadline_ts and time.perf_counter() >= deadline_ts:
            break
        w_rec = request_fn(
            base_url=base_url, api_key=api_key, model=model, messages=sc.messages,
            max_tokens=sc.output_tokens_target, temperature=0.0, seed=sc.seed,
            tools=sc.tools, request_id=f"{sc.scenario_id}_warmup_{w_i}", scenario_id=sc.scenario_id,
        )
        warmups.append(w_rec)

    measured: List[RequestTimingRecord] = []
    consecutive_errors = 0
    escalation_aborted_reason: Optional[str] = None
    scheduled_total = sc.repeats * sc.concurrency
    provisional_partial = False

    mem: Optional[MemorySampler] = MemorySampler() if sample_memory else None
    if mem is not None:
        mem.__enter__()
    try:
        for rep_i in range(sc.repeats):
            if deadline_ts and time.perf_counter() >= deadline_ts:
                provisional_partial = True
                break
            if consecutive_errors >= 3:
                escalation_aborted_reason = "circuit_breaker: >=3 consecutive HTTP/connection errors"
                break

            def _make_msgs(slot: int) -> List[Dict[str, Any]]:
                if sc.cache_policy == "shared_prefix_reuse":
                    return list(sc.messages)
                # Inject unique prefix salt to avoid accidental prefix cache hit
                salt = f"r{rep_i}_c{slot}_s{sc.seed}"
                out_m = [dict(m) for m in sc.messages]
                if out_m:
                    out_m[-1] = {**out_m[-1], "content": f"[REQ_ID={salt}]\n{out_m[-1]['content']}"}
                return out_m

            if sc.concurrency <= 1 and not arrival_rate_rps:
                t_sched = clock_ns()
                rec = request_fn(
                    base_url=base_url, api_key=api_key, model=model, messages=_make_msgs(0),
                    max_tokens=sc.output_tokens_target, temperature=0.0, seed=sc.seed + rep_i,
                    tools=sc.tools, request_id=f"{sc.scenario_id}_r{rep_i}_c0", scenario_id=sc.scenario_id,
                    t_scheduled_ns=t_sched,
                )
                measured.append(rec)
                if rec.status != "ok":
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0
            else:
                # Concurrent batch (closed-loop fixed concurrency OR open-loop arrival rate)
                interval_s = (1.0 / arrival_rate_rps) if (arrival_rate_rps and arrival_rate_rps > 0) else 0.0
                t_batch_start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, sc.concurrency)) as pool:
                    futs = []
                    for c_i in range(sc.concurrency):
                        if interval_s > 0 and c_i > 0:
                            sleep_s = (t_batch_start + c_i * interval_s) - time.perf_counter()
                            if sleep_s > 0:
                                time.sleep(sleep_s)
                        if deadline_ts and time.perf_counter() >= deadline_ts:
                            provisional_partial = True
                            t_now = clock_ns()
                            measured.append(
                                RequestTimingRecord(
                                    request_id=f"{sc.scenario_id}_r{rep_i}_c{c_i}",
                                    scenario_id=sc.scenario_id, streamed=True,
                                    status="dropped_before_send", error="budget_expired_before_send",
                                    stop_reason="dropped",
                                    t_scheduled_ns=t_now, t_send_ns=t_now,
                                    t_first_real_token_ns=None, t_first_visible_text_ns=None,
                                    t_first_tool_action_ns=None, t_last_content_ns=None,
                                    t_stream_end_ns=t_now,
                                )
                            )
                            continue
                        t_sched = clock_ns()
                        futs.append(
                            pool.submit(
                                request_fn,
                                base_url=base_url, api_key=api_key, model=model, messages=_make_msgs(c_i),
                                max_tokens=sc.output_tokens_target, temperature=0.0, seed=sc.seed + rep_i * 10 + c_i,
                                tools=sc.tools, request_id=f"{sc.scenario_id}_r{rep_i}_c{c_i}", scenario_id=sc.scenario_id,
                                t_scheduled_ns=t_sched,
                            )
                        )
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        measured.append(rec)
                        if rec.status != "ok":
                            consecutive_errors += 1
                        else:
                            consecutive_errors = 0
    finally:
        if mem is not None:
            mem.__exit__(None, None, None)

    # Grade quality strictly AFTER inference window closes (never pollutes timing!)
    for rec in measured:
        q_ok, q_det = verify_fixture_quality(sc, rec)
        rec.t_grade_end_ns = clock_ns()
        rec.grading_overhead_ms = round(max(0.0, (rec.t_grade_end_ns - rec.t_stream_end_ns) / 1e6), 4)
        rec.quality_passed = q_ok
        rec.quality_details = q_det

    ok_recs = [r for r in measured if r.status == "ok"]
    ttfts = [r.ttft_ms for r in ok_recs if r.ttft_ms is not None]
    dec_exact = [r.decode_tps for r in ok_recs if r.decode_tps is not None]
    dec_proxy = [r.decode_tps_proxy for r in ok_recs if r.decode_tps_proxy is not None]
    e2e_list = [r.e2e_stream_ms for r in ok_recs]
    pooled_itl = [g for r in ok_recs for g in r.itl_ms]
    pooled_icl = [g for r in ok_recs for g in r.inter_chunk_latency_ms]
    req_p99_itls = [linear_quantile(r.itl_ms, 0.99) for r in ok_recs if len(r.itl_ms) >= 2]
    req_p99_itls_clean = [v for v in req_p99_itls if v is not None]

    win_tp = compute_window_throughput(
        measured,
        scheduled_total=scheduled_total,
        sla_max_ttft_ms=sc.sla_max_ttft_ms,
        sla_max_e2e_ms=sc.sla_max_e2e_ms,
    )

    cached_vals = [r.cached_tokens for r in ok_recs if r.cached_tokens is not None]
    in_vals = [r.input_tokens for r in ok_recs if r.input_tokens is not None]
    out_vals = [r.output_tokens for r in ok_recs if r.output_tokens is not None]
    cache_hit_pct = (
        round(100.0 * sum(cached_vals) / max(sum(in_vals), 1), 2)
        if (cached_vals and in_vals and sum(in_vals) > 0)
        else None
    )

    # Sustained window drift (explicitly NOT labeled thermal throttling unless independent sensor proves it!)
    sustained_windows: List[Dict[str, Any]] = []
    if len(ok_recs) >= 4:
        w_sz = max(2, len(ok_recs) // 4)
        for wi in range(0, len(ok_recs), w_sz):
            sl = ok_recs[wi : wi + w_sz]
            sl_tps = [r.decode_tps if r.decode_tps is not None else r.decode_tps_proxy for r in sl]
            sl_tps_clean = [v for v in sl_tps if v is not None]
            sustained_windows.append({
                "window_index": len(sustained_windows),
                "n": len(sl),
                "decode_tps_p50": linear_quantile(sl_tps_clean, 0.50),
                "ttft_ms_p50": linear_quantile([r.ttft_ms for r in sl if r.ttft_ms is not None], 0.50),
            })

    return {
        "scenario": sc.metadata_dict(),
        "status": "aborted_circuit_breaker" if escalation_aborted_reason else ("provisional_partial" if provisional_partial else "complete"),
        "aborted_reason": escalation_aborted_reason,
        "warmup_calls_executed": len(warmups),
        "measured_requests_count": len(measured),
        "first_observed_call_ttft_ms": warmups[0].ttft_ms if warmups else (measured[0].ttft_ms if measured else None),
        "ttft_ms": summarize_distribution(ttfts, unit="ms", source="client_monotonic_first_real_token"),
        "e2e_stream_ms": summarize_distribution(e2e_list, unit="ms", source="client_monotonic_stream_end"),
        "decode_tps_exact": summarize_distribution(dec_exact, unit="tok/s", source="exact_per_token_(N-1)/(t_last-t_first)"),
        "decode_tps_proxy": summarize_distribution(dec_proxy, unit="tok/s", source="chunk_batched_or_e2e_proxy"),
        "itl_ms_pooled": summarize_distribution(pooled_itl, unit="ms", source="verified_per_token_gaps"),
        "inter_chunk_latency_ms": summarize_distribution(pooled_icl, unit="ms", source="sse_chunk_arrival_gaps"),
        "median_of_request_itl_p99_ms": linear_quantile(req_p99_itls_clean, 0.50) if req_p99_itls_clean else None,
        "window_throughput": win_tp,
        "tokens": {
            "input_target": sc.input_tokens_target,
            "input_actual_mean": round(sum(in_vals) / len(in_vals), 1) if in_vals else None,
            "input_deviation_pct": round(100.0 * ((sum(in_vals) / len(in_vals)) - sc.input_tokens_target) / max(sc.input_tokens_target, 1), 2) if in_vals else None,
            "output_target": sc.output_tokens_target,
            "output_actual_mean": round(sum(out_vals) / len(out_vals), 1) if out_vals else None,
            "cached_tokens_total": sum(cached_vals) if cached_vals else None,
            "cache_hit_rate_pct": cache_hit_pct,
        },
        "resources": {
            "peak_rss_gb": mem.peak_rss_gb if (mem and mem.peak_rss_gb > 0) else None,
            "peak_footprint_gb": mem.peak_footprint_gb if (mem and mem.peak_footprint_gb > 0) else None,
            "swap_delta_mb": mem.swap_delta_mb if mem else None,
            "temperature_c": None,
            "power_watts": None,
            "energy_j_per_success": None,
            "sources": {
                "rss": "psutil_inference_process_tree" if mem else "skipped_mock",
                "footprint": "macos_top_or_nvidia_smi" if mem else "skipped_mock",
                "temperature": "unavailable",
                "power": "unavailable",
            },
        },
        "sustained_windows": sustained_windows,
        "raw_timings": [r.to_dict() for r in measured],
    }


def run_speed_benchmark(
    *,
    model: str,
    profile: str = "quick",
    mode: str = "my-machine",
    seed: int = 42,
    budget_seconds: Optional[float] = None,
    base_url: Optional[str] = None,
    backend_name: str = "omlx",
    out_dir: pathlib.Path,
    dry_run: bool = False,
    allow_stress: bool = False,
    arrival_rate_rps: Optional[float] = None,
    local_only: bool = True,
    request_fn: Optional[Callable[..., RequestTimingRecord]] = None,
    provenance: str = "real_local_host",
) -> Dict[str, Any]:
    """Execute the complete speed benchmark suite and save structured `speed_results.json` + HTML/MD."""
    from bench_tc.core import engine as w1

    eff_url = base_url or w1.DEFAULT_OMLX_BASE_URL
    if local_only and not is_loopback_url(eff_url) and request_fn is None:
        raise ValueError(f"Refusing non-loopback endpoint '{sanitize_endpoint_url(eff_url)}' in local-only speed mode.")

    api_key = w1.load_omlx_api_key() if ":8000" in eff_url else ""
    doc_info: Dict[str, Any] = run_doctor(local_only=local_only, base_url=eff_url) if request_fn is None else {
        "client_host": detect_client_host_profile(),
        "inference_host": {"location": "mock_or_injected", "inherits_client_hardware": False},
        "discovered_models": [],
    }
    ctx_lim: Optional[int] = None
    for m in doc_info.get("discovered_models") or []:
        if isinstance(m, dict) and m.get("id") == model:
            ctx_lim = m.get("context_limit")
            break

    plan = select_speed_plan(
        model=model, profile=profile, mode=mode, seed=seed,
        budget_seconds=budget_seconds, model_context_limit=ctx_lim,
        allow_stress=allow_stress, arrival_rate_rps=arrival_rate_rps,
        host_profile=doc_info["client_host"],
    )

    if dry_run:
        plan_public = {k: v for k, v in plan.items() if k != "entries"}
        plan_public["scenarios"] = [e["metadata"] for e in plan["entries"]]
        plan_public["dry_run"] = True
        return plan_public

    out_dir.mkdir(parents=True, exist_ok=True)
    fn = request_fn or stream_openai_http_request
    deadline = (time.perf_counter() + float(plan["budget_seconds"])) if plan.get("budget_seconds") else None

    scenario_results: List[Dict[str, Any]] = []
    any_partial = False
    for entry in plan["entries"]:
        if deadline and time.perf_counter() >= deadline:
            any_partial = True
            break
        sc: SpeedScenario = entry["scenario"]
        sres = _execute_scenario(
            sc, model=model, base_url=eff_url, api_key=api_key,
            request_fn=fn, deadline_ts=deadline, arrival_rate_rps=arrival_rate_rps,
            sample_memory=(request_fn is None),
        )
        if sres["status"] != "complete":
            any_partial = True
        scenario_results.append(sres)

    # Paired Prefix Cache Reuse test (same 2048-token prompt twice when within budget)
    prefix_pair_result: Optional[Dict[str, Any]] = None
    if not any_partial and (deadline is None or time.perf_counter() < deadline - 5.0):
        shared_prompt = _build_filler_prompt(2048, seed + 777, unique_tag=f"CACHE_TEST_{seed}")
        shared_msgs = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": shared_prompt}]
        r_first = fn(base_url=eff_url, api_key=api_key, model=model, messages=shared_msgs, max_tokens=64, temperature=0.0, seed=seed, request_id="cache_pair_first", scenario_id="prefix_cache_pair")
        r_second = fn(base_url=eff_url, api_key=api_key, model=model, messages=shared_msgs, max_tokens=64, temperature=0.0, seed=seed, request_id="cache_pair_second", scenario_id="prefix_cache_pair")
        cold_verified = bool(r_first.cached_tokens == 0)
        speedup = (
            round(r_first.ttft_ms / r_second.ttft_ms, 3)
            if (r_first.ttft_ms and r_second.ttft_ms and r_second.ttft_ms > 0.05)
            else None
        )
        prefix_pair_result = {
            "first_call_ttft_ms": r_first.ttft_ms,
            "second_call_ttft_ms": r_second.ttft_ms,
            "first_cached_tokens": r_first.cached_tokens,
            "second_cached_tokens": r_second.cached_tokens,
            "cold_cache_verified": cold_verified,
            "ttft_reuse_speedup_x": speedup,
            "note": "Cold cache verified on first call" if cold_verified else "Cache state unverified (first call may already be warm or server omits cached_tokens)",
        }

    # Headline summary metrics (strictly separating TTFT, per-request decode, and total throughput!)
    c1_results = [r for r in scenario_results if r["scenario"]["concurrency"] == 1]
    all_ttft_p50s = [r["ttft_ms"]["p50"] for r in c1_results if r["ttft_ms"]["p50"] is not None]
    all_dec_exact = [r["decode_tps_exact"]["p50"] for r in c1_results if r["decode_tps_exact"]["p50"] is not None]
    all_dec_proxy = [r["decode_tps_proxy"]["p50"] for r in c1_results if r["decode_tps_proxy"]["p50"] is not None]
    all_total_tps = [r["window_throughput"]["total_output_tps"] for r in scenario_results if r["window_throughput"]["total_output_tps"] is not None]
    all_goodput = [r["window_throughput"]["goodput_rpm"] for r in scenario_results if r["window_throughput"]["goodput_rpm"] is not None]
    peaks = [r["resources"]["peak_footprint_gb"] for r in scenario_results if r["resources"]["peak_footprint_gb"] is not None]

    validity_status = "provisional_partial" if any_partial else ("complete_with_unsupported" if plan["unsupported_scenarios"] else "complete")
    model_meta = fingerprint_model_metadata(model, backend=backend_name, base_url=sanitize_endpoint_url(eff_url), hw=doc_info["client_host"], max_context=ctx_lim or 0)

    from bench_tc.core.telemetry import measure_harness_overhead

    overhead_info = measure_harness_overhead(repeats=8) if request_fn is None else {"skipped_in_mock": True}
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "speed_suite_version": SPEED_SUITE_VERSION,
        "run_id": out_dir.name,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "provenance": provenance,
        "validity_status": validity_status,
        "harness_overhead": overhead_info,
        "model": model,
        "metadata": model_meta,
        "backend": backend_name,
        "endpoint": sanitize_endpoint_url(eff_url),
        "profile": profile,
        "mode": mode,
        "seed": seed,
        "client_host": doc_info["client_host"],
        "inference_host": doc_info["inference_host"],
        "plan_summary": {k: v for k, v in plan.items() if k != "entries"},
        "headline": {
            "ttft_p50_ms": linear_quantile(all_ttft_p50s, 0.50),
            "per_request_decode_tps_p50": linear_quantile(all_dec_exact, 0.50),
            "per_request_decode_tps_proxy_p50": linear_quantile(all_dec_proxy, 0.50),
            "peak_total_throughput_tps": round(max(all_total_tps), 2) if all_total_tps else None,
            "goodput_rpm_median": linear_quantile(all_goodput, 0.50),
            "peak_memory_gb": round(max(peaks), 2) if peaks else None,
            "scenarios_completed": len(scenario_results),
            "scenarios_planned": plan["total_scenarios"],
            "scenarios_unsupported": len(plan["unsupported_scenarios"]),
        },
        "prefix_cache_pair": prefix_pair_result,
        "scenarios": scenario_results,
        "unsupported_scenarios": plan["unsupported_scenarios"],
    }
    (out_dir / "speed_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def compare_speed_runs(run_a_path: pathlib.Path, run_b_path: pathlib.Path) -> Dict[str, Any]:
    """
    Compare two speed runs strictly on matched equivalent conditions (`scenario_id`,
    `concurrency`, `cache_policy`, `input_tokens_target`, `output_tokens_target`).
    Explicitly shows what changed (quantization vs hardware host vs engine) and what
    conclusions are permitted! Direction: B vs A (`speedup_b_over_a = B / A`, `delta = B - A`).
    """
    def _load(p: pathlib.Path) -> Dict[str, Any]:
        fp = p / "speed_results.json" if p.is_dir() else p
        return json.loads(fp.read_text(encoding="utf-8"))

    a = _load(run_a_path)
    b = _load(run_b_path)

    map_a = {s["scenario"]["scenario_id"]: s for s in a.get("scenarios") or []}
    map_b = {s["scenario"]["scenario_id"]: s for s in b.get("scenarios") or []}
    common_ids = sorted(set(map_a) & set(map_b))

    changes: List[str] = []
    if a.get("model") != b.get("model"):
        changes.append(f"model: {a.get('model')} -> {b.get('model')}")
    qa = (a.get("metadata") or {}).get("quantization")
    qb = (b.get("metadata") or {}).get("quantization")
    if qa != qb:
        changes.append(f"quantization: {qa} -> {qb}")
    if a.get("backend") != b.get("backend"):
        changes.append(f"backend: {a.get('backend')} -> {b.get('backend')}")
    ha = (a.get("inference_host") or {}).get("cpu")
    hb = (b.get("inference_host") or {}).get("cpu")
    if ha != hb:
        changes.append(f"inference_host: {ha} -> {hb}")

    matched_rows: List[Dict[str, Any]] = []
    mismatched_rows: List[Dict[str, Any]] = []

    for sid in common_ids:
        sa, sb = map_a[sid], map_b[sid]
        ca, cb = sa["scenario"], sb["scenario"]
        incompat: List[str] = []
        for fld in ("concurrency", "cache_policy", "input_tokens_target", "output_tokens_target"):
            if ca.get(fld) != cb.get(fld):
                incompat.append(f"{fld}: {ca.get(fld)} vs {cb.get(fld)}")
        if incompat:
            mismatched_rows.append({"scenario_id": sid, "reasons": incompat})
            continue
        ttft_a = sa["ttft_ms"]["p50"]
        ttft_b = sb["ttft_ms"]["p50"]
        dec_a = sa["decode_tps_exact"]["p50"] if sa["decode_tps_exact"]["p50"] is not None else sa["decode_tps_proxy"]["p50"]
        dec_b = sb["decode_tps_exact"]["p50"] if sb["decode_tps_exact"]["p50"] is not None else sb["decode_tps_proxy"]["p50"]
        tp_a = sa["window_throughput"]["total_output_tps"]
        tp_b = sb["window_throughput"]["total_output_tps"]
        matched_rows.append({
            "scenario_id": sid,
            "concurrency": ca["concurrency"],
            "cache_policy": ca["cache_policy"],
            "ttft_p50_ms_a": ttft_a,
            "ttft_p50_ms_b": ttft_b,
            "ttft_ratio_a_over_b": round(ttft_a / ttft_b, 3) if (ttft_a and ttft_b and ttft_b > 0) else None,
            "decode_tps_a": dec_a,
            "decode_tps_b": dec_b,
            "decode_speedup_b_over_a": round(dec_b / dec_a, 3) if (dec_a and dec_b and dec_a > 0) else None,
            "total_tps_a": tp_a,
            "total_tps_b": tp_b,
            "throughput_speedup_b_over_a": round(tp_b / tp_a, 3) if (tp_a and tp_b and tp_a > 0) else None,
        })

    ratios = [r["decode_speedup_b_over_a"] for r in matched_rows if r["decode_speedup_b_over_a"] is not None]
    tp_ratios = [r["throughput_speedup_b_over_a"] for r in matched_rows if r["throughput_speedup_b_over_a"] is not None]
    compatible = len(matched_rows) > 0 and len(mismatched_rows) == 0

    return {
        "schema_version": SCHEMA_VERSION,
        "metric": "speed",
        "direction": "B / A",
        "run_a": a.get("run_id"),
        "run_b": b.get("run_id"),
        "model_a": a.get("model"),
        "model_b": b.get("model"),
        "compatible": compatible,
        "what_changed": changes,
        "permitted_conclusions": (
            [f"Direct comparison valid across {len(matched_rows)} matched scenario(s); do NOT extrapolate to untested hosts or global rankings."]
            if compatible
            else ["Incompatible or non-overlapping speed conditions; no headline speedup ratio allowed."]
        ),
        "matched_scenarios": len(matched_rows),
        "mismatched_scenarios": mismatched_rows,
        "median_decode_speedup_b_over_a": linear_quantile(ratios, 0.50) if (compatible and ratios) else None,
        "median_throughput_speedup_b_over_a": linear_quantile(tp_ratios, 0.50) if (compatible and tp_ratios) else None,
        "rows": matched_rows,
    }


def cmd_speed(
    *,
    model: Optional[str] = None,
    profile: str = "quick",
    mode: str = "my-machine",
    seed: int = 42,
    budget: Optional[str] = None,
    base_url: Optional[str] = None,
    backend: str = "omlx",
    out_dir: Optional[pathlib.Path] = None,
    dry_run: bool = False,
    allow_stress: bool = False,
    arrival_rate: Optional[float] = None,
    local_only: bool = True,
    as_json: bool = False,
) -> int:
    from bench_tc.core import engine as w1

    eff_model = model
    if not eff_model:
        doc = run_doctor(local_only=local_only, base_url=base_url)
        disc = doc.get("discovered_models") or []
        if disc:
            eff_model = str(disc[0]["id"])
            if not base_url and disc[0].get("base_url"):
                base_url = str(disc[0]["base_url"])
        elif dry_run:
            eff_model = w1.DEFAULT_MODELS_ORDERED[0]
        else:
            msg = "No live local model detected for `bench-tc speed`. Start a local server (oMLX/Ollama/LM Studio/vLLM) or pass --model and --base-url."
            if as_json:
                print(json.dumps({"status": "error", "error": msg, "doctor": doc}, indent=2, ensure_ascii=False))
            else:
                print(f"[SPEED ERROR] {msg}")
            return 2

    budget_s = parse_duration_seconds(budget) if budget else None
    run_id = f"speed-{profile}-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    target_dir = (out_dir or (w1.ROOT_DIR / "runs")) / run_id

    try:
        res = run_speed_benchmark(
            model=eff_model, profile=profile, mode=mode, seed=seed,
            budget_seconds=budget_s, base_url=base_url, backend_name=backend,
            out_dir=target_dir, dry_run=dry_run, allow_stress=allow_stress,
            arrival_rate_rps=arrival_rate, local_only=local_only,
        )
    except ValueError as exc:
        if as_json:
            print(json.dumps({"status": "error", "error": str(exc)}, indent=2, ensure_ascii=False))
        else:
            print(f"[SPEED ERROR] {exc}")
        return 2
    if not dry_run:
        try:
            from bench_tc.reports.speed_report import render_speed_report_html
            html = render_speed_report_html(res)
            (target_dir / "speed_report.html").write_text(html, encoding="utf-8")
        except Exception:
            pass
    if as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif dry_run:
        print(f"[SPEED DRY-RUN] model={res['model']} | profile={res['profile']} | mode={res['mode']} | seed={res['seed']}")
        print(f"  Planned scenarios: {res['total_scenarios']} (unsupported={len(res['unsupported_scenarios'])}) | requests={res['total_requests_planned']} (warmups={res['total_warmup_calls']})")
        print(f"  Est. tokens: in~{res['estimated_input_tokens']} / out~{res['estimated_output_tokens']} | Est. duration: ~{res['estimated_duration_min']} min (budget={res['budget_seconds']}s)")
        for s in res["scenarios"][:10]:
            print(f"    - {s['scenario_id']:<24} in={s['input_tokens_target']:<6} out={s['output_tokens_target']:<4} c={s['concurrency']} reps={s['repeats']} warm={s['warmup_calls']} cache={s['cache_policy']}")
        if len(res["scenarios"]) > 10:
            print(f"    ... +{len(res['scenarios']) - 10} more scenario(s)")
    else:
        hl = res["headline"]
        print(f"[SPEED] {res['model']} ({res['profile']} / {res['mode']} / {res['validity_status']})")
        print(f"  TTFT p50: {hl['ttft_p50_ms']} ms | Per-req decode p50: {hl['per_request_decode_tps_p50'] or hl['per_request_decode_tps_proxy_p50']} tok/s | Peak total throughput: {hl['peak_total_throughput_tps']} tok/s | Goodput: {hl['goodput_rpm_median']} req/min")
        print(f"  Saved -> {target_dir / 'speed_results.json'}")
    if not dry_run and res.get("validity_status") == "provisional_partial":
        return 3
    return 0
