"""
Multi-provider LLM Client Extensions:
  - Native Anthropic Messages API & Google Gemini API adapters (unified response format)
  - Exponential backoff + jitter retry for HTTP 429 / 502 / 503 / 504
  - Auto-discovery of live local models across oMLX, Splash, Ollama, LM Studio, vLLM
  - Per-model cost estimation ($ USD) from config/models.yaml pricing tables
  - Prompted tool-calling fallback (`--tool-mode prompted`) for non-tool-template models
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Retry / Backoff helper for remote APIs (429 / 5xx)
# ---------------------------------------------------------------------------

RETRYABLE_HTTP = {429, 500, 502, 503, 504}


def urlopen_with_retry(req: urllib.request.Request, timeout: float = 120.0, max_retries: int = 3) -> Any:
    """Execute urllib.request.urlopen with exponential backoff + Retry-After support on 429/5xx."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in RETRYABLE_HTTP and attempt < max_retries:
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    delay = float(ra) if ra else (1.5 * (2**attempt) + random.uniform(0.1, 0.6))
                except ValueError:
                    delay = 1.5 * (2**attempt) + random.uniform(0.1, 0.6)
                time.sleep(min(delay, 30.0))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(1.0 * (2**attempt) + random.uniform(0.05, 0.3))
                continue
            raise
    if last_err:
        raise last_err
    raise RuntimeError("urlopen_with_retry exhausted without response")


# ---------------------------------------------------------------------------
# Native Anthropic Messages API translation
# ---------------------------------------------------------------------------

def _openai_msgs_to_anthropic(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    system_parts: List[str] = []
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        if role == "system":
            system_parts.append(str(content or ""))
            continue
        if role == "tool":
            out.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": str(m.get("tool_call_id") or "call_0"),
                    "content": str(content or ""),
                }],
            })
            continue
        if role == "assistant" and m.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            if content:
                blocks.append({"type": "text", "text": str(content)})
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed = {}
                blocks.append({
                    "type": "tool_use",
                    "id": str(tc.get("id") or "call_0"),
                    "name": str(fn.get("name") or ""),
                    "input": parsed,
                })
            out.append({"role": "assistant", "content": blocks})
            continue
        if isinstance(content, list):
            blocks = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    blocks.append({"type": "text", "text": str(part.get("text", ""))})
                elif part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url", ""))
                    dm = re.match(r"^data:([^;]+);base64,(.+)$", url, flags=re.DOTALL)
                    if dm:
                        blocks.append({
                            "type": "image",
                            "source": {"type": "base64", "media_type": dm.group(1), "data": dm.group(2)},
                        })
            out.append({"role": role if role in ("user", "assistant") else "user", "content": blocks or [{"type": "text", "text": ""}]})
        else:
            out.append({"role": role if role in ("user", "assistant") else "user", "content": str(content or "")})
    return "\n\n".join(p for p in system_parts if p), out


def _openai_tools_to_anthropic(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    res = []
    for t in tools:
        fn = t.get("function") or t
        res.append({
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    return res


def call_anthropic_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 180.0,
    stream: bool = True,
) -> Tuple[Dict[str, Any], Optional[float]]:
    """Call native Anthropic /v1/messages with true SSE streaming (falling back cleanly to JSON) + TTFT & ITL."""
    sys_prompt, ant_msgs = _openai_msgs_to_anthropic(messages)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": ant_msgs,
        "max_tokens": max(64, int(max_tokens)),
        "temperature": temperature,
    }
    if stream:
        payload["stream"] = True
    if sys_prompt:
        payload["system"] = sys_prompt
    if tools:
        payload["tools"] = _openai_tools_to_anthropic(tools)

    url = base_url.rstrip("/") + "/messages"
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    with urlopen_with_retry(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            text_parts: List[str] = []
            think_parts: List[str] = []
            tool_builders: Dict[int, Dict[str, Any]] = {}
            chunk_times: List[float] = []
            ttft: Optional[float] = None
            in_tok = 0
            out_tok = 0
            cached_tok = 0
            stop = "end_turn"
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data:"):
                    continue
                data_s = ln[5:].strip()
                if not data_s or data_s == "[DONE]":
                    continue
                try:
                    ev = json.loads(data_s)
                except Exception:
                    continue
                et = ev.get("type")
                now = time.perf_counter()
                if et == "message_start":
                    u = (ev.get("message") or {}).get("usage") or {}
                    in_tok = int(u.get("input_tokens") or in_tok)
                    cached_tok = int(u.get("cache_read_input_tokens") or cached_tok)
                elif et == "content_block_start":
                    idx = int(ev.get("index", 0))
                    cb = ev.get("content_block") or {}
                    if cb.get("type") == "tool_use":
                        if ttft is None:
                            ttft = now - t0
                        tool_builders[idx] = {
                            "id": str(cb.get("id") or f"call_{idx}"),
                            "name": str(cb.get("name") or ""),
                            "args_parts": [],
                            "input": cb.get("input") or {},
                        }
                elif et == "content_block_delta":
                    idx = int(ev.get("index", 0))
                    delta = ev.get("delta") or {}
                    dt = delta.get("type")
                    has_real = (
                        (dt == "text_delta" and bool(delta.get("text")))
                        or (dt == "thinking_delta" and bool(delta.get("thinking")))
                        or (dt == "input_json_delta" and bool(delta.get("partial_json")))
                    )
                    if has_real:
                        if ttft is None:
                            ttft = max(1e-5, now - t0)
                        chunk_times.append(now)
                    if dt == "text_delta":
                        text_parts.append(str(delta.get("text") or ""))
                    elif dt == "thinking_delta":
                        think_parts.append(str(delta.get("thinking") or ""))
                    elif dt == "input_json_delta" and idx in tool_builders:
                        tool_builders[idx]["args_parts"].append(str(delta.get("partial_json") or ""))
                elif et == "message_delta":
                    stop = str((ev.get("delta") or {}).get("stop_reason") or stop)
                    u = ev.get("usage") or {}
                    if u.get("output_tokens") is not None:
                        out_tok = int(u.get("output_tokens") or out_tok)
            tool_calls: List[Dict[str, Any]] = []
            for idx in sorted(tool_builders):
                tb = tool_builders[idx]
                args_str = "".join(tb["args_parts"]).strip() or json.dumps(tb["input"], ensure_ascii=False)
                tool_calls.append({
                    "id": tb["id"],
                    "type": "function",
                    "function": {"name": tb["name"], "arguments": args_str},
                })
            itl_ms = [round((chunk_times[i] - chunk_times[i - 1]) * 1000.0, 2) for i in range(1, len(chunk_times))]
            fin = "length" if stop == "max_tokens" else ("tool_calls" if stop == "tool_use" else "stop")
            return {
                "content": "".join(text_parts),
                "reasoning": "".join(think_parts),
                "tool_calls": tool_calls,
                "finish_reason": fin,
                "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok, "cached_tokens": cached_tok},
                "itl_ms": itl_ms,
                "streamed": True,
                "error": None,
            }, ttft
        raw = json.loads(resp.read().decode("utf-8"))
    # Non-streaming response: TTFT is unknown (NEVER masquerade E2E as TTFT!)
    ttft = None

    text_parts = []
    think_parts = []
    tool_calls = []
    for blk in raw.get("content") or []:
        bt = blk.get("type")
        if bt == "text":
            text_parts.append(str(blk.get("text", "")))
        elif bt == "thinking":
            think_parts.append(str(blk.get("thinking", "")))
        elif bt == "tool_use":
            tool_calls.append({
                "id": str(blk.get("id") or f"call_{len(tool_calls)}"),
                "type": "function",
                "function": {"name": str(blk.get("name", "")), "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False)},
            })
    usage = raw.get("usage") or {}
    stop = raw.get("stop_reason") or "stop"
    fin = "length" if stop == "max_tokens" else ("tool_calls" if stop == "tool_use" else "stop")
    return {
        "content": "".join(text_parts),
        "reasoning": "\n".join(think_parts),
        "tool_calls": tool_calls,
        "finish_reason": fin,
        "usage": {
            "prompt_tokens": int(usage.get("input_tokens") or 0),
            "completion_tokens": int(usage.get("output_tokens") or 0),
            "cached_tokens": int(usage.get("cache_read_input_tokens") or 0),
        },
        "itl_ms": [],
        "streamed": False,
        "error": None,
    }, ttft


# ---------------------------------------------------------------------------
# Native Google Gemini API translation
# ---------------------------------------------------------------------------

def _openai_msgs_to_gemini(messages: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    sys_texts: List[str] = []
    contents: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        if role == "system":
            sys_texts.append(str(content or ""))
            continue
        if role == "tool":
            contents.append({
                "role": "user",
                "parts": [{
                    "functionResponse": {
                        "name": str(m.get("name") or "tool"),
                        "response": {"result": str(content or "")},
                    }
                }],
            })
            continue
        g_role = "model" if role == "assistant" else "user"
        parts: List[Dict[str, Any]] = []
        if role == "assistant" and m.get("tool_calls"):
            if content:
                parts.append({"text": str(content)})
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed = {}
                parts.append({"functionCall": {"name": str(fn.get("name", "")), "args": parsed}})
        elif isinstance(content, list):
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "text":
                    parts.append({"text": str(p.get("text", ""))})
                elif p.get("type") == "image_url":
                    url = str((p.get("image_url") or {}).get("url", ""))
                    dm = re.match(r"^data:([^;]+);base64,(.+)$", url, flags=re.DOTALL)
                    if dm:
                        parts.append({"inlineData": {"mimeType": dm.group(1), "data": dm.group(2)}})
        else:
            parts.append({"text": str(content or "")})
        contents.append({"role": g_role, "parts": parts or [{"text": ""}]})
    sys_inst = {"parts": [{"text": "\n\n".join(sys_texts)}]} if sys_texts else None
    return sys_inst, contents


def call_gemini_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 180.0,
    stream: bool = True,
) -> Tuple[Dict[str, Any], Optional[float]]:
    """Call native Google Gemini streamGenerateContent?alt=sse (with automatic non-streaming fallback) + TTFT & ITL."""
    sys_inst, contents = _openai_msgs_to_gemini(messages)
    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max(64, int(max_tokens))},
    }
    if sys_inst:
        payload["systemInstruction"] = sys_inst
    if tools:
        decls = []
        for t in tools:
            fn = t.get("function") or t
            decls.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        payload["tools"] = [{"functionDeclarations": decls}]

    url = (
        f"{base_url.rstrip('/')}/models/{model}:streamGenerateContent?alt=sse"
        if stream else f"{base_url.rstrip('/')}/models/{model}:generateContent"
    )
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json", "x-goog-api-key": api_key}
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
    t0 = time.perf_counter()

    def _consume_gemini_parts(parts_list: List[Dict[str, Any]], text_acc: List[str], think_acc: List[str], tc_acc: List[Dict[str, Any]]) -> bool:
        got = False
        for p in parts_list:
            if p.get("thought") and p.get("text"):
                think_acc.append(str(p["text"]))
                got = True
            elif p.get("text"):
                text_acc.append(str(p["text"]))
                got = True
            elif "functionCall" in p:
                fc = p["functionCall"]
                tc_acc.append({
                    "id": f"call_{len(tc_acc)}",
                    "type": "function",
                    "function": {"name": str(fc.get("name", "")), "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False)},
                })
                got = True
        return got

    try:
        resp_cm = urlopen_with_retry(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if stream and e.code in (400, 404):
            req_fb = urllib.request.Request(
                f"{base_url.rstrip('/')}/models/{model}:generateContent",
                data=body_bytes, headers=headers, method="POST",
            )
            resp_cm = urlopen_with_retry(req_fb, timeout=timeout)
        else:
            raise

    with resp_cm as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            text_parts: List[str] = []
            think_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            chunk_times: List[float] = []
            ttft: Optional[float] = None
            um: Dict[str, Any] = {}
            fr = "STOP"
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data:"):
                    continue
                data_s = ln[5:].strip()
                if not data_s or data_s == "[DONE]":
                    continue
                try:
                    ch = json.loads(data_s)
                except Exception:
                    continue
                now = time.perf_counter()
                if ch.get("usageMetadata"):
                    um = ch["usageMetadata"]
                cand = ((ch.get("candidates") or [{}])[0]) or {}
                if cand.get("finishReason"):
                    fr = str(cand["finishReason"]).upper()
                parts = ((cand.get("content") or {}).get("parts")) or []
                if _consume_gemini_parts(parts, text_parts, think_parts, tool_calls):
                    if ttft is None:
                        ttft = max(1e-5, now - t0)
                    chunk_times.append(now)
            itl_ms = [round((chunk_times[i] - chunk_times[i - 1]) * 1000.0, 2) for i in range(1, len(chunk_times))]
            fin = "length" if "MAX_TOKENS" in fr else ("tool_calls" if tool_calls else "stop")
            return {
                "content": "".join(text_parts),
                "reasoning": "".join(think_parts),
                "tool_calls": tool_calls,
                "finish_reason": fin,
                "usage": {
                    "prompt_tokens": int(um.get("promptTokenCount") or 0),
                    "completion_tokens": int(um.get("candidatesTokenCount") or 0),
                    "cached_tokens": int(um.get("cachedContentTokenCount") or 0),
                },
                "itl_ms": itl_ms,
                "streamed": True,
                "error": None,
            }, ttft
        raw = json.loads(resp.read().decode("utf-8"))
    # Non-streaming response: TTFT is unknown (NEVER masquerade E2E as TTFT!)
    ttft = None

    cand = ((raw.get("candidates") or [{}])[0]) or {}
    parts = ((cand.get("content") or {}).get("parts")) or []
    text_parts = []
    think_parts = []
    tool_calls = []
    _consume_gemini_parts(parts, text_parts, think_parts, tool_calls)
    um = raw.get("usageMetadata") or {}
    fr = str(cand.get("finishReason") or "STOP").upper()
    fin = "length" if "MAX_TOKENS" in fr else ("tool_calls" if tool_calls else "stop")
    return {
        "content": "".join(text_parts),
        "reasoning": "\n".join(think_parts),
        "tool_calls": tool_calls,
        "finish_reason": fin,
        "usage": {
            "prompt_tokens": int(um.get("promptTokenCount") or 0),
            "completion_tokens": int(um.get("candidatesTokenCount") or 0),
            "cached_tokens": int(um.get("cachedContentTokenCount") or 0),
        },
        "itl_ms": [],
        "streamed": False,
        "error": None,
    }, ttft


# ---------------------------------------------------------------------------
# Auto-Discovery of Live Local Inference Servers
# ---------------------------------------------------------------------------

DEFAULT_DISCOVERY_ENDPOINTS: List[Tuple[str, str]] = [
    ("omlx", "http://127.0.0.1:8000/v1"),
    ("splash", "http://127.0.0.1:8001/v1"),
    ("ollama", "http://127.0.0.1:11434/v1"),
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("vllm", "http://127.0.0.1:8002/v1"),
]


def discover_live_models(
    extra_endpoints: Optional[List[Tuple[str, str, str]]] = None,
    omlx_api_key: str = "",
    timeout: float = 1.2,
) -> List[Dict[str, Any]]:
    """
    Probe local OpenAI-compatible inference servers (`GET /models`) so any user
    running oMLX, Splash, Ollama, LM Studio, or vLLM sees their live models immediately.
    """
    targets_by_url: Dict[str, Tuple[str, str, str]] = {}
    for name, url in DEFAULT_DISCOVERY_ENDPOINTS:
        u = url.rstrip("/")
        targets_by_url[u] = (name, u, omlx_api_key if name == "omlx" else "")
    for name, url, key in (extra_endpoints or []):
        u = url.rstrip("/")
        if u not in targets_by_url:
            targets_by_url[u] = (name, u, key or (omlx_api_key if ":8000" in u else ""))
        elif key and not targets_by_url[u][2]:
            targets_by_url[u] = (targets_by_url[u][0], u, key)
    targets = list(targets_by_url.values())

    discovered: List[Dict[str, Any]] = []
    for backend, base_url, key in targets:
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{base_url}/models", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    continue
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        rows = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            mid = row.get("id") or row.get("model") or row.get("name")
            if not mid:
                continue
            max_ctx = int(row.get("max_model_len") or row.get("context_length") or row.get("max_context_length") or 0)
            discovered.append({
                "id": str(mid),
                "backend": backend,
                "base_url": base_url,
                "max_context": max_ctx,
                "live": True,
            })
    return discovered


# ---------------------------------------------------------------------------
# Cost Accounting ($ USD per run)
# ---------------------------------------------------------------------------

def estimate_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    models_cfg: Dict[str, Any],
    cached_tokens: int = 0,
) -> float:
    """Compute estimated USD cost from config/models.yaml pricing (0.0 for local models)."""
    m_map = {m.get("id"): m for m in (models_cfg.get("models") or []) if isinstance(m, dict)}
    mc = m_map.get(model_id) or {}
    bc = (models_cfg.get("backends") or {}).get(mc.get("backend") or "omlx") or {}
    pricing = mc.get("pricing") or bc.get("pricing") or {}
    in_rate = float(pricing.get("input_per_1m_usd") or 0.0)
    out_rate = float(pricing.get("output_per_1m_usd") or 0.0)
    raw_cached = pricing.get("cached_input_per_1m_usd")
    cached_rate = float(raw_cached) if isinstance(raw_cached, (int, float)) else (in_rate * 0.25)
    uncached_in = max(0, int(prompt_tokens) - int(cached_tokens))
    cost = (uncached_in * in_rate + int(cached_tokens) * cached_rate + int(completion_tokens) * out_rate) / 1_000_000.0
    return round(cost, 6)


# ---------------------------------------------------------------------------
# Prompted Tool-Calling Fallback (`--tool-mode prompted`)
# ---------------------------------------------------------------------------

def inject_prompted_tools(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Render tool JSON schemas into a system instruction for models lacking native tool_calls."""
    specs = []
    for t in tools:
        fn = t.get("function") or t
        specs.append({
            "name": fn.get("name"),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {}),
        })
    tool_block = (
        "AVAILABLE TOOLS (Prompted Tool Protocol):\n"
        + json.dumps(specs, ensure_ascii=False, indent=2)
        + "\n\nTo call one or more tools, emit one block per call using EXACTLY:\n"
        '<tool_call>{"name": "<tool_name>", "arguments": { ... }}</tool_call>\n'
        "If no tool is needed, answer the user directly without <tool_call> tags."
    )
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = str(out[0].get("content", "")) + "\n\n" + tool_block
    else:
        out.insert(0, {"role": "system", "content": tool_block})
    return out


def parse_prompted_tool_calls(content: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract `<tool_call>{...}</tool_call>` blocks from raw text into OpenAI tool_calls format."""
    calls: List[Dict[str, Any]] = []
    for idx, m in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL)):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", {})
                calls.append({
                    "id": f"prompted_call_{idx}",
                    "type": "function",
                    "function": {
                        "name": str(obj["name"]),
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    },
                })
        except Exception:
            continue
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL).strip()
    return cleaned, calls
