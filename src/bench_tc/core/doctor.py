"""
Cross-Platform Hardware, Backend & Local Endpoint Diagnostics (`bench-tc doctor`).

Design invariants:
  - Strictly separates `client_host` (where bench-tc runs) from `inference_host`
    (where the model runs). Remote servers NEVER inherit client laptop hardware!
  - NEVER double-counts Unified Memory on Apple Silicon (`memory_architecture="unified"`,
    `unified_memory_gb=<GB>`, `discrete_vram_gb=None`). Discrete GPUs report
    `system_ram_gb` and `discrete_vram_gb` separately.
  - Missing sensors or unexposed values are strictly `None` (displayed as `N/A`),
    NEVER fabricated zeros.
  - Covers macOS/Apple Silicon, Linux CPU/CUDA, ROCm (`rocm-smi`), and Windows (`psutil`/WMIC)
    with zero mandatory CUDA stack or headless browser required!
  - `--local-only` probes ONLY documented local endpoints (oMLX, Splash, Ollama,
    LM Studio, llama.cpp, vLLM, SGLang, plus optional explicit local `--base-url`)
    with ZERO external cloud calls.
"""
from __future__ import annotations

import ipaddress
import json
import os
import platform
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench_tc.core.hardware import _run_cmd_out, detect_host_hardware
from bench_tc.core.schema import sanitize_endpoint_url

LOCAL_SPEED_ENDPOINTS: List[Tuple[str, str]] = [
    ("omlx", "http://127.0.0.1:8000/v1"),
    ("splash", "http://127.0.0.1:8001/v1"),
    ("ollama", "http://127.0.0.1:11434/v1"),
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("llamacpp", "http://127.0.0.1:8080/v1"),
    ("vllm", "http://127.0.0.1:8002/v1"),
    ("sglang", "http://127.0.0.1:30000/v1"),
]


def is_loopback_url(url: str) -> bool:
    """Return True strictly when URL targets localhost / loopback interface."""
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").strip().lower()
    except Exception:
        return False
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _detect_rocm_gpu() -> Tuple[Optional[str], Optional[float]]:
    if not shutil.which("rocm-smi"):
        return None, None
    out = _run_cmd_out(["rocm-smi", "--showproductname", "--showmeminfo", "vram"], timeout=3.0)
    if not out:
        return None, None
    name_m = re.search(r"Card series:\s*(.+)", out, re.IGNORECASE)
    mem_m = re.search(r"VRAM Total Memory \(B\):\s*(\d+)", out, re.IGNORECASE)
    name = name_m.group(1).strip() if name_m else "AMD ROCm GPU"
    vram_gb = round(int(mem_m.group(1)) / (1024.0**3), 1) if mem_m else None
    return name, vram_gb


def _detect_windows_hardware() -> Dict[str, Any]:
    ram_gb: Optional[float] = None
    try:
        import psutil  # type: ignore
        ram_gb = round(psutil.virtual_memory().total / (1024.0**3), 1)
    except Exception:
        pass
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    nv = _run_cmd_out(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], timeout=3.0)
    if nv:
        parts = [x.strip() for x in nv.splitlines()[0].split(",")]
        gpu_name = parts[0] if parts else None
        if len(parts) >= 2:
            try:
                vram_gb = round(float(parts[1]) / 1024.0, 1)
            except ValueError:
                pass
    return {
        "os": "windows",
        "os_version": platform.version(),
        "arch": platform.machine(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "accelerator": "cuda" if gpu_name else "cpu",
        "gpu": gpu_name,
        "memory_architecture": "discrete" if vram_gb is not None else "system_only",
        "system_ram_gb": ram_gb,
        "discrete_vram_gb": vram_gb,
        "unified_memory_gb": None,
        "available_memory_gb": _available_ram_gb(),
        "sensors": {
            "gpu_memory": bool(vram_gb is not None),
            "temperature": False,
            "power_watts": False,
        },
    }


def _available_ram_gb() -> Optional[float]:
    try:
        import psutil  # type: ignore
        return round(psutil.virtual_memory().available / (1024.0**3), 2)
    except Exception:
        return None


def detect_client_host_profile() -> Dict[str, Any]:
    """Documented local host hardware profile without double-counting unified memory."""
    sys_name = platform.system()
    if sys_name == "Windows":
        return _detect_windows_hardware()

    hw = detect_host_hardware()
    avail = _available_ram_gb()

    if sys_name == "Darwin":
        is_apple_silicon = platform.machine().lower() in ("arm64", "aarch64")
        # Apple Silicon uses unified memory — NEVER double-count RAM + VRAM!
        return {
            "os": "macos",
            "os_version": hw.macos_version,
            "arch": platform.machine(),
            "machine_model": hw.machine,
            "cpu": hw.chip,
            "cpu_cores": hw.cpu_cores,
            "accelerator": "apple_metal" if is_apple_silicon else "cpu",
            "gpu": f"{hw.chip} ({hw.gpu_cores} GPU cores)" if hw.gpu_cores and hw.gpu_cores != "unknown" else hw.chip,
            "memory_architecture": "unified" if is_apple_silicon else "system_only",
            "unified_memory_gb": hw.ram_gb if is_apple_silicon else None,
            "system_ram_gb": None if is_apple_silicon else hw.ram_gb,
            "discrete_vram_gb": None,
            "iogpu_wired_limit_mb": hw.iogpu_wired_limit_mb or None,
            "available_memory_gb": avail,
            "sensors": {
                "process_rss": True,
                "macos_footprint": bool(shutil.which("top")),
                "powermetrics_binary": bool(shutil.which("powermetrics")),
                "temperature": False,  # requires elevated powermetrics; N/A by default
                "power_watts": False,
            },
        }

    # Linux (CPU / CUDA / ROCm)
    accel = "cpu"
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    if hw.gpu_cores and hw.gpu_cores != "none":
        accel = "cuda"
        gpu_name = hw.gpu_cores
        vram_gb = hw.gpu_vram_gb if hw.gpu_vram_gb > 0 else None
    else:
        r_name, r_vram = _detect_rocm_gpu()
        if r_name:
            accel = "rocm"
            gpu_name = r_name
            vram_gb = r_vram

    return {
        "os": "linux",
        "os_version": hw.macos_version,
        "arch": platform.machine(),
        "cpu": hw.chip,
        "cpu_cores": hw.cpu_cores,
        "accelerator": accel,
        "gpu": gpu_name,
        "memory_architecture": "discrete" if vram_gb is not None else "system_only",
        "unified_memory_gb": None,
        "system_ram_gb": hw.ram_gb if hw.ram_gb > 0 else None,
        "discrete_vram_gb": vram_gb,
        "available_memory_gb": avail,
        "sensors": {
            "process_rss": True,
            "nvidia_smi": bool(shutil.which("nvidia-smi")),
            "rocm_smi": bool(shutil.which("rocm-smi")),
            "temperature": bool(shutil.which("nvidia-smi") or shutil.which("rocm-smi")),
            "power_watts": bool(shutil.which("nvidia-smi") or shutil.which("rocm-smi")),
        },
    }


def _probe_endpoint(
    backend_hint: str,
    base_url: str,
    api_key: str = "",
    timeout: float = 1.2,
) -> Dict[str, Any]:
    clean_url = base_url.rstrip("/")
    root_url = clean_url[:-3] if clean_url.endswith("/v1") else clean_url
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    models: List[Dict[str, Any]] = []
    server_header: Optional[str] = None
    backend_version: Optional[str] = None
    reachable = False
    error: Optional[str] = None
    has_tokenize = False

    req = urllib.request.Request(f"{clean_url}/models", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            reachable = (resp.status == 200)
            server_header = resp.headers.get("Server")
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            rows = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                mid = row.get("id") or row.get("model") or row.get("name")
                if not mid:
                    continue
                ctx = row.get("max_model_len") or row.get("context_length") or row.get("max_context_length")
                models.append({
                    "id": str(mid),
                    "context_limit": int(ctx) if isinstance(ctx, (int, float)) and int(ctx) > 0 else None,
                    "owned_by": row.get("owned_by"),
                })
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:160]

    if reachable:
        # Optional non-invasive version/health probe on well-known local endpoints
        for vpath in ("/version", "/api/version", "/health"):
            try:
                vreq = urllib.request.Request(f"{root_url}{vpath}", headers=headers, method="GET")
                with urllib.request.urlopen(vreq, timeout=0.6) as vr:
                    vraw = vr.read().decode("utf-8", errors="replace")
                    vobj = json.loads(vraw)
                    if isinstance(vobj, dict) and vobj.get("version"):
                        backend_version = str(vobj["version"])
                        break
            except Exception:
                continue
        # Non-destructive check for /tokenize endpoint availability (empty probe)
        try:
            treq = urllib.request.Request(
                f"{root_url}/tokenize",
                data=json.dumps({"prompt": "hi"}).encode("utf-8"),
                headers={**headers, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(treq, timeout=0.6) as tr:
                if tr.status == 200:
                    has_tokenize = True
        except Exception:
            pass

    local_flag = is_loopback_url(clean_url)
    return {
        "backend": backend_hint,
        "base_url": sanitize_endpoint_url(clean_url),
        "is_local_loopback": local_flag,
        "reachable": reachable,
        "backend_version": backend_version or server_header or None,
        "models": models,
        "capabilities": {
            "openai_compat": reachable,
            "streaming_expected": reachable,
            "server_tokenize": has_tokenize if reachable else None,
            "reliable_client_ttft": reachable,
        },
        "error": error if not reachable else None,
    }


def run_doctor(
    *,
    local_only: bool = True,
    base_url: Optional[str] = None,
    backend_hint: str = "custom",
    timeout: float = 1.2,
    probe_endpoints: Optional[Sequence[Tuple[str, str, str]]] = None,
) -> Dict[str, Any]:
    """
    Execute full local/endpoint diagnostic separating client host from inference host.
    Zero external cloud calls when `local_only=True`.
    """
    from bench_tc.core import engine as w1

    client_host = detect_client_host_profile()
    omlx_key = w1.load_omlx_api_key()

    targets: List[Tuple[str, str, str]] = []
    seen_urls: set[str] = set()

    if probe_endpoints is not None:
        for bh, bu, ak in probe_endpoints:
            if local_only and not is_loopback_url(bu):
                continue
            u = bu.rstrip("/")
            if u not in seen_urls:
                seen_urls.add(u)
                targets.append((bh, u, ak))
    else:
        if base_url:
            u = base_url.rstrip("/")
            if local_only and not is_loopback_url(u):
                return {
                    "ok": False,
                    "error": f"Refusing non-loopback endpoint '{sanitize_endpoint_url(u)}' under --local-only mode.",
                    "local_only": True,
                    "client_host": client_host,
                    "inference_host": None,
                    "endpoints": [],
                    "provenance": "real_local_host",
                }
            seen_urls.add(u)
            targets.append((backend_hint, u, omlx_key if ":8000" in u else ""))
        for bh, bu in LOCAL_SPEED_ENDPOINTS:
            u = bu.rstrip("/")
            if u not in seen_urls:
                seen_urls.add(u)
                targets.append((bh, u, omlx_key if bh == "omlx" else ""))

    probed = [_probe_endpoint(bh, bu, ak, timeout=timeout) for bh, bu, ak in targets]
    reachable_eps = [e for e in probed if e["reachable"]]

    # Inference host is strictly separated from client host!
    inference_host: Dict[str, Any]
    if base_url and not is_loopback_url(base_url):
        inference_host = {
            "location": "remote",
            "inherits_client_hardware": False,
            "endpoint": sanitize_endpoint_url(base_url),
            "os": None,
            "arch": None,
            "cpu": None,
            "gpu": None,
            "memory_architecture": None,
            "unified_memory_gb": None,
            "system_ram_gb": None,
            "discrete_vram_gb": None,
            "note": "Remote server hardware not assumed from client machine (N/A unless reported by server).",
        }
    elif (reachable_eps and all(e["is_local_loopback"] for e in reachable_eps)) or (base_url and is_loopback_url(base_url)):
        inference_host = {
            "location": "local_same_host",
            "inherits_client_hardware": False,
            "verified_same_host_via_loopback": bool(reachable_eps),
            "os": client_host["os"],
            "arch": client_host["arch"],
            "cpu": client_host["cpu"],
            "gpu": client_host["gpu"],
            "accelerator": client_host["accelerator"],
            "memory_architecture": client_host["memory_architecture"],
            "unified_memory_gb": client_host["unified_memory_gb"],
            "system_ram_gb": client_host["system_ram_gb"],
            "discrete_vram_gb": client_host["discrete_vram_gb"],
        }
    else:
        inference_host = {
            "location": "none_detected",
            "inherits_client_hardware": False,
            "os": None,
            "arch": None,
            "cpu": None,
            "gpu": None,
            "memory_architecture": None,
            "unified_memory_gb": None,
            "system_ram_gb": None,
            "discrete_vram_gb": None,
            "note": "No active local inference server responded on probed loopback ports.",
        }

    # Check lightweight local tools without invoking heavy/slow probes
    tool_checks = {
        "python": platform.python_version(),
        "sandbox_seatbelt": bool(platform.system() == "Darwin" and shutil.which("sandbox-exec")),
        "docker_cli": bool(shutil.which("docker")),
        "clang": bool(shutil.which("clang")),
        "node": bool(shutil.which("node")),
        "speed_test_ready": len(reachable_eps) > 0,
    }

    # Check supported tokenizer libraries (optional, never required)
    local_tokenizers: List[str] = []
    for mod_name in ("tiktoken", "tokenizers", "transformers"):
        try:
            __import__(mod_name)
            local_tokenizers.append(mod_name)
        except Exception:
            pass

    discovered_models: List[Dict[str, Any]] = []
    for ep in reachable_eps:
        for m in ep["models"]:
            discovered_models.append({
                "id": m["id"],
                "backend": ep["backend"],
                "backend_version": ep["backend_version"],
                "base_url": ep["base_url"],
                "context_limit": m["context_limit"],
            })

    return {
        "ok": True,
        "local_only": local_only,
        "provenance": "real_local_host",
        "client_host": client_host,
        "inference_host": inference_host,
        "endpoints": probed,
        "reachable_endpoints_count": len(reachable_eps),
        "discovered_models": discovered_models,
        "local_tokenizers": local_tokenizers,
        "tools": tool_checks,
        "next_steps": (
            [
                f"bench-tc speed --model {discovered_models[0]['id']} --profile quick --dry-run",
                f"bench-tc speed --model {discovered_models[0]['id']} --profile quick --budget 3m",
            ]
            if discovered_models
            else [
                "Start a local OpenAI-compatible server (oMLX :8000, Ollama :11434, LM Studio :1234, llama.cpp :8080, vLLM :8002, SGLang :30000).",
                "Or specify an explicit endpoint: bench-tc doctor --local-only --base-url http://127.0.0.1:8000/v1",
            ]
        ),
    }


def format_doctor_text(report: Dict[str, Any]) -> str:
    ch = report["client_host"]
    ih = report.get("inference_host") or {}

    def _na(v: Any, suffix: str = "") -> str:
        return f"{v}{suffix}" if v is not None else "N/A"

    mem_desc = (
        f"{ch['unified_memory_gb']} GB unified (not double-counted as VRAM)"
        if ch.get("memory_architecture") == "unified"
        else f"RAM {_na(ch.get('system_ram_gb'), ' GB')} / VRAM {_na(ch.get('discrete_vram_gb'), ' GB')}"
    )
    lines = [
        "bench-tc doctor (local-only)" if report.get("local_only") else "bench-tc doctor",
        "────────────────────────────────────────────────────────────",
        f"Client Host:     {ch.get('os')} {ch.get('os_version')} ({ch.get('arch')})",
        f"  CPU / GPU:     {ch.get('cpu')} ({_na(ch.get('cpu_cores'))} cores) · GPU: {_na(ch.get('gpu'))} · Accel: {ch.get('accelerator')}",
        f"  Memory:        {mem_desc} · Available: {_na(ch.get('available_memory_gb'), ' GB')}",
        f"Inference Host:  {ih.get('location', 'N/A')} (inherits_client_hardware={ih.get('inherits_client_hardware', False)})",
        f"Local Backends:  {report.get('reachable_endpoints_count', 0)} reachable / {len(report.get('endpoints') or [])} probed",
    ]
    for ep in report.get("endpoints") or []:
        if ep["reachable"]:
            lines.append(
                f"  [OK] {ep['backend']:<10} {ep['base_url']} (ver={_na(ep.get('backend_version'))}, "
                f"models={len(ep['models'])}, tokenize={_na((ep.get('capabilities') or {}).get('server_tokenize'))})"
            )
    if report.get("discovered_models"):
        lines.append("Discovered Local Models:")
        for m in report["discovered_models"][:12]:
            lines.append(f"  - {m['id']}  [{m['backend']} · ctx={_na(m.get('context_limit'))}]")
    else:
        lines.append("Discovered Local Models: none")
    lines.append(f"Tokenizers:      {', '.join(report.get('local_tokenizers') or []) or 'N/A (server usage preferred)'}")
    lines.append("Next Commands:")
    for cmd in report.get("next_steps") or []:
        lines.append(f"  {cmd}")
    return "\n".join(lines)


def cmd_doctor(
    *,
    local_only: bool = True,
    base_url: Optional[str] = None,
    as_json: bool = False,
) -> int:
    rep = run_doctor(local_only=local_only, base_url=base_url)
    if as_json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(format_doctor_text(rep))
    return 0 if rep.get("ok") else 1
