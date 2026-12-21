"""
Cross-platform Host Hardware Detection & VRAM/Memory Telemetry (macOS Apple Silicon + Linux/CUDA).
"""
from __future__ import annotations

import dataclasses
import os
import platform
import re
import subprocess
import threading
from typing import Any, Dict, List, Optional, Tuple

try:
    import psutil  # type: ignore
except Exception:
    psutil = None


@dataclasses.dataclass
class HostHardwareInfo:
    machine: str
    chip: str
    cpu_cores: int
    gpu_cores: str
    ram_gb: float
    macos_version: str
    iogpu_wired_limit_mb: int
    os_name: str = ""
    gpu_vram_gb: float = 0.0


def _run_cmd_out(cmd: List[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout).strip()
    except Exception:
        return ""


def _detect_linux_hardware() -> HostHardwareInfo:
    ram_gb = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    kb = int(ln.split()[1])
                    ram_gb = round(kb / (1024.0**2), 1)
                    break
    except Exception:
        if psutil is not None:
            ram_gb = round(psutil.virtual_memory().total / (1024.0**3), 1)

    cpu_model = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for ln in fh:
                if ln.lower().startswith("model name"):
                    cpu_model = ln.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    gpu_info = "none"
    gpu_vram_gb = 0.0
    nv = _run_cmd_out(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], timeout=4.0)
    if nv:
        lines = [ln.strip() for ln in nv.splitlines() if ln.strip()]
        names = []
        total_mb = 0.0
        for ln in lines:
            parts = [x.strip() for x in ln.split(",")]
            if parts:
                names.append(parts[0])
            if len(parts) >= 2:
                try:
                    total_mb += float(parts[1])
                except ValueError:
                    pass
        if names:
            gpu_info = f"{len(names)}x {names[0]}" if len(set(names)) == 1 and len(names) > 1 else ", ".join(names)
        gpu_vram_gb = round(total_mb / 1024.0, 1)

    return HostHardwareInfo(
        machine=platform.machine(),
        chip=cpu_model,
        cpu_cores=os.cpu_count() or 0,
        gpu_cores=gpu_info,
        ram_gb=ram_gb,
        macos_version=f"Linux {platform.release()}",
        iogpu_wired_limit_mb=int(gpu_vram_gb * 1024),
        os_name="linux",
        gpu_vram_gb=gpu_vram_gb,
    )


def detect_host_hardware() -> HostHardwareInfo:
    if platform.system() != "Darwin":
        return _detect_linux_hardware()

    mem_bytes = _run_cmd_out(["sysctl", "-n", "hw.memsize"])
    ram_gb = round(int(mem_bytes) / (1024**3), 1) if mem_bytes.isdigit() else 0.0
    ncpu = _run_cmd_out(["sysctl", "-n", "hw.ncpu"])
    wired = _run_cmd_out(["sysctl", "-n", "iogpu.wired_limit_mb"])
    sw = _run_cmd_out(["sw_vers", "-productVersion"]) or platform.platform()
    hw_prof = _run_cmd_out(["system_profiler", "SPHardwareDataType"], timeout=8.0)
    disp_prof = _run_cmd_out(["system_profiler", "SPDisplaysDataType"], timeout=8.0)
    chip_m = re.search(r"Chip:\s*(.+)", hw_prof)
    model_m = re.search(r"Model Identifier:\s*(.+)", hw_prof)
    gpu_m = re.search(r"Total Number of Cores:\s*(.+)", disp_prof)
    return HostHardwareInfo(
        machine=model_m.group(1).strip() if model_m else platform.machine(),
        chip=chip_m.group(1).strip() if chip_m else platform.processor(),
        cpu_cores=int(ncpu) if ncpu.isdigit() else (os.cpu_count() or 0),
        gpu_cores=gpu_m.group(1).strip() if gpu_m else "unknown",
        ram_gb=ram_gb,
        macos_version=sw,
        iogpu_wired_limit_mb=int(wired) if wired.isdigit() else 0,
        os_name="darwin",
        gpu_vram_gb=ram_gb,
    )


_INFERENCE_SERVERS = (
    "omlx-server", "omlx serve", "splash", "ollama", "llama-server",
    "vllm", "sglang", "lmstudio", "mlx_lm.server",
)


def _is_inference_cmd(cmd_low: str) -> bool:
    if "afmbs" in cmd_low or "bench-tc" in cmd_low or "bench_tc" in cmd_low:
        return False
    return any(tok in cmd_low for tok in _INFERENCE_SERVERS)


def sample_nvidia_vram_gb() -> float:
    """Query total allocated GPU VRAM across NVIDIA GPUs in GB (Linux/CUDA)."""
    out = _run_cmd_out(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=2.0)
    if not out:
        return 0.0
    total_mb = 0.0
    for ln in out.splitlines():
        try:
            total_mb += float(ln.strip())
        except ValueError:
            pass
    return round(total_mb / 1024.0, 3)


def sample_inference_tree_memory_gb() -> Tuple[float, float]:
    """Sum RSS across local inference servers (oMLX, Splash, Ollama, vLLM, SGLang, llama.cpp) + CUDA VRAM."""
    rss_bytes = 0
    if psutil is not None:
        try:
            for proc in psutil.process_iter(["pid", "cmdline", "memory_info"]):
                try:
                    cmd = " ".join(proc.info.get("cmdline") or []).lower()
                    if _is_inference_cmd(cmd):
                        mi = proc.info.get("memory_info")
                        if mi:
                            rss_bytes += int(mi.rss)
                except Exception:
                    continue
        except Exception:
            pass
    else:
        out = _run_cmd_out(["ps", "-eo", "pid=,rss=,command="])
        for line in out.splitlines():
            if _is_inference_cmd(line.lower()):
                parts = line.strip().split(None, 2)
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    rss_bytes += int(parts[1]) * 1024

    rss_gb = rss_bytes / (1024.0**3)
    vram_gb = sample_nvidia_vram_gb() if platform.system() != "Darwin" else 0.0
    peak = max(rss_gb, vram_gb)
    return round(rss_gb, 3), round(peak, 3)


def sample_macos_footprint_gb(pids: Optional[List[int]] = None) -> float:
    """Accurate Metal+CPU memory footprint via macOS `top -l 1` (or CUDA VRAM on Linux)."""
    if platform.system() != "Darwin":
        return sample_nvidia_vram_gb()
    if pids is None:
        pids = []
        out = _run_cmd_out(["ps", "-eo", "pid=,command="])
        for line in out.splitlines():
            if _is_inference_cmd(line.lower()):
                p = line.strip().split(None, 1)[0]
                if p.isdigit():
                    pids.append(int(p))
    if not pids:
        return 0.0
    cmd = ["top", "-l", "1", "-stats", "pid,mem"]
    for pid_i in pids[:6]:
        cmd.extend(["-pid", str(pid_i)])
    out = _run_cmd_out(cmd, timeout=8.0)
    total_gb = 0.0
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in pids:
            m = re.match(r"^(\d+(?:\.\d+)?)([KMGTP])", parts[1].upper())
            if m:
                val, unit = float(m.group(1)), m.group(2)
                mult = {"K": 1 / (1024**2), "M": 1 / 1024, "G": 1.0, "T": 1024.0}[unit]
                total_gb += val * mult
    return round(total_gb, 2)


class MemorySampler:
    """10 Hz background sampler for inference server process tree / CUDA VRAM + swap delta."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_rss_gb: float = 0.0
        self.peak_footprint_gb: float = 0.0
        self._swap_start_mb: float = 0.0
        self.swap_delta_mb: float = 0.0

    @staticmethod
    def _swap_used_mb() -> float:
        if psutil is not None:
            try:
                return psutil.swap_memory().used / (1024.0**2)
            except Exception:
                return 0.0
        return 0.0

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                rss, peak = sample_inference_tree_memory_gb()
                if rss > self.peak_rss_gb:
                    self.peak_rss_gb = rss
                if peak > self.peak_footprint_gb:
                    self.peak_footprint_gb = peak
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "MemorySampler":
        self._swap_start_mb = self._swap_used_mb()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        fp = sample_macos_footprint_gb()
        self.peak_footprint_gb = max(self.peak_footprint_gb, self.peak_rss_gb, fp)
        self.swap_delta_mb = round(max(0.0, self._swap_used_mb() - self._swap_start_mb), 2)


def fingerprint_model_metadata(
    model_id: str,
    *,
    backend: str = "omlx",
    base_url: str = "",
    hw: Optional[Dict[str, Any]] = None,
    max_context: int = 0,
) -> Dict[str, Any]:
    """Automatically extract quantization, parameter count, MoE flag, engine, and hardware label (ID-24)."""
    mid = str(model_id or "")
    low = mid.lower()
    hw = hw or {}

    # Parameter count & MoE active params (e.g. 35B-A3B, 27B, 70B, 8x7B)
    m_moe = re.search(r"(\d+(?:\.\d+)?)\s*b[-_ ]+a(\d+(?:\.\d+)?)\s*b", low)
    m_par = re.search(r"(?:^|[-_ ])(\d+(?:\.\d+)?)\s*b(?:$|[-_ .])", low)
    params = f"{m_moe.group(1).rstrip('0').rstrip('.')}B" if m_moe else (f"{m_par.group(1).rstrip('0').rstrip('.')}B" if m_par else "unknown")
    active_params = f"{m_moe.group(2).rstrip('0').rstrip('.')}B" if m_moe else None
    is_moe = bool(m_moe or re.search(r"\b\d+x\d+b\b", low) or "moe" in low)

    # Engine display name
    b_low = (backend or "").lower()
    engine_map = {
        "omlx": "oMLX",
        "splash": "Splash",
        "ollama": "Ollama",
        "lmstudio": "LM Studio",
        "vllm": "vLLM",
        "sglang": "SGLang",
        "frontier_openai": "OpenAI API",
        "frontier_anthropic": "Anthropic API",
        "frontier_gemini": "Google Gemini API",
        "frontier_openrouter": "OpenRouter API",
        "frontier_custom": "Custom OpenAI API",
    }
    engine = engine_map.get(b_low, backend or "unknown")
    is_cloud = b_low.startswith("frontier_") or any(h in (base_url or "").lower() for h in ("api.openai.com", "api.anthropic.com", "googleapis.com", "openrouter.ai"))

    # Quantization / bit-width detection
    quant = "cloud-api" if is_cloud else "unknown"
    if not is_cloud:
        q_pats = [
            (r"mlx[-_]?(\d+[-_]\d+bit)", lambda m: f"MLX {m.group(1)}"),
            (r"mlx[-_]?(\d+)bit", lambda m: f"MLX {m.group(1)}-bit"),
            (r"(\d+)[-_]?bit", lambda m: f"{m.group(1)}-bit"),
            (r"\b(oq\d+[a-z0-9]*)\b", lambda m: m.group(1).upper()),
            (r"\b(q\d+_[k0-9a-z_]+)\b", lambda m: m.group(1).upper()),
            (r"\b(iq\d+_[a-z0-9]+)\b", lambda m: m.group(1).upper()),
            (r"\b(fp8|fp16|bf16|int4|int8|awq|gptq|mxfp4)\b", lambda m: m.group(1).upper()),
        ]
        for pat, fmt_fn in q_pats:
            mq = re.search(pat, low)
            if mq:
                quant = fmt_fn(mq)
                break

    chip = str(hw.get("chip") or platform.processor() or platform.machine())
    ram_gb = hw.get("ram_gb")
    vram_gb = hw.get("gpu_vram_gb")
    mem_s = f"{int(round(float(ram_gb)))}GB" if ram_gb else ""
    if hw.get("os_name") == "linux" and vram_gb:
        hw_label = f"{chip} ({int(round(float(vram_gb)))}GB VRAM)"
    else:
        hw_label = f"{chip} {mem_s}".strip()

    git_sha = _run_cmd_out(["git", "rev-parse", "--short", "HEAD"], timeout=1.5) or ""

    return {
        "model_id": mid,
        "backend": backend,
        "engine": engine,
        "is_cloud": is_cloud,
        "params": params,
        "active_params": active_params,
        "is_moe": is_moe,
        "quantization": quant,
        "max_context": int(max_context or 0),
        "hardware_label": hw_label,
        "os": str(hw.get("os_name") or platform.system().lower()),
        "git_sha": git_sha,
    }
