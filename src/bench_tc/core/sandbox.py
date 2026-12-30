"""
Multi-layer Sandboxed Execution (macOS Seatbelt `sandbox-exec`, Docker `--network=none`,
and Python `sitecustomize` + rlimit + RSS watchdog defense-in-depth).
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import platform
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Dict, List, Optional, Tuple

try:
    import psutil  # type: ignore
except Exception:
    psutil = None


@dataclasses.dataclass
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    oom_killed: bool
    network_blocked_triggered: bool
    isolation_mode: str
    wall_s: float


_NET_BLOCK_SITECUSTOMIZE = textwrap.dedent(
    """
    import socket, urllib.request, http.client
    def _bench_tc_blocked(*args, **kwargs):
        raise PermissionError("bench-tc sandbox: outbound network is strictly blocked")
    socket.socket = _bench_tc_blocked
    socket.create_connection = _bench_tc_blocked
    urllib.request.urlopen = _bench_tc_blocked
    http.client.HTTPConnection = _bench_tc_blocked
    http.client.HTTPSConnection = _bench_tc_blocked
    """
)

# macOS kernel Seatbelt profile: strictly denies ALL outbound network (catches ctypes, curl, node, C binaries).
_SEATBELT_PROFILE = "(version 1)(allow default)(deny network-outbound)"


def _docker_daemon_ready() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        r = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3.0)
        return r.returncode == 0
    except Exception:
        return False


class SandboxExecutor:
    """Sandboxed Python & shell runner: kernel Seatbelt/Docker network isolation, loop kill & OOM kill."""

    DEFAULT_ALLOWLIST = {
        "python3", "python", "pytest", "ls", "cat", "grep", "wc", "head",
        "tail", "git", "clang", "cc", "node",
    }

    def __init__(self, prefer_docker: bool = False, sandbox_mode: str = "auto", docker_image: str = "python:3.11-slim") -> None:
        self.prefer_docker = prefer_docker
        self.docker_image = docker_image
        self.seatbelt_available = platform.system() == "Darwin" and bool(shutil.which("sandbox-exec"))
        self.docker_available = _docker_daemon_ready() if (prefer_docker or sandbox_mode == "docker") else False
        if sandbox_mode == "docker" and self.docker_available:
            self.mode = "docker_none_net"
        elif sandbox_mode == "local":
            self.mode = "local_isolated"
        elif prefer_docker and self.docker_available:
            self.mode = "docker_none_net"
        elif sandbox_mode in ("auto", "seatbelt") and self.seatbelt_available:
            self.mode = "macos_seatbelt"
        else:
            self.mode = "local_isolated"

    def _wrap_argv(self, argv: List[str], use_seatbelt: bool = True) -> Tuple[List[str], str]:
        if use_seatbelt and self.mode == "macos_seatbelt" and self.seatbelt_available:
            return ["sandbox-exec", "-p", _SEATBELT_PROFILE, *argv], "macos_seatbelt"
        return argv, "local_isolated"

    def run_python(
        self,
        files: Dict[str, str],
        entrypoint: str = "run_tests.py",
        timeout_s: float = 8.0,
        max_mem_mb: int = 256,
        cpu_s: int = 8,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="bench_tc_sb_") as td:
            root = pathlib.Path(td)
            for rel, content in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            if self.mode == "docker_none_net" and self.docker_available:
                return self._run_python_docker(root, entrypoint, timeout_s, max_mem_mb, t0)

            guard_dir = root / "_bench_tc_guard"
            guard_dir.mkdir(exist_ok=True)
            (guard_dir / "sitecustomize.py").write_text(_NET_BLOCK_SITECUSTOMIZE, encoding="utf-8")

            env = {
                "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"),
                "PYTHONPATH": f"{guard_dir}:{root}",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HOME": str(root),
                "TMPDIR": str(root),
            }

            def _preexec() -> None:
                os.setsid()
                try:
                    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
                    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
                    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
                except Exception:
                    pass

            argv, iso_mode = self._wrap_argv([sys.executable, str(root / entrypoint)], use_seatbelt=True)
            proc = subprocess.Popen(
                argv,
                cwd=str(root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=_preexec,
            )

            oom_killed = False
            timed_out = False
            deadline = time.perf_counter() + timeout_s

            while proc.poll() is None:
                if time.perf_counter() > deadline:
                    timed_out = True
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                    break
                rss_mb = self._proc_tree_rss_mb(proc.pid)
                if rss_mb > max_mem_mb:
                    oom_killed = True
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                    break
                time.sleep(0.05)

            stdout, stderr = proc.communicate(timeout=5)
            wall_s = round(time.perf_counter() - t0, 3)
            combined = stderr + stdout
            net_blocked = (
                "bench-tc sandbox: outbound network is strictly blocked" in combined
                or (iso_mode == "macos_seatbelt" and "Operation not permitted" in combined)
            )
            return SandboxResult(
                returncode=proc.returncode if proc.returncode is not None else -9,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
                oom_killed=oom_killed,
                network_blocked_triggered=net_blocked,
                isolation_mode=iso_mode,
                wall_s=wall_s,
            )

    def _run_python_docker(
        self, root: pathlib.Path, entrypoint: str, timeout_s: float, max_mem_mb: int, t0: float
    ) -> SandboxResult:
        cmd = [
            "docker", "run", "--rm", "--network=none", "--read-only",
            f"--memory={max(64, int(max_mem_mb))}m", "--cpus=1",
            "-v", f"{root}:/work:rw", "-w", "/work",
            self.docker_image, "python3", f"/work/{entrypoint}",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            combined = (proc.stderr or "") + (proc.stdout or "")
            net_blocked = proc.returncode != 0 and any(
                tok in combined.lower() for tok in ("network is unreachable", "temporary failure in name resolution", "operation not permitted")
            )
            oom = proc.returncode == 137
            return SandboxResult(proc.returncode, proc.stdout, proc.stderr, False, oom, net_blocked, "docker_none_net", round(time.perf_counter() - t0, 3))
        except subprocess.TimeoutExpired as e:
            s_out = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            s_err = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return SandboxResult(-9, s_out, s_err, True, False, False, "docker_none_net", round(time.perf_counter() - t0, 3))

    def run_shell_allowlisted(
        self,
        argv: List[str],
        cwd: pathlib.Path,
        allowlist: Optional[set] = None,
        timeout_s: float = 10.0,
    ) -> SandboxResult:
        allowed = allowlist or self.DEFAULT_ALLOWLIST
        if not argv or pathlib.Path(argv[0]).name not in allowed:
            return SandboxResult(
                returncode=126,
                stdout="",
                stderr=f"bench-tc sandbox: command '{argv[0] if argv else ''}' not in allowlist",
                timed_out=False,
                oom_killed=False,
                network_blocked_triggered=False,
                isolation_mode=self.mode,
                wall_s=0.0,
            )
        t0 = time.perf_counter()
        run_argv, iso_mode = self._wrap_argv(argv, use_seatbelt=True)
        try:
            proc = subprocess.run(run_argv, cwd=str(cwd), capture_output=True, text=True, timeout=timeout_s)
            combined = (proc.stderr or "") + (proc.stdout or "")
            net_blocked = iso_mode == "macos_seatbelt" and "Operation not permitted" in combined
            return SandboxResult(proc.returncode, proc.stdout, proc.stderr, False, False, net_blocked, iso_mode, round(time.perf_counter() - t0, 3))
        except subprocess.TimeoutExpired as e:
            s_out = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            s_err = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return SandboxResult(-9, s_out, s_err, True, False, False, iso_mode, round(time.perf_counter() - t0, 3))

    @staticmethod
    def _proc_tree_rss_mb(pid: int) -> float:
        if psutil is not None:
            try:
                p = psutil.Process(pid)
                total = p.memory_info().rss
                for ch in p.children(recursive=True):
                    try:
                        total += ch.memory_info().rss
                    except Exception:
                        pass
                return total / (1024.0**2)
            except Exception:
                return 0.0
        return 0.0
