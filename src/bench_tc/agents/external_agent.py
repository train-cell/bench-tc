"""
External Coding Agent Harness Adapter (`--agent-cmd`) & LLM User Simulator (ID-04, v2).

Records full external-executor provenance (`execution_mode="external_agent"`,
`executor_identity`, `cli_version`, `turn_budget`, `tools_exposed`, `final_state`)
so external CLI agents are strictly distinguished from bench-tc's internal harness.
"""
from __future__ import annotations

import pathlib
import shlex
import subprocess
import time
from typing import Any, Dict, List, Optional

from bench_tc.agents.envs_p09_p11 import EpisodeResult, StatefulAgentEnv
from bench_tc.core.engine import FailureReason, OpenAICompatClient


def _detect_cli_version(executable: str) -> str:
    """Best-effort version detection for an external CLI executor without failing."""
    if not executable:
        return "unknown"
    try:
        r = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=3.0)
        line = ((r.stdout or r.stderr or "").strip().splitlines() or [""])[0].strip()
        return line[:120] if line else "unknown"
    except Exception:
        return "unknown"


def run_external_agent_episode(
    env: StatefulAgentEnv,
    cmd_template: str,
    *,
    task_id: str,
    pillar: str,
    seed: int = 42,
    timeout_s: float = 240.0,
    turn_budget: Optional[int] = None,
) -> EpisodeResult:
    """
    Execute an external CLI coding agent inside an isolated WorkspaceEnv.
    Records explicit external-agent identity, CLI version, turn budget, exposed
    workspace tools, and final status distinctly from internal harness episodes.
    """
    obs = env.reset(seed)
    ws_root: Optional[pathlib.Path] = getattr(env, "root", None)
    if ws_root is None:
        raise ValueError(f"Environment for {task_id} does not expose a filesystem workspace root.")
    prompt_txt = str(obs.get("prompt") or "")
    prompt_file = ws_root / "TASK_PROMPT.md"
    prompt_file.write_text(f"# Task: {task_id} ({pillar.upper()})\n\n{prompt_txt}\n", encoding="utf-8")

    cmd_str = (
        cmd_template
        .replace("{workspace}", str(ws_root))
        .replace("{prompt_file}", str(prompt_file))
        .replace("{prompt}", shlex.quote(prompt_txt))
    )
    argv = shlex.split(cmd_str)
    exec_name = pathlib.Path(argv[0]).name if argv else "unknown"
    cli_version = _detect_cli_version(argv[0]) if argv else "unknown"
    tools_exposed = [
        str((t.get("function") or {}).get("name") or t.get("name") or "")
        for t in (obs.get("tools") or [])
        if isinstance(t, dict)
    ]

    t0 = time.perf_counter()
    timed_out = False
    stdout_txt = ""
    stderr_txt = ""
    rc = 0
    try:
        proc = subprocess.run(
            argv,
            cwd=str(ws_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        rc = proc.returncode
        stdout_txt = proc.stdout or ""
        stderr_txt = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = 124
        stdout_txt = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        stderr_txt = f"External agent timed out after {timeout_s}s"
    except Exception as exc:
        rc = 127
        stderr_txt = f"{type(exc).__name__}: {exc}"
    wall_s = round(time.perf_counter() - t0, 4)

    provenance_meta = {
        "execution_mode": "external_agent",
        "executor_identity": exec_name,
        "cli_version": cli_version,
        "turn_budget": turn_budget,
        "timeout_s": timeout_s,
        "tools_exposed": tools_exposed,
        "exit_code": rc,
        "final_state": "timeout" if timed_out else ("ok" if rc == 0 else f"nonzero_exit_{rc}"),
    }

    try:
        if timed_out:
            return EpisodeResult(
                task_id=task_id, pillar=pillar, passed=False, score=0.0,
                failure_reason=FailureReason.TIMEOUT.value, details=stderr_txt,
                turns=1, tool_calls=0, invalid_tool_calls=0, tokens_in=0, tokens_out=0, wall_s=wall_s,
                peak_footprint_gb=0.0, final_message=stdout_txt[:400],
                trace=[{**provenance_meta, "external_cmd": cmd_str, "rc": rc, "stdout": stdout_txt[:600], "stderr": stderr_txt[:400]}],
            )
        out = env.grade(stdout_txt)
        return EpisodeResult(
            task_id=task_id, pillar=pillar, passed=out.passed, score=out.score,
            failure_reason=out.failure_reason.value, details=out.details,
            turns=1, tool_calls=0, invalid_tool_calls=0, tokens_in=0, tokens_out=0, wall_s=wall_s,
            peak_footprint_gb=0.0, final_message=stdout_txt[:400],
            trace=[{**provenance_meta, "external_cmd": cmd_str, "rc": rc, "stdout": stdout_txt[:600], "stderr": stderr_txt[:400]}],
        )
    finally:
        env.cleanup()


class LLMUserSimulator:
    """Optional LLM-driven user simulator for stateful multi-turn P10 tasks (ID-04)."""

    def __init__(self, client: OpenAICompatClient, model: str, *, persona: str, goal: str = "") -> None:
        self.client = client
        self.model = model
        self.persona = persona
        self.goal = goal
        self.asked_count: int = 0
        self.history: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    f"You are simulating an end user interacting with an AI assistant. "
                    f"Persona: {persona}. Goal: {goal or 'Get your request completed accurately.'} "
                    f"Reply concisely in character (1-2 sentences)."
                ),
            }
        ]

    def respond(self, assistant_message: str) -> str:
        self.asked_count += 1
        self.history.append({"role": "user", "content": assistant_message})
        resp, _ = self.client.chat(self.model, self.history, max_tokens=256, temperature=0.2, stream=False, sample_memory=False)
        reply = str(resp.get("content") or "Please proceed.").strip()
        self.history.append({"role": "assistant", "content": reply})
        return reply
