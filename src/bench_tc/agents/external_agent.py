"""
External Coding Agent Harness Adapter (`--agent-cmd`) & LLM User Simulator (ID-04).

Allows benchmarking full CLI coding agents (OpenCode, Claude Code, Codex CLI,
Aider, Hermes, Antigravity) directly on bench-tc's deterministic Tier B
WorkspaceEnvs, plus an optional LLM-driven User Simulator for multi-turn P10 tasks.
"""
from __future__ import annotations

import pathlib
import shlex
import subprocess
import time
from typing import Any, Dict, List, Optional

from bench_tc.agents.envs_p09_p11 import EpisodeResult, StatefulAgentEnv
from bench_tc.core.engine import FailureReason, OpenAICompatClient


def run_external_agent_episode(
    env: StatefulAgentEnv,
    cmd_template: str,
    *,
    task_id: str,
    pillar: str,
    seed: int = 42,
    timeout_s: float = 240.0,
) -> EpisodeResult:
    """
    Execute an external CLI coding agent inside an isolated WorkspaceEnv.
    Supported template placeholders:
      - {workspace}   : absolute path to the initialized task workspace directory
      - {prompt_file} : absolute path to `<workspace>/TASK_PROMPT.md`
      - {prompt}      : shell-quoted task prompt string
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

    try:
        if timed_out:
            return EpisodeResult(
                task_id=task_id, pillar=pillar, passed=False, score=0.0,
                failure_reason=FailureReason.TIMEOUT.value, details=stderr_txt,
                turns=1, tool_calls=0, invalid_tool_calls=0, tokens_in=0, tokens_out=0, wall_s=wall_s,
                peak_footprint_gb=0.0, final_message=stdout_txt[:400],
                trace=[{"external_cmd": cmd_str, "rc": rc, "stdout": stdout_txt[:600], "stderr": stderr_txt[:400]}],
            )
        out = env.grade(stdout_txt)
        return EpisodeResult(
            task_id=task_id, pillar=pillar, passed=out.passed, score=out.score,
            failure_reason=out.failure_reason.value, details=out.details,
            turns=1, tool_calls=0, invalid_tool_calls=0, tokens_in=0, tokens_out=0, wall_s=wall_s,
            peak_footprint_gb=0.0, final_message=stdout_txt[:400],
            trace=[{"external_cmd": cmd_str, "rc": rc, "stdout": stdout_txt[:600], "stderr": stderr_txt[:400]}],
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
