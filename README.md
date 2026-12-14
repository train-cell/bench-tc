# bench-tc (v4.0.0)

[![CI](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml/badge.svg)](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tasks](https://img.shields.io/badge/Tasks-267_Deterministic-0E8A16?style=flat-square)](#16-pillar-suite-architecture-267-tasks)
[![Pillars](https://img.shields.io/badge/Pillars-16_Across_3_Tiers-5319E7?style=flat-square)](#16-pillar-suite-architecture-267-tasks)
[![Platforms](https://img.shields.io/badge/Platforms-Apple_Silicon_%2B_Linux_CUDA_%2B_APIs-000000?style=flat-square)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)
[![Discussions](https://img.shields.io/badge/GitHub-Discussions-6E5494?style=flat-square&logo=github)](https://github.com/train-cell/bench-tc/discussions)

> **New here?** Start with [GETTING_STARTED.md](GETTING_STARTED.md) — 1-command install, zero-config auto-discovery, running local + frontier models, Failure Inspector, and private holdout packs.

**bench-tc** is a 100% MIT-licensed, deterministic, contamination-resistant frontier LLM benchmark harness for **Apple Silicon (oMLX / Splash / LM Studio / Ollama)**, **Linux / NVIDIA CUDA (vLLM / SGLang)**, and **cloud frontier APIs (OpenAI, Anthropic, Google Gemini, OpenRouter)**.

<p align="center">
  <img src="docs/assets/tui-preview.svg" alt="bench-tc interactive terminal UI" width="840"/>
</p>

<p align="center">
  <img src="docs/assets/radar-pareto-preview.svg" alt="bench-tc 16-pillar radar and Pareto frontier report" width="880"/>
</p>

---

## Highlights (v4.0.0)

- **267 Original Deterministic Tasks across 16 Pillars (3 Tiers):** zero copied benchmark items; every task ships a 100% passing oracle and failing negative controls verified continuously in CI on both **Ubuntu** and **macOS**.
- **18 Deterministic Graders:** isolated unit tests, SymPy/Fraction equivalence, AST/JSON-schema validation, Brier-score calibration, live SQLite state hashes, programmatic IFEval rules, CER/WER, IoU, SSIM, and optional Lean 4 verification.
- **True Contamination-Resistance:** content-only `task_hash()` (never cheats on `seed`), procedural seed parameterization across Tier A/B/C, plus external **private holdout packs** (`--pack /path/to/private_eval.py`) kept completely outside git.
- **Paper-Grade Statistical Rigor:** bootstrap 95% CIs, **Exact McNemar p-values + paired bootstrap CIs** between every model pair, cross-model **item discrimination analysis** (`calibrate`), and **Quality vs Cost ($ USD)** + **Quality vs Decode Speed (tok/s)** Pareto SVG charts.
- **Zero-Config Multi-Provider Runtime:** auto-discovers live models on local servers (`bench-tc models --discover`), native **OpenAI**, **Anthropic Messages**, and **Google Gemini** wire adapters, per-backend concurrency (`local=1`, `frontier=6`), 429 exponential backoff, and optional `--tool-mode prompted` fallback.
- **Interactive Failure Inspector (`bench-tc inspect`):** groups failures by root cause (`wrong_answer`, `format_error`, `truncated_thinking`, `unsafe_action`, `timeout`) and drills down into exact thinking, tool trajectories, and grader diffs.
- **OS-Level Sandbox & Cross-Platform Telemetry:** kernel-enforced macOS **Seatbelt (`sandbox-exec`)** + optional **Docker (`--network=none`)** + Python guard, plus SSE TTFT/prefill/decode/prefix-cache telemetry and VRAM sampling on both **macOS Metal** and **Linux `nvidia-smi`**.

---

## Install (1 Command)

```zsh
# Option A: install globally as a CLI tool via uv
uv tool install git+https://github.com/train-cell/bench-tc

# Option B: clone for development / custom packs
git clone https://github.com/train-cell/bench-tc.git
cd bench-tc
uv sync --python 3.11 --extra full --group dev
chmod +x bench-tc && ln -sf "$PWD/bench-tc" /opt/homebrew/bin/bench-tc
```

Run `bench-tc` with no arguments to open the interactive TUI (auto-discovers whatever models are running on oMLX / Splash / Ollama / LM Studio / vLLM).

---

## Quick Start

```zsh
# 1. Auto-discover live local models & list configured frontier models
bench-tc models --discover

# 2. Verify all 267 tasks (oracles=100%, negative controls=0%) + MIT taxonomy
bench-tc coverage
bench-tc selftest
bench-tc verify --seed 42
uv run pytest -v

# 3. Check true procedural seed regeneration rate across seeds
bench-tc regen --seed 99 --baseline-seed 42

# 4. Run on a local or frontier model (quick | ceiling | standard | full)
bench-tc run --models <model-id> --profile ceiling --samples 1
bench-tc run --models gpt-5.2,claude-sonnet-4-5,gemini-2.5-pro --profile standard --samples 3

# 5. Run with an external private holdout pack (outside git)
bench-tc run --models <model-id> --pack ~/private_evals/holdout.py

# 6. Inspect failed tasks, thinking, tool calls & grader diffs
bench-tc inspect
bench-tc inspect runs/<run-id> --model <model-id> --task p01_lcb_04

# 7. Calibrate difficulty + cross-model item discrimination, trends & graphs
bench-tc calibrate --from-results runs/<run-id>/results.json
bench-tc trend --runs-dir runs
bench-tc graph --runs-dir runs
bench-tc report --results runs/<run-id>/results.json
```

---

## 16-Pillar Suite Architecture (267 Tasks)

| Tier | Index | Pillars | Tasks | Focus |
| --- | --- | --- | ---: | --- |
| **Tier A** | Intelligence Index | `P01`–`P08` | **162** | Hard Coding & SWE (`31`), Competition & Lean 4 Math (`20`), Graduate STEM & LABBench2 (`22`), Strict IF & Hierarchy (`16`), Tool Calling & JSON Schema (`18`), Long-Context 8K–256K (`16`), Logic/CSP/Calibration/Anti-Hallucination (`27`), Greek Technical & Bilingual `GR-001..GR-008` (`12`) |
| **Tier B** | Agentic Index | `P09`–`P14`, `P16` | **87** | Terminal & Autonomous Coding (`16`), Stateful Tool-Agent-User & Live Stdio MCP (`14`), Offline BM25 Search & Local WebArena (`12`), Knowledge Work Excel/Finance/Legal/Tax/Clinical/PDF/PPTX (`13`), Defensive Security & Safety Canaries (`13`), Long-Horizon Planning & Games (`12`), Memory & Continual Adaptation (`7`) |
| **Tier C** | Multimodal Index | `P15` | **18** | Multilingual OCR, Dual-Axis Charts, Invoices, Multi-Page Docs, Visual Math, Counting, RefCOCO BBox, 4K ScreenSpot GUI, Design2Code SSIM, Visual ARC, 4/6-Frame Video QA, Speech WER |

### Run Profiles

| Profile | Tasks / Model | Purpose |
| --- | ---: | --- |
| `quick` | ~57 | Fast multi-pillar smoke & regression check |
| `ceiling` | ~130 | Non-saturated `hard` + `ceiling` tasks only (fast frontier differentiation) |
| `standard` | 267 | Full 16-pillar evaluation (default) |
| `full` | 801 | Standard × 3 procedural seeds for tight bootstrap 95% CIs |

---

## Package Layout

```text
src/bench_tc/
├── cli.py                 # Unified `bench-tc` CLI entrypoint
├── ui.py                  # Full-color interactive TUI with live model discovery
├── inspector.py           # Failure & trace drilldown inspector (`bench-tc inspect`)
├── runner.py              # Master verifier, parallel runner, P15 multimodal & reports
├── core/
│   ├── engine.py          # 18 deterministic graders, inventory, capability probe & client
│   ├── providers.py       # Native OpenAI/Anthropic/Gemini adapters, 429 retry, discovery, pricing
│   ├── sandbox.py         # macOS Seatbelt (`sandbox-exec`) + Docker `--network=none` + guard
│   ├── hardware.py        # Cross-platform macOS Metal + Linux/NVIDIA CUDA telemetry
│   ├── stats.py           # Exact McNemar p-values, paired bootstrap CIs & item discrimination
│   ├── taxonomy.py        # 100% MIT original capability taxonomy generator
│   └── packs.py           # External private holdout pack loader (`--pack`)
├── pillars/               # Tier A & Tier C procedural task builders (P01–P08, P15)
├── agents/                # ReAct harness, stdio MCP bridge & Tier B environments (P09–P14, P16)
└── reports/
    └── pareto.py          # SVG Pareto frontier charts & pairwise significance tables
config/                    # `default.yaml`, `models.yaml`, `profiles.yaml`, `taxonomy.yaml`, `private_pack.example.py`
tests/                     # Pytest acceptance suite (run in GitHub Actions on Ubuntu + macOS)
```

---

## Configuration & Secrets

- `config/default.yaml`: global settings (`version: 4.0.0`, index weights, sandbox & telemetry options).
- `config/models.yaml`: presets for `omlx`, `splash`, `ollama`, `lmstudio`, `vllm`, `frontier_openai`, `frontier_anthropic`, `frontier_gemini`, `frontier_openrouter`, and `frontier_custom` with per-backend `default_concurrency` and optional `pricing`.
- `config/profiles.yaml`: `quick`, `ceiling`, `standard`, and `full` run profiles.
- `config/taxonomy.yaml`: 100% original MIT capability taxonomy covering all 267 tasks (0 third-party content; see [ATTRIBUTION.md](ATTRIBUTION.md)).
- API keys are **never** hardcoded — set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, or `FRONTIER_API_KEY` in your shell environment. Unset frontier models are cleanly skipped during `--models all`.

---

## Contributing & Community

Contributions are welcome — from new seed-parameterized tasks and deterministic graders to backend configs and documentation!

- Read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, verification gates (`bench-tc verify`, `pytest`, `bench-tc coverage`), and task design rules.
- Open a [Bug Report / Feature Request / New Benchmark Task](https://github.com/train-cell/bench-tc/issues/new/choose) or join [GitHub Discussions](https://github.com/train-cell/bench-tc/discussions) for Q&A and benchmark results.
- Please review our [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md).

## License

MIT — see [LICENSE](LICENSE) and [ATTRIBUTION.md](ATTRIBUTION.md).
