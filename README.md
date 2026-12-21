# bench-tc (v5.0.0)

[![CI](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml/badge.svg)](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tasks](https://img.shields.io/badge/Tasks-267%2B19_Deterministic-0E8A16?style=flat-square)](#16-pillar-suite-architecture-267-tasks--v5-extensions)
[![Seed Variation](https://img.shields.io/badge/True_Seed_Variation-100%25_(267%2F267)-0284C7?style=flat-square)](#highlights-v500)
[![Platforms](https://img.shields.io/badge/Platforms-Apple_Silicon_%2B_Linux_CUDA_%2B_APIs-000000?style=flat-square)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)
[![Discussions](https://img.shields.io/badge/GitHub-Discussions-6E5494?style=flat-square&logo=github)](https://github.com/train-cell/bench-tc/discussions)

> **New here?** Start with [GETTING_STARTED.md](GETTING_STARTED.md) — 1-command install, `bench-tc auto`, X/Twitter PNG card exports, head-to-head `versus`, Failure Inspector, and private Python/YAML holdout packs.

**bench-tc** is a 100% MIT-licensed, deterministic, contamination-resistant frontier LLM & coding-agent benchmark platform for **Apple Silicon (oMLX / Splash / LM Studio / Ollama)**, **Linux / NVIDIA CUDA (vLLM / SGLang)**, **external CLI coding agents**, and **cloud frontier APIs (OpenAI, Anthropic, Google Gemini, OpenRouter)**.

<p align="center">
  <img src="docs/assets/tui-preview.svg" alt="bench-tc interactive terminal UI" width="840"/>
</p>

<p align="center">
  <img src="docs/assets/radar-pareto-preview.svg" alt="bench-tc 16-pillar radar and Pareto frontier report" width="880"/>
</p>

---

## Highlights (v5.0.0)

- **100% True Contamination-Resistance (`267/267 = 100.0%`):** content-only `task_hash()`, full procedural seed variation across all 16 pillars (`seed=42` vs `seed=99` = 267/267 distinct hashes), synchronized `--seed weekly` (`YYYY-Www`), memorization detector (`bench-tc canary` / GMR), plus external **Python & declarative YAML holdout packs** (`--pack`).
- **Social Media Graph Studio & Share Pack (`export-social` / `versus` / `share`):** 1-command retina **1600×900 PNG & SVG** cards (`dark` / `light` / `obsidian`, `16x9` / `square` / `carousel`) for X/Twitter, LinkedIn, Reddit & GitHub — Executive Radar, Ranked Leaderboard, Pareto Cost/Speed, 16-Pillar Heatmap, and Head-to-Head **VS Battle Cards** with Exact McNemar p-values + turnkey `x_post.txt` / `x_thread.txt` / `reddit_post.md` / shields.io badges.
- **Zero-Friction Autonomous Benchmarking (`auto` / `sweep` / `watch` / `--budget` / `--notify`):** `bench-tc auto` discovers live servers & API keys automatically; `bench-tc sweep` runs multi-model overnight queues with VRAM offload & error isolation; `--budget 10m` / `--max-usd 1.50` / `--adaptive` (IRT-lite) enforce strict budgets; `--notify macos|discord|slack|telegram` pushes completion summaries with attached PNG cards.
- **Lab & Hardware Science (`diff` / `quant-audit` / `ecl` / `micro-profile` / `route-sim`):** CI regression gate (`bench-tc diff --fail-on-drop`), overthinking token efficiency, quantization retention profiler (`BF16` vs `6bit`/`4bit`), Effective Context Length (`ECL@90` + 2D Needle-Depth SVG Heatmap), ITL p99 jitter / thermal drift / Joules-per-task micro-profiler, and 0-cost offline hybrid router simulator (`bench-tc route-sim`).
- **True Multi-Provider SSE Streaming & Atomic Resume:** native **OpenAI**, **Anthropic Messages SSE**, and **Google Gemini SSE** streaming with real TTFT/decode/ITL telemetry, fsync atomic `checkpoint.jsonl` resume, live progress bar, unbiased `pass@k` + `pass^k`, and `--tool-mode prompted` fallback.
- **Interactive Offline SPA Report & Local Dashboard (`serve` / `build-pages` / `inspect`):** zero-CDN interactive filter & **side-by-side trace diff** explorer inside `report.html`, `bench-tc serve` local runs browser, verified 7-model Apple Silicon `baselines/` + automated GitHub Pages leaderboard, and CLI/TUI `bench-tc inspect`.
- **Agentic Frontier & Extensions (`agent-eval` / `verify-v5` / `Dockerfile.eval` / `bundle`):** external CLI coding-agent evaluation (`--agent-cmd` for OpenCode / Claude Code / Codex CLI / Aider), deterministic tool chaos (`--chaos light|medium|hard`), `P17` Multi-Agent / Frontier Sandwich orchestration, Indirect Prompt Injection + Over-Refusal F1, Greek v2 (`GR-009`..`GR-012`), Multimodal v2, SHA-256 signed bundles (`bundle` / `verify-bundle`), and HuggingFace / Obsidian / Inspect AI / MLflow / W&B bridges.

---

## Install (1 Command)

```zsh
# Option A: install globally as a CLI tool via uv (includes all runtime dependencies)
uv tool install git+https://github.com/train-cell/bench-tc

# Option B: clone for development / custom packs
git clone https://github.com/train-cell/bench-tc.git
cd bench-tc
uv sync --python 3.11 --group dev
chmod +x bench-tc && ln -sf "$PWD/bench-tc" /opt/homebrew/bin/bench-tc
```

Run `bench-tc` with no arguments to open the interactive TUI, or `bench-tc auto` for zero-config autonomous benchmarking.

---

## Quick Start

```zsh
# 1. Zero-config autonomous benchmark + auto X/Twitter PNG cards
bench-tc auto --budget 10m --seed weekly

# 2. Head-to-head shootout + 1600x900 Battle Card PNG
bench-tc versus Qwen4-35B-A3B-oQ6e-mtp gpt-5.2 --profile quick

# 3. Export retina PNG/SVG social graphs & complete share pack (tweet, thread, Reddit, badge)
bench-tc export-social runs/<run-id> --theme dark --aspect 16x9
bench-tc share runs/<run-id>

# 4. Run with domain presets, budgets, chaos, or private Python/YAML holdout packs
bench-tc run --models <id> --preset coding --seed weekly --export-social
bench-tc run --models <id> --budget 15m --max-usd 1.50 --adaptive --chaos medium
bench-tc run --models <id> --pack config/custom_pack.example.yaml --pack-only

# 5. Lab analysis: Regression gate, Quantization audit, ECL heatmap, Router sim, Canary GMR
bench-tc diff runs/<baseline> runs/<candidate> --fail-on-drop 2.0
bench-tc quant-audit --ref runs/<bf16> --candidates runs/<q6> runs/<q4>
bench-tc ecl --from-results runs/<run-id>/results.json
bench-tc micro-profile runs/<run-id>
bench-tc route-sim runs/<local>/results.json runs/<frontier>/results.json
bench-tc canary --canonical runs/<s42> --mutated runs/<s99>

# 6. Inspect traces, browse locally, sign bundles, export to HF/Inspect/Obsidian
bench-tc inspect runs/<run-id>
bench-tc serve --runs-dir runs --port 8765
bench-tc bundle runs/<run-id> && bench-tc verify-bundle runs/<run-id>/<run-id>.bench-bundle.tar.gz
bench-tc export-hf runs/<run-id>/results.json --out model_card.md
bench-tc export-inspect runs/<run-id>/results.json --out inspect_log.json

# 7. Verify 100% deterministic integrity (267 standard + v5 extensions + 100% seed regen)
bench-tc coverage && bench-tc selftest
bench-tc verify --seed 42 && bench-tc verify-v5 --seed 42
bench-tc regen --seed 99 --baseline-seed 42
uv run pytest -v
```

---

## 16-Pillar Suite Architecture (267 Tasks + v5 Extensions)

| Tier | Index | Pillars | Tasks | Focus |
| --- | --- | --- | ---: | --- |
| **Tier A** | Intelligence Index | `P01`–`P08` | **162** | Hard Coding & SWE (`31`), Competition & Lean 4 Math (`20`), Graduate STEM & LABBench2 (`22`), Strict IF & Hierarchy (`16`), Tool Calling & JSON Schema (`18`), Long-Context 8K–256K (`16`), Logic/CSP/Calibration/Anti-Hallucination (`27`), Greek Technical & Bilingual `GR-001..GR-008` (`12`) |
| **Tier B** | Agentic Index | `P09`–`P14`, `P16` | **87** | Terminal & Autonomous Coding (`16`), Stateful Tool-Agent-User & Live Stdio MCP (`14`), Offline BM25 Search & Local WebArena (`12`), Knowledge Work Excel/Finance/Legal/Tax/Clinical/PDF/PPTX (`13`), Defensive Security & Safety Canaries (`13`), Long-Horizon Planning & Games (`12`), Memory & Continual Adaptation (`7`) |
| **Tier C** | Multimodal Index | `P15` | **18** | Multilingual OCR, Dual-Axis Charts, Invoices, Multi-Page Docs, Visual Math, Counting, RefCOCO BBox, 4K ScreenSpot GUI, Design2Code SSIM, Visual ARC, 4/6-Frame Video QA, Speech WER |
| **v5 Pack** | Frontier Extensions | `Safety+`, `P17`, `GR-v2`, `MM-v2` | **+19** | Indirect Prompt Injection (CSV/HTTP/README/PDF) & Over-Refusal Twins (`9`), `P17` Multi-Agent Handoff & Conflict Merge + `bench-tc sandwich` (`2`), Greek myDATA/Code-Switch/FEK/Noisy OCR (`4`), Noisy Table/Diagram-to-Code/Single & Multi-Step Vision-Action (`4`) |

---

## Package Layout

```text
src/bench_tc/
├── cli.py                   # Unified `bench-tc` CLI entrypoint
├── ui.py                    # Full-color interactive TUI (live discovery, export, share, inspect)
├── inspector.py             # Failure & trace drilldown inspector (`bench-tc inspect`)
├── runner.py                # Master verifier, atomic checkpointing, live progress & reports
├── core/                    # engine, providers (SSE), sandbox (Seatbelt/Docker), hardware, stats, planner, bundles, packs (Py+YAML), taxonomy, graders, inventory
├── pillars/                 # Tier A, Tier C, 16 per-pillar modules (p01..p16), by_pillar facade, safety_plus, greek_v2, multimodal_v2
├── agents/                  # ReAct harness, chaos injector, external_agent (--agent-cmd), p17_multi_agent, Tier B envs
├── analysis/                # diff_gate, router_sim, quant_audit, ecl, micro_profiler, canary
├── automation/              # autonomous (`auto`/`wizard`), sweep (`sweep`/`watch`), versus, notify
├── reports/                 # pareto, social_cards (PNG+SVG), share_pack, interactive_spa, server, pages_builder
└── integrations/            # bridges (HuggingFace, Obsidian, Inspect AI, MLflow, W&B)
baselines/                   # Verified sanitized Apple Silicon MLX reference baselines (GitHub Pages source)
config/                      # default.yaml, models.yaml, profiles.yaml, taxonomy.yaml, private_pack.example.py, custom_pack.example.yaml
Dockerfile.eval              # Reproducible hermetic evaluation container (Python 3.11, Node, Clang ASan, espeak-ng)
tests/                       # Full TDD pytest suite (61+ tests across v2–v5 + audit gaps + ruff + mypy in Ubuntu & macOS CI)
```

---

## Contributing & Community

Contributions are welcome — from new seed-parameterized tasks and declarative YAML packs to backend configs and verified baseline PRs!

- Read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, verification gates (`bench-tc verify`, `bench-tc verify-v5`, `pytest`, `ruff`, `mypy`), and task design rules.
- Open a [Bug Report / Feature Request / New Benchmark Task](https://github.com/train-cell/bench-tc/issues/new/choose) or join [GitHub Discussions](https://github.com/train-cell/bench-tc/discussions) for Q&A and benchmark results.
- Please review our [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md).

## License

MIT — see [LICENSE](LICENSE) and [ATTRIBUTION.md](ATTRIBUTION.md).
