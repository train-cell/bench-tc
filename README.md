# bench-tc (Protocol v2.0.0)

[![CI](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml/badge.svg)](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tasks](https://img.shields.io/badge/Catalog-267_Core_%2B_19_v5_%2B_72_v6_%2B_24_Frontier-00634f?style=flat-square)](#suite-architecture-382-task-unified-catalog)
[![Platforms](https://img.shields.io/badge/Platforms-Apple_Silicon_%2B_Linux_CUDA_%2B_APIs-112e3e?style=flat-square)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

> **EN:** Open-source, MIT-licensed, deterministic LLM **quality & local inference speed** benchmark platform built for self-hosted Apple Silicon (`oMLX`, `Ollama`, `LM Studio`), Linux/CUDA (`vLLM`, `SGLang`), external CLI coding agents, and frontier APIs.
>
> **EL:** Ανοιχτού κώδικα πλατφόρμα ντετερμινιστικής αξιολόγησης **ποιότητας και τοπικής ταχύτητας LLM** με άδεια MIT — σχεδιασμένη για τοπικά μοντέλα (Apple Silicon, Linux/CUDA), CLI coding agents και cloud APIs, με ελέγξιμη στατιστική, διαχωρισμό σφαλμάτων υποδομής και offline αναφορές HTML/PNG.

- New here? See [GETTING_STARTED.md](GETTING_STARTED.md) · [Release Notes (v6 / Protocol v2.0.0)](docs/RELEASE_NOTES_v6.md) · [Migration & Rollback](docs/MIGRATION_AND_ROLLBACK.md) · [Contributing Tasks](docs/CONTRIBUTING_TASKS.md).

---

## Highlights (Protocol v2.0.0)

- **Local Speed Suite & Doctor (`doctor` / `speed` / `compare --metric speed`):**
  - `bench-tc doctor --local-only` inspects host CPU/GPU/unified-vs-discrete memory, thermal state, local endpoints, context limits, and vision/tool support with zero cloud traffic.
  - `bench-tc speed` runs 24 seeded scenarios + 7 deterministic fixtures (`quick`, `standard`, `full`, `my-machine`, `compare`) using strict monotonic client wall-clock timing, separating **TTFT p50/p95**, **Per-Request Decode (exact vs proxy)**, **Total Window Throughput**, and **Goodput** — refusing misleading comparisons across mismatched hardware, concurrency, or cache states.
- **Scoring Engine v2 & Unified Statistical Decisions (`core/comparison.py`, `core/regrade.py`):**
  - Strictly versioned schema (`protocol_version = "2.0.0"`) with non-destructive read-only normalization for legacy runs (`v2..v5`).
  - `json_exact` grader separating `content_correct` and `format_compliant`, plus non-destructive derivative regrading (`bench-tc regrade`).
  - Real offline headless Chromium **Design2Code** rendering & structural DOM/visual grading; order-invariant **P06 ECL** with zero invented depths.
  - Strictly `Δ = B − A`, unrounded Composite (`45/40/15`), standalone `P17` outside Composite, `None` (`N/A`) on empty Composite, **20,000-draw paired stratified cluster bootstrap**, binary-only McNemar with explicit method labeling, multi-sample proportion preservation, Holm-Bonferroni correction, and `δ = 1.0 pt` practical decision rule.
- **Smart Execution & Safety-by-Default (`profiles` / `manifest` / `BudgetLedger` / `Bundles v2`):**
  - Single-source profiles: `quick` (41, provisional smoke), `screen` (80 = 5/pillar, provisional), `ceiling`, `standard` (267), `full` (801), plus adaptive block planning.
  - Immutable `run_manifest.json` + strict `--resume` compatibility rejection; `execution_status` separated from `grade_status` (HTTP 507 / infra failures recorded as `infra_error`/`pending`, never `0.0`) with selective repair.
  - Local-only `bench-tc auto` by default (0 cloud calls unless `--allow-cloud`), safe `--offload-mode shared` default, pre-call `BudgetLedger` + `--strict-budget`, exact `run_dir` post-hooks, and **Bundles v2** with trace-free `--public` allowlist.
- **Editorial HTML Reports, Speed UI & Social Cards v2 (`report.html` / `speed_report.html` / `export-social` / `share`):**
  - Zero-CDN editorial light HTML (`#fcfcf8`, `#142734`, `#00634f`, `#112e3e`, 1220px desktop + 244px sticky nav, responsive 360px/768px/1440px, EL+EN switch, interactive SPA trace diff, print/reduced-motion/keyboard accessibility).
  - Editorial dark Social Cards v2 (`#101f2a`, `#f6f3eb`, `#83edca`, `#ffd083`) with 3-bar `bench-tc` logo mark, 3-slide Decision/Changes/Verification pack, distinct `1080×1350` / `1600×900` / `1200×1200` layouts, Speed single & H2H cards, quant-preserving unique aliases, >5 pagination, local `$0` → memory/latency swap, `.alt.txt` sidecars, `<=280`-char X thread splitting, and post-render label bounds/overlap verification.
  - Strict loopback `bench-tc serve` and protocol-grouped `bench-tc build-pages` isolating Legacy Archive from Protocol v2.0.0.
- **382-Task Unified Catalog (267 Core + 19 v5 + 72 v6 + 24 Frontier Ceiling Opt-In):**
  - Core 267 tasks + 19 v5 extensions untouched (`verify` / `verify-v5`).
  - `+72` opt-in tasks (`--with-v6-expansion`, `verify-v6`) across 6 versioned packs (`4 everyday + 4 edge + 4 state_change_incomplete` per pack), marked `certified_ranking_eligible = False` until calibrated via the 16-anchor gate (`core/task_quality.py`).
  - `+24` opt-in **Frontier Ceiling** tasks (`--with-frontier-ceiling`, `verify-frontier`): 12 real multi-turn stateful sandbox environments (real `sqlite3` ACID/policy-drift ledgers, real 4-commit `git bisect`, real multi-threaded race/backpressure, real 3-sheet `openpyxl` Excel formula audit, real Greek myDATA VAT CSV, real `clang -fsanitize=address` C heap-overflow PoC + patch, GDPR erasure + prompt-injection defense, multi-role handoff arbitration) + 12 non-saturated single-turn frontier tasks (Min-Cost Max-Flow, domain-separated Merkle proofs, short-circuit lexical expression compiler, $n \sim 10^{15}$ modular recurrence, CRT, exact determinant, Arrhenius × Bayes kinetics, formal proof bug audit, 6×6 CSP, real ~32K-token 3-hop log revision haystack, multi-authority abstention, 3-panel visual cross-check).

---

## Install

```zsh
# Option A: install via uv
uv tool install git+https://github.com/train-cell/bench-tc

# Option B: clone for local development
git clone https://github.com/train-cell/bench-tc.git
cd bench-tc
uv sync --python 3.11 --group dev
```

Run `bench-tc` with **0 arguments** to launch the interactive menu (Local Speed, Quality Benchmark, Compare/Inspect, Doctor).

---

## Quick Start (First-Use Commands)

```zsh
# 1. Inspect local hardware, endpoints & capabilities (zero cloud calls)
bench-tc doctor --local-only

# 2. Measure local inference speed ("How fast is my model here?")
bench-tc speed --model <model-id> --profile quick --mode my-machine
bench-tc compare runs/<speed-a> runs/<speed-b> --metric speed

# 3. Run deterministic quality evaluation (local-only by default)
bench-tc auto --profile screen --seed weekly
bench-tc run --models <model-a>,<model-b> --profile standard --seed 42 --offload-mode shared

# 4. Run with opt-in v6 expansion (72 tasks), Frontier Ceiling (24 real envs/hard tasks), or custom packs
bench-tc run --models <id> --with-v6-expansion --with-frontier-ceiling --seed 42
bench-tc run --models <id> --pack config/custom_pack.example.yaml --pack-only
bench-tc repair runs/<run-id>   # selectively retry ONLY infra_error/pending tasks

# 5. Regrade private historical run non-destructively (new derivative file)
bench-tc regrade runs/<old-run>/results.json --out-dir runs/<old-run>-regraded

# 6. Export audit-grade editorial Social Cards v2 (EL/EN), Share Pack & sanitized public bundle
bench-tc export-social runs/<run-id> --theme dark --aspect carousel --lang el
bench-tc share runs/<run-id>
bench-tc bundle runs/<run-id> --public && bench-tc verify-bundle runs/<run-id>/<run-id>.bench-bundle.tar.gz

# 7. Browse locally on loopback & verify all deterministic suites (382 tasks total)
bench-tc serve --runs-dir runs --host 127.0.0.1 --port 8765
bench-tc verify --seed 42 && bench-tc verify-v5 --seed 42 && bench-tc verify-v6 --seed 42 && bench-tc verify-frontier --seed 42
uv run pytest -v
```

---

## Suite Architecture (382-Task Unified Catalog)

| Tier / Pack | Index / Role | Pillars | Tasks | Focus |
| --- | --- | --- | ---: | --- |
| **Tier A (Core)** | Intelligence Index (45%) | `P01`–`P08` | **162** | Hard Coding & SWE (`31`), Math & Lean 4 (`20`), Graduate STEM (`22`), Strict IF (`16`), Tool Calling (`18`), Long-Context 8K–256K (`16`), Logic/CSP/Calibration (`27`), Greek Technical & Bilingual (`12`) |
| **Tier B (Core)** | Agentic Index (40%) | `P09`–`P14`, `P16` | **87** | Terminal & Autonomous Coding (`16`), Stateful Tool-User & MCP (`14`), Offline Search & Local WebArena (`12`), Knowledge Work (`13`), Defensive Security (`13`), Planning & Games (`12`), Continual Memory (`7`) |
| **Tier C (Core)** | Multimodal Index (15%) | `P15` | **18** | OCR, Charts, Invoices, Multi-Page Docs, Visual Math, Counting, RefCOCO, 4K GUI, Real-Browser Design2Code, Visual ARC, Video QA, Speech WER |
| **v5 Extensions** | Opt-In (`--with-v5-extensions`) | `Safety+`, `P17` (standalone), `GR-v2`, `MM-v2` | **+19** | Prompt Injection & Over-Refusal (`9`), Multi-Agent Handoff & Conflict Merge (`2`, excluded from Composite), Greek v2 (`4`), Multimodal v2 (`4`) |
| **v6 Expansion** | Opt-In (`--with-v6-expansion`, uncalibrated) | 6 Versioned Packs | **+72** | Stateful Transactions (`12`), Greek Docs & Visual Invariants (`12`), Revisions/Citations/Abstention (`12`), Memory Lifecycle & Deletion (`12`), Software Evolution & Recovery (`12`), Office Workbooks & Multi-Role (`12`) |
| **Frontier Ceiling** | Opt-In (`--with-frontier-ceiling`, uncalibrated) | Real Envs + Frontier Hard | **+24** | 12 real multi-turn stateful envs (SQLite ACID/drift, 4-commit `git bisect`, multi-threaded backpressure, 3-sheet `openpyxl` Excel, Greek myDATA VAT, `clang -fsanitize=address` C PoC+patch, GDPR erasure, multi-role arbitration) + 12 hard single-turn frontier tasks (MCMF, Merkle, compiler, $10^{15}$ recurrence, CRT, ~32K 3-hop log haystack, 3-panel visual) |

---

## Contributing & License

- See [CONTRIBUTING.md](CONTRIBUTING.md), [docs/CONTRIBUTING_TASKS.md](docs/CONTRIBUTING_TASKS.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md).
- Licensed under **MIT** — see [LICENSE](LICENSE) and [ATTRIBUTION.md](ATTRIBUTION.md).
