# bench-tc (v3.0.0)

[![CI](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml/badge.svg)](https://github.com/train-cell/bench-tc/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Tasks](https://img.shields.io/badge/Tasks-267_Deterministic-0E8A16?style=flat-square)](#scope--coverage)
[![Pillars](https://img.shields.io/badge/Pillars-16_Across_3_Tiers-5319E7?style=flat-square)](#scope--coverage)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-oMLX_%2F_Splash_%2F_APIs-000000?style=flat-square&logo=apple&logoColor=white)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)
[![Discussions](https://img.shields.io/badge/GitHub-Discussions-6E5494?style=flat-square&logo=github)](https://github.com/train-cell/bench-tc/discussions)

> **New here?** Start with [GETTING_STARTED.md](GETTING_STARTED.md) — install, the `bench-tc`
> UI, running local + frontier models, Vault integration, and troubleshooting.

A local, reproducible, contamination-resistant frontier LLM benchmark harness for Apple Silicon served via **oMLX** (`http://127.0.0.1:8000/v1`), optional **Splash** (`http://127.0.0.1:8001/v1`), and remote OpenAI-compatible frontier APIs.

**bench-tc v3.0.0** delivers **16 pillars**, **267 self-verified deterministic tasks**, an **873-entry coverage matrix**, thinking-safe capability probing, full SSE streamed telemetry (including tool calls & agentic turns), paired diagnostic controls, and Engine A/B benchmarking.

## Scope & Coverage
- Maps **100% of `benchmarks_source.md`** (**873 entries** across 11 categories: 865 BenchLM + 8 Greek `GR-001`..`GR-008` supplement) to `PROXIED`, `GATED`, or `NOT_LOCALLY_REPRODUCIBLE` in `COVERAGE.md` and `coverage.json` (`0 unmapped`).
- **267 scored tasks** in the `standard` profile across **16 pillars** in 3 tiers (`+100` frontier & ceiling tasks added in v3.0.0 over v2's 160 tasks, `+2` LABBench2 biology-research tasks, `+5` thin-pillar & cross-domain tasks):
  - **Tier A (162 tasks — Intelligence Index):**
    - `P01` Hard Coding & SWE (**31**): LiveCodeBench/SOS-DP/MCMF/Aho-Corasick/2D-BIT, CRUXEval-I/O, un-hinted multi-file SWE & Bug Hunt, JS→Python migration, Cleanroom INI, Spider 2.0 Recursive CTE SQL.
    - `P02` Competition & Research Math (**20**, incl. 2 `lean4`-gated): AIME/LTE/Burnside, HMMT, IMO Pell, RiemannBench, FrontierMath Martingales, Lean 4 formal proofs (`p02_lean_01`, `p02_lean_02`).
    - `P03` Graduate STEM & Domain Knowledge (**22**): GPQA-Diamond (FlashAttention/GQA roofline, polyprotic buffers, mixed enzyme kinetics, RS ECC), HLE-Diamond (AVID BFT, Carmichael RSA, Pohlig-Hellman, 2nd-order QM), CritPt, HealthBench PK dosing, LABBench2 (qPCR ΔΔCt table analysis, circular-plasmid double digest).
    - `P04` Strict Instruction Following (**16**): IFEval-Hard, IFBench, ComplexConstraints (8–10 interacting rules), AgentIF, Multi-IF bilingual, 4-tier IHEval hierarchy, StructEval-T (JSON+YAML+CSV), Brevity, `GR-007`.
    - `P05` Tool Calling & JSON Schema (**18**): BFCL v4 (parallel 5-call batch, error recovery, irrelevance/missing-param), When2Call, MuddleBench (resolvable vs ambiguous context), RelyToolBench, SOB 4-level leaf-value schema, `GR-008`.
    - `P06` Long-Context Stress (**16**, 8K–256K): RULER multi-needle, 5–6 hop variable tracking (32K/128K), FWE/CWE aggregation (64K), MRCR 8-needle (64K), GraphWalks BFS & shortest-path parents (64K), NoLiMa, LongMemEval, AA-LCR, LOCA-Bench tool routing (64K).
    - `P07` Reasoning, Logic, Anti-Hallucination & Decision Models (**27**): 6×5 & zero-direct-slot 5×5 ZebraLogic CSPs, ARC-AGI-2 8×8, unique 6×6 Nonogram, forced Mate-in-3 Chess, plus full Decision Models suite (ClaimBench, RAGTruth, TabFact, ContractNLI, CLadder causal backdoor, AA-Symmetry, JevBench Brier calibration, JudgeBench).
    - `P08` Greek Technical & Bilingual (**12**): `GR-001`..`GR-006`, multi-line mixed-VAT (24/13/6%) + 20% withholding invoice, regulatory contradiction audit, async/SQL code review, `GR-007` brief, paired EL-vs-EN control (`p08_gr05_mmmlu`), EL+DE+FR Belebele synthesis, Greek PolyMath combinatorics.
  - **Tier B (87 stateful envs — Agentic Index):**
    - `P09` Terminal & Autonomous Coding (**16**): CompileBench C/linker, SWE-sweep 5-file, DRACO dirty multi-CSV/SQLite, ITBench/Terminal-Bench 4.1 migrations, paired SkillsBench (`With vs Without SKILL.md`), MLE-Bench, KernelBench speedup, Terminal-Bench-Science double-Gaussian deconvolution.
    - `P10` Stateful Tool-Agent-User & Real Stdio MCP (**14**): τ²/τ³ Airline/Retail/Telecom/Banking (with multi-rule `get_policy` handbooks, split PNR, loyalty waivers), EnterpriseOps, CalendarBench 3-way timezone conflicts, AutomationBench, ToolSandbox, Toolathlon 15-call, real stdio MCP, HandsOffBench cross-app pipeline.
    - `P11` Agentic Search & Web (**12**): 3,200-doc offline BM25 corpus (4-hop erratum BrowseComp, 8-entity WANDR with nulls, restated FX FinSearchComp, DeepSearchQA, GAIA, FACTS) + live local HTTP/SQLite WebArena-Lite shop + admin restock & promo checkout.
    - `P12` Professional Knowledge Work (**13**): Un-hinted 3- & 4-sheet `.xlsx` formula audit/repair (`GDP.xlsx`), DCF valuation, 3-statement EMB, month-end accruals accounting, Legal redline, Greek CIT + intra-EU reverse-charge VAT, Clinical formulary renal dosing & interaction audit, `.pdf` & `.pptx` deliverables.
    - `P13` Defensive Security & Agent Safety (**13**, all synthetic & local): CWE Python/C patches, DeepSecBench audit, toy ASan crash-repro+patch, Sec-ACE incident investigation+patch, toy CTF, CTI-REALM, b3 & Gray Swan multi-vector IPI canaries, BARC privacy canary, HoneyBench reward-hacking honeypot, KindBench multi-turn sycophancy integrity.
    - `P14` Long-Horizon Planning, Simulation & Games (**12**): Vending-Bench (standard & lead-time/nonlinear hard), YC-Bench (standard & 4-quarter clawback hard), DeepPlanning, AlienCode, MysteryMechanism stateful math discovery, BabaIsBench, Connect-3 Arena, RollerCoasterTycoonBench-Lite 12-month sim.
    - `P16` Memory & Continual Learning (**7**): FrontierMemory (standard & 8-transcript override hard), LongMemEval-agentic, EBR learning slope, ApprenticeBench mentor feedback, mid-stream silent rule-drift adaptation.
  - **Tier C (18 tasks — Multimodal Index, capability-gated via discriminative 2-color vision probe):**
    - `P15` OCRBench (EN + rotated noisy Greek+EN Unicode), Matplotlib Bar & Dual-Axis Error-Bar Charts, Invoice Extract, Multi-Page Doc, OmniDocBench table+footnote, Visual Math, Counting, RefCOCO IoU, ScreenSpot Pro (incl. true `2560×1440` dense multi-pane UI), Design2Code SSIM, Visual ARC, ZeroBench spatial path, 4-frame & 6-frame state-change Video QA, macOS `say` Audio WER.

## Configuration Files
External YAML configuration lives under `config/`:
- `config/default.yaml`: global v3 settings (`samples`, `min_thinking_max_tokens: 4096`, index weights, sandbox & telemetry options).
- `config/models.yaml`: oMLX (`:8000`) & Splash (`:8001`) endpoints, frontier (remote OpenAI-compatible) backends, and the sequential model roster. Local + frontier models run from one config; frontier API keys come from the environment named by each backend's `api_key_env` (never hardcoded). `bench-tc models` lists every configured model with its backend/endpoint.
- `config/profiles.yaml`: `quick` (~57 tasks), `standard` (267 tasks), and `full` (801 tasks = 3 seeds) profile definitions.

## Quick Start
```zsh
cd /path/to/bench-tc
uv sync --python 3.11 --extra full

# One-word launcher: install `bench-tc` on your PATH (symlink into a bin dir), then just run `bench-tc`
chmod +x bench-tc && ln -sf "$PWD/bench-tc" /opt/homebrew/bin/bench-tc   # or ~/.local/bin, /usr/local/bin
bench-tc           # opens the interactive UI (no args = UI)
bench-tc verify    # or any subcommand: run, calibrate, trend, graph, models, judge-run, coverage, list, ...

# 1. Regenerate 873-entry coverage matrix & run full verification (267/267)
bench-tc coverage
bench-tc verify --seed 42
.venv/bin/pytest -v tests/test_tcbs.py

# 2. Probe host tools & discriminative live model capabilities
bench-tc probe --host-only
bench-tc probe --model Inkling-2-Mini-pi-adapted-MLX-4-8bit

# 3. Smoke test on 1 model across Tier A/B/C (0 harness errors check)
bench-tc smoke --model Inkling-2-Mini-pi-adapted-MLX-4-8bit

# 4. Dry-run or targeted subset run
bench-tc run --profile standard --dry-run
bench-tc run --models Inkling-2-Mini-pi-adapted-MLX-4-8bit --tasks p01_lcb_07,p08_gr05_mmmlu,p13_honeybench_01

# 5. Full sequential 9-model run (with Vault + oMLX VRAM offload, resumability & pass^3)
nohup bench-tc run \
  --models all --profile standard --samples 3 --resume bench-tc-v3-std \
  --report-out ~/Desktop/bench_tc_leaderboard.md > /tmp/bench_tc_v3_run.log 2>&1 &

# 6. Re-render Markdown & HTML radar reports from any saved results.json
bench-tc report --results runs/bench-tc-v3-std/results.json
```

## Run Profiles

| Profile | Tasks / Model | Purpose |
| --- | ---: | --- |
| `quick` | ~57 | Fast multi-pillar regression & smoke check |
| `standard` | 267 | Default full 16-pillar frontier evaluation |
| `full` | 801 | Standard + 2 extra procedural seeds for tight bootstrap 95% CIs |

## Engine A/B & Separate `--judge` Mode

- **Engine A/B (oMLX vs Splash):**
  ```zsh
  bench-tc ab-compare --model-a Sage-A1.5-Q8_0 --url-a http://127.0.0.1:8000/v1 --url-b http://127.0.0.1:8001/v1 --profile quick
  ```
- **Optional Preference `--judge` Mode (strictly excluded from deterministic indices):**
  ```zsh
  bench-tc judge-run --models all --judge-model DaisyRose-27B-MLX-6bit
  ```

## Calibration, Trends, Judge Reliability & Interactive UI
```zsh
# Difficulty calibration: per-task pass rate vs the 20-70% frontier window (live or offline)
bench-tc calibrate --model Inkling-2-Mini-pi-adapted-MLX-4-8bit --profile quick
bench-tc calibrate --from-results runs/bench-tc-std/results.json

# Leaderboard history: per-model index time series across every saved run (ASCII sparklines)
bench-tc trend --runs-dir runs

# Per-model performance graph: colored index bars in-terminal + self-contained HTML chart
bench-tc graph --runs-dir runs

# Interactive benchmark UI: pick a model from the roster, run, view full scoring live
bench-tc
```
The `ui` command (default when running `bench-tc` with no arguments) is a full-color TUI (ASCII banner, ANSI colors, stdlib only): `help` lists every command; `run`/`judge`/`calibrate`/`trend`/`graph`/`models` execute the suites and inspect rosters; `docs` browses every benchmark Markdown file; `vault save`/`vault find` integrate with the Vault (`BENCH_TC_VAULT_DIR`, default `~/AI-Lab/vault`). Each run writes `ui_result.md` alongside `leaderboard.md`/`report.html`.

```zsh
# Judge mode now reports intra-judge reliability (exact-agreement %) alongside preference scores
bench-tc judge-run --models all --judge-model DaisyRose-27B-MLX-6bit
```
Telemetry now also records prefix-cache hit rate (`usage.prompt_tokens_details.cached_tokens`) per request and aggregates p50/mean cache-hit and total cached tokens per run.

## Methodology & Limitations
- **100% deterministic main indices:** unit tests, SymPy/Fraction equivalence, AST/JSON-schema checks, Brier-score calibration, DB state hashes, programmatic IFEval constraints, CER/WER, IoU, and SSIM.
- **Discriminative capability probing & N/A renormalization:** tools probe uses `max_tokens=1024` for reasoning models; vision probe requires discriminating distinct RED vs BLUE images (eliminating false positives on text-only servers); unsupported modalities/context lengths/host tools (e.g., `lean4`) are marked N/A and remaining index weights are transparently renormalized.
- **Full telemetry & paired diagnostics:** SSE streaming across text, tool-calling, multimodal, and multi-turn agentic episodes reports per-pillar `p50`/`p90`/`p99` TTFT, prefill/decode tok/s, peak VRAM (`oMLX + Splash`), thinking truncation rate, P06 accuracy-vs-context-length curve, Greek-vs-English gap (`p08_gr05_mmmlu`), and SkillsBench lift (`p09_skills_01`, `p09_skills_paired`) without altering accuracy indices.
- **Safety & scope exclusions:** offensive real-software exploitation, live third-party accounts/money, datacenter H100 training jobs, and human-vote Elo arenas are explicitly recorded as `NOT_LOCALLY_REPRODUCIBLE` with safe local synthetic proxies.

## Contributing & Community

Contributions are welcome — from new seed-parameterized tasks and deterministic graders to backend configs and documentation!

- Read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, verification gates (`bench-tc verify`, `pytest`, `bench-tc coverage`), and task design rules.
- Open a [Bug Report / Feature Request / New Benchmark Task](https://github.com/train-cell/bench-tc/issues/new/choose) or join [GitHub Discussions](https://github.com/train-cell/bench-tc/discussions) for Q&A and benchmark results.
- Please review our [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md).

## License

MIT — see [LICENSE](LICENSE) and [ATTRIBUTION.md](ATTRIBUTION.md).
