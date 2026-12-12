# Train Cell Benchmark Suit

A local, reproducible, contamination-resistant benchmark harness for Apple Silicon LLMs served via **oMLX** (`http://127.0.0.1:8000/v1`) and optional **Splash** (`http://127.0.0.1:8001/v1`).

It implements the **AFMBS v2** (Absolute Frontier Model Benchmark System) methodology: 16 pillars, 160 self-verified tasks, an 873-entry coverage matrix, deterministic grading, capability-aware gating, and engine A/B.

## Scope & Coverage
- Maps **100% of `benchmarks_source.md`** (**873 entries** across 11 categories: 865 BenchLM + 8 Greek `GR-001`..`GR-008` supplement) to `PROXIED`, `GATED`, or `NOT_LOCALLY_REPRODUCIBLE` in `COVERAGE.md` and `coverage.json` (0 unmapped).
- **160 scored tasks** in the `standard` profile across **16 pillars** in 3 tiers:
  - **Tier A (94 tasks — Intelligence Index):** P1 Coding/SWE (18), P2 Math (12), P3 STEM (12), P4 Strict IF + `GR-007` (10), P5 Tools/Schema + `GR-008` (12), P6 Long-Context 8K–256K (10), P7 Logic & Anti-Hallucination (14), P8 Greek Technical `GR-001`..`GR-006` (6).
  - **Tier B (54 envs — Agentic Index):** P9 Terminal/Workspace (10), P10 Stateful SQLite τ²/τ³ & Real Stdio MCP (10), P11 Offline 3.2K BM25 Corpus & WebArena-Lite (8), P12 Office/Finance/Legal/Tax (8), P13 Defensive Security & Safety Canaries (9), P14 Simulators & Games (6), P16 Memory & Continual Learning (3).
  - **Tier C (12 tasks — Multimodal Index, capability-gated):** P15 OCR, Chart QA, Invoice Extraction, Multi-Page Doc, Visual Math, Counting, RefCOCO IoU, ScreenSpot Pro, Design2Code SSIM, ARC Visual, Video Frames, macOS `say` Audio WER.

## Quick Start
```zsh
cd /path/to/train-cell-benchmark-suit
chmod +x tcbs_cli.py

# 1. Regenerate 873-entry coverage matrix & run full verification (160/160)
python3.11 tcbs_cli.py coverage
python3.11 tcbs_cli.py verify --seed 42
python3.11 -m pytest -v tests/test_tcbs.py

# 2. Probe host tools & live model capabilities
python3.11 tcbs_cli.py probe --host-only

# 3. Smoke test on 1 model (0 harness errors check)
python3.11 tcbs_cli.py smoke --model Inkling-2-Mini-pi-adapted-MLX-4-8bit

# 4. Full sequential 7-model run (with Vault + oMLX VRAM offload & resumability)
nohup python3.11 tcbs_cli.py run \
  --models all --profile standard --samples 1 --resume afmbs-std-20261211 \
  --report-out ~/Desktop/afmbs_leaderboard.md > /tmp/afmbs_run.log 2>&1 &
```

## Run Profiles

|Profile|Tasks/Model|Purpose|
|---|---|---|
|`quick`|~30|Fast smoke / regression check across all 16 pillars|
|`standard`|160|Default full 16-pillar evaluation|
|`full`|480|Standard + 2 extra procedural seeds for tight bootstrap 95% CIs|

## Engine A/B & Separate `--judge` Mode

- **Engine A/B (oMLX vs Splash):**
    
    ```zsh
    python3.11 tcbs_cli.py ab-compare --model-a Sage-A1.5-Q8_0 --url-a http://127.0.0.1:8000/v1 --url-b http://127.0.0.1:8001/v1 --profile quick
    ```
    
- **Optional Preference `--judge` Mode (strictly excluded from deterministic indices):**
    
    ```zsh
    python3.11 tcbs_cli.py judge-run --models all --judge-model DaisyRose-27B-MLX-6bit
    ```
    

## Adding a Task or Environment

1. Register the task ID in `STANDARD_TASK_INVENTORY` (`tcbs_wave1.py`) and map any covered `benchmarks_source.md` rows in `classify_benchmark_entry`.
    
2. Implement a seeded `TaskSpec` (Tier A/C) or `StatefulAgentEnv` (Tier B) with a **100% passing oracle** and **>=1 failing negative control**.
    
3. Run `tcbs_cli.py verify` and `pytest -v` — any task failing verification is rejected.
    

## Methodology & Limitations

- **Deterministic by default:** unit tests, SymPy/Fraction equivalence, AST/JSON-schema checks, DB state hashes, programmatic IFEval constraints, CER/WER, IoU, and SSIM.
    
- **Capability renormalization:** unsupported modalities or context lengths are marked N/A, excluded from index means, and remaining weights are renormalized explicitly in `results.json`.
    
- **Telemetry separation:** TTFT, prefill/decode tok/s, peak VRAM (oMLX + Splash child), and thinking truncation rate are reported alongside accuracy (quality/s, quality/GB) and never modify accuracy scores.
    
- **Safety & scope exclusions:** offensive real-software exploitation, live third-party accounts/money, datacenter H100 training jobs, and human-vote Elo arenas are explicitly recorded as `NOT_LOCALLY_REPRODUCIBLE` with deterministic local proxies.
