# bench-tc v6.0.0 Release Notes (Protocol v2.0.0)

> **EN / EL Summary:** `bench-tc v6.0.0` upgrades the scoring engine, local speed benchmarking, execution reliability, editorial HTML/Social UI, and opt-in task catalog based on the complete 10-chapter independent engineering audit (`ID-01..ID-28`, `P01..P17`).

## Key Additions & Fixes

### 1. Local Speed Suite & Environment Doctor (`bench-tc doctor`, `bench-tc speed`, `bench-tc compare --metric speed`)
- **`bench-tc doctor --local-only`**: checks OS/CPU/RAM/GPU memory architecture, thermal state, local endpoints (`oMLX`, `Ollama`, `LM Studio`, `vLLM`, `SGLang`), context limits, and tool/vision capabilities with zero cloud calls.
- **`bench-tc speed`**: 24 seeded scenarios + 7 deterministic fixtures (`quick`, `standard`, `full`, `my-machine`, `compare`), strict client monotonic clock (`time.perf_counter_ns()`), separated **TTFT p50/p95**, **Per-Request Decode tok/s (exact vs proxy)**, **Total Window Throughput**, and **Goodput** — never conflating concurrency or cache states.
- **0-Argument Interactive Menu (`bench-tc`)**: 4 clear local-first entry paths (Speed Benchmark, Quality Benchmark, Compare/Inspect, Doctor/Settings) plus full legacy subcommand compatibility.

### 2. Versioned Schema & Scoring Engine v2 (`Protocol 2.0.0`)
- Explicit versioned schema (`schema_version="2.0.0"`, `protocol_version="2.0.0"`), non-destructive read-only normalization for legacy `v2..v5` runs (`normalize_legacy_run()`).
- **`json_exact` grader** with separate `content_correct` and `format_compliant` flags, eliminating false rejections on P04/P07/P08/P11 + private derivative regrading (`bench-tc regrade`) that never overwrites originals.
- **Real offline headless Chromium Design2Code** rendering & structural DOM/visual grading (replacing regex placeholder).
- **Order-invariant P06 ECL** using real task depth/context metadata (never inventing depths or hardcoded `8192`).
- **Unified Statistical Comparison Engine (`core/comparison.py`)**: strictly `Δ = B − A`, unrounded Composite `45/40/15`, standalone `P17` outside Composite, empty Composite = `None` (`N/A`), 20,000-draw paired stratified cluster bootstrap, binary-only McNemar with explicit method labeling, multi-sample proportion preservation, Holm-Bonferroni correction, and `δ = 1.0 pt` practical decision rule.

### 3. Benchmark Expansion v6 (`+72` v6 Core + `+24` Frontier Ceiling = `382`-Task Unified Catalog)
- 6 opt-in versioned packs (`--with-v6-expansion`, `EXPANSION_V6_VERSION = "1.0.0"`) × 12 tasks (`4 everyday + 4 edge + 4 state_change_incomplete`), all flagged `certified_ranking_eligible = False` until calibrated via the 16-anchor calibration protocol (`core/task_quality.py`).
- **24-Task Opt-In Frontier Ceiling Pack** (`--with-frontier-ceiling`, `bench-tc verify-frontier`): 12 real multi-turn sandbox environments (`sqlite3`, 4-commit `git`, multi-threaded backpressure, 3-sheet `openpyxl` Excel formulas, Greek myDATA VAT CSV, real `clang -fsanitize=address` C overflow PoC + bounds patch, GDPR erasure + injection defense, multi-role arbitration) + 12 non-saturated frontier single-turn tasks (Min-Cost Max-Flow, Merkle proofs, short-circuit lexical compiler, $10^{15}$ modular recurrence, CRT, exact determinant, Arrhenius × Bayes, formal proof bug audit, 6×6 CSP, ~32K-token 3-hop haystack, multi-authority abstention, 3-panel visual reconciliation).
- Automated anti-false-reject / anti-false-accept grader audit, near-duplicate prompt detector, and contributor guide (`docs/CONTRIBUTING_TASKS.md`).
- Standard 267 tasks + 19 v5 extensions remain untouched (`bench-tc verify`, `bench-tc verify-v5`, `bench-tc verify-v6`, `bench-tc verify-frontier`).

### 4. Smart Execution & Production Infrastructure (`ID-01..ID-28`)
- Single-source profile registry (`core/profiles.py`): `quick` (41), `screen` (80 = 5/pillar), `ceiling`, `standard` (267), `full` (801), plus adaptive block planner.
- Immutable `run_manifest.json` + strict `--resume` compatibility check (rejecting seed, model revision, template, or budget mismatches).
- Strict separation of `execution_status` vs `grade_status`: HTTP 507 / infra failures record `infra_error` + `pending` + `pass_at_1=None` (never `0.0`), with selective repair.
- Default `offload_mode="shared"` (never silently unloading third-party server models), local-only `bench-tc auto` by default (zero silent cloud fallback even when `OPENAI_API_KEY` is set), pre-call `BudgetLedger` + `--strict-budget`, exact `run_dir` post-hooks, and Bundles v2 with public trace-free allowlist.

### 5. Editorial HTML UI, Speed UI & Social Cards v2
- Zero-CDN editorial light `report.html` & `speed_report.html` (`#fcfcf8`, `#142734`, `#00634f`, `#112e3e`, 1220px max-width, sticky 244px nav, responsive 360px/768px/1440px, EL+EN toggle, print/reduced-motion/keyboard support).
- Editorial dark Social Cards v2 (`#101f2a`, `#f6f3eb`, `#becad1`, `#83edca`, `#ffd083`, `#405463`) with 3-bar `bench-tc` logo mark, 3-slide editorial story pack, distinct 1080×1350 / 1600×900 / 1200×1200 layouts, Speed single & H2H cards, quant-preserving unique aliases, >5 pagination, local `$0` -> memory/latency substitution, `.alt.txt` sidecars, `<=280`-char thread splitting, and post-render Matplotlib bounds/overlap verification.
- Strict loopback `bench-tc serve` and protocol-grouped `bench-tc build-pages` isolating Legacy Archive from Protocol v2 rankings.

### 6. Performance Highlights (Verified Locally)
- CLI `--help` startup: **907.4 ms → 72.3 ms (`12.6×` faster)** via lazy imports.
- Binary paired bootstrap (2,000 draws, 849 pairs, 21 repeats): **290.9 ms → 0.48 ms (`611×` faster)**; full 20,000-draw stratified cluster bootstrap completes in **34.5 ms** median.
- 7-model final report generation (7 repeats): **950.6 ms → 41.5 ms cold / 33.6 ms warm (`22.9×–28.3×` faster)**; incremental 7-model updates compute **21** unique pairs instead of **56**.
