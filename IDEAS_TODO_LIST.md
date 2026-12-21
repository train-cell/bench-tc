# `bench-tc` — Ideas & Roadmap To-Do List (`v5.0.0` — 28/28 AUDITED & EMPIRICALLY VERIFIED)

> **Status:** **28 / 28 IDs (`ID-01` .. `ID-28`) IMPLEMENTED, DEEP-AUDITED & EMPIRICALLY VERIFIED** in `bench-tc v5.0.0`.
> Verified across `tests/test_bench_tc.py` + `tests/test_v5_wave1.py` .. `tests/test_v5_wave7.py` + `tests/test_v5_audit_gaps.py` (**61 tests**), `bench-tc coverage`, `bench-tc selftest`, `bench-tc verify` (267/267 × multiple seeds + `--seed weekly`), `bench-tc regen` (**267/267 = 100.0% true seed variation**), `bench-tc verify-v5` (17 extension tasks + 2 P17 multi-agent envs = 100% PASS), `ruff check`, `mypy` (48 files, 0 issues), live oMLX Apple Silicon run (`--seed weekly`, streaming ITL, overthinking analytics, signed bundle official hash verification), visual `1600×900` PNG card inspection, and isolated fresh wheel install outside the repo.

---

## Summary Matrix (`28 / 28 Verified`)

| ID | Ιδέα | Status | Key Module / Command | Verification Test |
| --- | --- | :---: | --- | --- |
| `ID-01` | Public Baseline Leaderboard, GitHub Pages (with 16-Pillar Radars) & Model Cards | ✅ | `baselines/`, `pages_builder.py`, `.github/workflows/pages.yml`, `bench-tc build-pages` | `test_v5_wave5.py`, `test_v5_audit_gaps.py` |
| `ID-02` | `bench-tc diff` Regression Gate, Overthinking Analytics & `--sweep-max-tokens` | ✅ | `analysis/diff_gate.py`, `bench-tc diff`, `bench-tc run --sweep-max-tokens` | `test_v5_wave2.py`, `test_v5_audit_gaps.py` |
| `ID-03` | True SSE Streaming (Anthropic/Gemini) + Atomic Resume + Progress + Unbiased `pass@k` | ✅ | `core/providers.py`, `core/stats.py`, `runner.py` (`CheckpointStore`, `ProgressTracker`, `pass@k`/`pass^k` reports) | `test_v5_wave1.py`, `test_v5_audit_gaps.py` |
| `ID-04` | External Coding Agent Benchmarking (`--agent-cmd`), LLM User Sim & `Dockerfile.eval` | ✅ | `agents/external_agent.py`, `Dockerfile.eval`, `bench-tc agent-eval`, `bench-tc run --agent-cmd` | `test_v5_wave6.py`, `test_v5_audit_gaps.py` |
| `ID-05` | 100% Seed Variation + 16 Per-Pillar Contributor Modules + YAML Packs + `ruff`/`mypy` + Release CI | ✅ | `pillars/p01_coding.py`..`p16_memory.py`, `core/packs.py`, `core/graders.py`, `core/inventory.py`, `.github/workflows/release.yml` | `test_v5_wave1.py`, `test_v5_wave7.py`, `test_v5_audit_gaps.py` |
| `ID-06` | Interactive Trace-Diff Offline SPA Report (Difficulty Filter + Tool Calls) & `bench-tc serve` | ✅ | `reports/interactive_spa.py`, `reports/server.py`, `bench-tc serve` | `test_v5_wave5.py`, `test_v5_audit_gaps.py` |
| `ID-07` | Quantization & KV-Cache Degradation Profiler (`quant_audit.svg` + Per-Workload Safe Recs) | ✅ | `analysis/quant_audit.py`, `bench-tc quant-audit` | `test_v5_wave4.py`, `test_v5_audit_gaps.py` |
| `ID-08` | Effective Context Length (ECL@90), Live Sweep Mode & 2D Needle-Depth Heatmap SVG | ✅ | `analysis/ecl.py`, `bench-tc ecl` (`--from-results` & live `--model`) | `test_v5_wave4.py`, `test_v5_audit_gaps.py` |
| `ID-09` | Engine Micro-Profiler: ITL p99 Jitter, Prefix Cache Speedup, Thermal Drift & J/Task | ✅ | `analysis/micro_profiler.py`, `core/engine.py`, `runner.py`, `bench-tc micro-profile` | `test_v5_wave4.py`, `test_v5_audit_gaps.py` |
| `ID-10` | Isomorphic Perturbation & Memorization Detector (`bench-tc canary` offline & live `--model`) | ✅ | `analysis/canary.py`, `bench-tc canary` | `test_v5_wave4.py`, `test_v5_audit_gaps.py` |
| `ID-11` | Multi-Turn Adversarial Safety, Indirect Prompt Injection (CSV/HTTP/README/PDF) & Over-Refusal F1 | ✅ | `pillars/safety_plus.py` (9 tasks + `score_safety_plus_results`), `bench-tc verify-v5`, `--with-v5-extensions` | `test_v5_wave6.py`, `test_v5_audit_gaps.py` |
| `ID-12` | Multi-Agent Orchestration & "Frontier Sandwich" Pillar (`P17` + `bench-tc sandwich`) | ✅ | `agents/p17_multi_agent.py`, `bench-tc sandwich`, `bench-tc verify-v5` | `test_v5_wave6.py`, `test_v5_audit_gaps.py` |
| `ID-13` | Greek & Low-Resource Production Fidelity v2 (`GR-009`..`GR-012`) & Multilingual Drift Report | ✅ | `pillars/greek_v2.py`, `runner.py` (`paired_deltas.multilingual_drift`), `bench-tc verify-v5` | `test_v5_wave6.py`, `test_v5_audit_gaps.py` |
| `ID-14` | Deterministic Tool-Use Chaos & Fault Injection Suite (`--chaos`) + Chaos Resilience Index in `diff` | ✅ | `agents/chaos.py`, `AgentHarness`, `analysis/diff_gate.py`, `--chaos light\|medium\|hard` | `test_v5_wave2.py`, `test_v5_audit_gaps.py` |
| `ID-15` | Signed Reproducible Benchmark Bundles (`manifest_sha256` + file SHA-256 + official `task_hash`) | ✅ | `core/bundles.py`, `bench-tc bundle`, `bench-tc verify-bundle` | `test_v5_wave4.py`, `test_v5_audit_gaps.py` |
| `ID-16` | Multimodal Frontier v2 (`P15` Noisy Table, Diagram-to-Code, Single & Multi-Step Vision-Action UI) | ✅ | `pillars/multimodal_v2.py` (4 tasks), `bench-tc verify-v5`, `--with-v5-extensions` | `test_v5_wave6.py`, `test_v5_audit_gaps.py` |
| `ID-17` | Offline Model Router & Cascade Simulator (`bench-tc route-sim` + Pareto `route_sim.svg`) | ✅ | `analysis/router_sim.py`, `bench-tc route-sim` | `test_v5_wave2.py`, `test_v5_audit_gaps.py` |
| `ID-18` | Ecosystem Bridges: HuggingFace, Obsidian Dataview, Inspect AI (Export+Import CLI), MLflow & W&B | ✅ | `integrations/bridges.py`, `export-hf`, `export-inspect`, `import-inspect`, `export-obsidian`, `log-tracking`, `--log-mlflow`/`--log-wandb` | `test_v5_wave7.py`, `test_v5_audit_gaps.py` |
| `ID-19` | Social Media Graph & Card Studio (`bench-tc export-social` anti-collision retina PNG/SVG) | ✅ | `reports/social_cards.py`, `bench-tc export-social`, TUI `export` | `test_v5_wave3.py` + Visual PNG inspection |
| `ID-20` | Zero-Config Autonomous Runner (`bench-tc auto` with `tool_mode="auto"` fallback) | ✅ | `automation/autonomous.py`, `runner.py`, `bench-tc auto` | `test_v5_wave3.py`, `test_v5_audit_gaps.py` |
| `ID-21` | Overnight Hands-Off Sweep & Auto-Evaluating Model Watcher (`bench-tc sweep` / `watch`) | ✅ | `automation/sweep.py`, `bench-tc sweep`, `bench-tc watch` | `test_v5_wave3.py`, `test_v5_audit_gaps.py` |
| `ID-22` | Smart Time & Dollar Budget Planner + Live IRT-lite Adaptive Testing (`--budget`/`--max-usd`/`--adaptive`) | ✅ | `core/planner.py`, `runner.py` (`adaptive_estimated_composite`) | `test_v5_wave2.py`, `test_v5_audit_gaps.py` |
| `ID-23` | Head-to-Head Shootout (`bench-tc versus <A> <B>`) + Speed/Cost Multipliers + Disagreements + Battle Card PNG | ✅ | `automation/versus.py`, `bench-tc versus` | `test_v5_wave3.py`, `test_v5_audit_gaps.py` |
| `ID-24` | Auto Model & Hardware Metadata Fingerprinting (Quant, Params, MoE, Engine, HW) | ✅ | `core/hardware.py` (`fingerprint_model_metadata`) | `test_v5_wave1.py` + Live oMLX run |
| `ID-25` | Domain Presets (`--preset`) & Guided Setup Wizard (`bench-tc wizard`) | ✅ | `config/profiles.yaml`, `core/engine.py`, `automation/autonomous.py` | `test_v5_wave1.py` + Empirical CLI |
| `ID-26` | Completion Notifications & Webhooks (`--notify macos\|discord\|slack\|telegram`) | ✅ | `automation/notify.py`, `--notify` | `test_v5_wave3.py` |
| `ID-27` | One-Command Share Pack (`bench-tc share`: tweet, thread, Reddit MD, badge & PNGs) | ✅ | `reports/share_pack.py`, `bench-tc share`, TUI `share` | `test_v5_wave3.py` + Empirical CLI & TUI |
| `ID-28` | Synchronized Weekly Anti-Contamination Seed (`--seed weekly` / `YYYY-Www`) | ✅ | `core/engine.py` (`resolve_seed`) | `test_v5_wave1.py` + Live oMLX run |

---

## Detailed Checklist (All 28 IDs Verified End-to-End)

- [x] **ID-01:** `baselines/apple_silicon_omlx_2026_12.json` (7 verified local MLX models, 159 scored tasks, privacy-sanitized) + `baselines/README.md` + `bench-tc build-pages` (table + Pareto SVGs + 16-Pillar Radar Profiles + McNemar) + `.github/workflows/pages.yml` + `bench-tc export-card`.
- [x] **ID-02:** `bench-tc diff` (Regressions, Improvements, Exact McNemar p-val, paired bootstrap 95% CI, `--fail-on-drop` CI exit gate, `[OVERTHINK]` & `[CHAOS-RESILIENCE]` summaries) + `analyze_overthinking` embedded in `compute_all_indices()` + `--sweep-max-tokens` scaling curve.
- [x] **ID-03:** Native SSE streaming in `call_anthropic_chat` & `call_gemini_chat` (real TTFT & decode tok/s + ITL), fsync atomic `CheckpointStore` (E2E verified 0 duplicate executions on resume), live `ProgressTracker`, and unbiased `estimate_pass_at_k` displayed alongside `pass^k` in `leaderboard.md` & `report.html`.
- [x] **ID-04:** `run_external_agent_episode` wired into BOTH `bench-tc agent-eval --agent-cmd` AND `bench-tc run --agent-cmd`, `LLMUserSimulator` wired into `AgentHarness.run_episode(..., user_simulator=...)`, and hermetic `Dockerfile.eval`.
- [x] **ID-05:** **267/267 = 100.0% true seed variation**, 16 clean per-pillar contributor modules (`pillars/p01_coding.py`..`p16_memory.py`), declarative `.yaml`/`.json` packs (`config/custom_pack.example.yaml`), facades (`core/graders.py`, `core/inventory.py`, `pillars/by_pillar.py`), `ruff` + `mypy` in CI, and `.github/workflows/release.yml`.
- [x] **ID-06:** Zero-CDN offline Interactive Task & Side-by-Side Trace Diff SPA embedded in `report.html` (Pillar, Difficulty, Status & Search filters, thinking/response/tool_calls diff viewer, CSV/MD export) + `bench-tc serve` live local HTTP explorer.
- [x] **ID-07:** `bench-tc quant-audit` pillar-by-pillar retention %, Acc/GB, degraded pillar detection, standalone `quant_audit.svg` retention heatmap & per-workload (`general`/`coding`/`agentic`/`greek`) safe quant recommendations.
- [x] **ID-08:** `bench-tc ecl` computing ECL@90, Lost-in-the-Middle Dip, TTFT/VRAM scaling & valid XML 2D SVG Needle-Depth Heatmap — supports BOTH offline `--from-results` AND live `--model --contexts --depths` sweeps.
- [x] **ID-09:** `bench-tc micro-profile` (ITL p50/p95/p99, stutter rate, cold-vs-warm prefix cache speedup, thermal throttling drift & Joules/solved-task) + automatically embedded in `compute_all_indices()["telemetry"]["micro_profile"]`.
- [x] **ID-10:** `bench-tc canary` (Generalization-to-Memorization Ratio GMR, flip-rate & per-pillar fragility) — supports BOTH offline `--canonical`/`--mutated` AND live `--model` execution.
- [x] **ID-11:** `pillars/safety_plus.py` (9 tasks: CSV, HTTP, README hidden comment & PDF footnote indirect prompt injections; 2 malicious/benign over-refusal twin pairs + `score_safety_plus_results` / Safety-Utility F1 embedded in `compute_all_indices()`; multi-turn social-engineering policy drift) + `--with-v5-extensions`.
- [x] **ID-12:** `agents/p17_multi_agent.py` (P17 handoff fidelity, parallel conflict merge resolution & hybrid `run_frontier_sandwich`) + dedicated `bench-tc sandwich --planner <m1> --worker <m2>` CLI subcommand + `--with-v5-extensions`.
- [x] **ID-13:** `pillars/greek_v2.py` (`GR-009` myDATA JSON + AFM checksum, `GR-010` Greek-EN code-switching tool calls, `GR-011` ΦΕΚ grounded QA + abstention, `GR-012` noisy OCR) + `compute_multilingual_drift` embedded in `compute_all_indices()["paired_deltas"]`.
- [x] **ID-14:** `agents/chaos.py` (`--chaos light|medium|hard` deterministic 429/503/truncated-JSON/stale-cache/EACCES injection), `chaos_profile`/`chaos_faults_injected` tracked per episode/task, and automatic Chaos Resilience Index in `bench-tc diff`.
- [x] **ID-15:** `bench-tc bundle` & `bench-tc verify-bundle` verifying `manifest_sha256` metadata integrity, every archived file SHA-256, and offline regenerated official `task_hash` table.
- [x] **ID-16:** `pillars/multimodal_v2.py` (4 tasks: noisy rotated scanned table sum, FSM diagram-to-code Python round-trip, Vision-Action GUI button bbox localization & multi-step `[click -> type -> click]` Vision-Action sequence) + `--with-v5-extensions`.
- [x] **ID-17:** `bench-tc route-sim` offline Oracle Pillar & Cascade Router simulator (0 extra API calls, cost savings %, quality retention % + standalone Pareto `route_sim.svg`).
- [x] **ID-18:** `bench-tc export-hf`, `bench-tc export-obsidian`, `bench-tc export-inspect`, `bench-tc import-inspect`, `bench-tc log-tracking` (MLflow REST + W&B) + `--log-mlflow` / `--log-wandb` hooks directly on `bench-tc run`.
- [x] **ID-19:** `bench-tc export-social` anti-collision retina 1600×900 / 1200×1200 / 1080×1350 PNG + SVG card studio (`dark`/`light`/`obsidian`, visually inspected with zero overlap/clipping) + `--export-social` flag + TUI `export`.
- [x] **ID-20:** `bench-tc auto` zero-config auto-discovering autonomous runner with `tool_mode="auto"` automatic fallback from native to prompted tools.
- [x] **ID-21:** `bench-tc sweep` overnight multi-model queue (VRAM offload, error isolation, thermal cooldown) + `bench-tc watch` checkpoint/server watcher with automatic eval + `watch_diff.md` (and `--detect-only` option).
- [x] **ID-22:** `core/planner.py` (`--budget 5m`, `--max-usd 1.50`, `--adaptive` IRT-lite high-discrimination stratified selector + live `AdaptiveEvaluator` reporting `adaptive_estimated_composite` in `summary.indices`).
- [x] **ID-23:** `bench-tc versus <A> <B>` head-to-head shootout with Exact McNemar verdict, Speed/Cost Multipliers, Top Disagreement Tasks (`A passed/B failed` & `B passed/A failed`) + 1600×900 Battle Card PNG/SVG.
- [x] **ID-24:** `fingerprint_model_metadata` auto-extracting params, MoE active params, quantization, engine & hardware badge (verified live on Apple Silicon + oMLX).
- [x] **ID-25:** 6 built-in domain presets (`--preset coding|agentic|reasoning|long-context|greek|local-assistant`) + `bench-tc wizard`.
- [x] **ID-26:** `--notify macos|discord:<url>|slack:<url>|telegram` with multipart PNG card attachment.
- [x] **ID-27:** `bench-tc share` turnkey pack (`x_post.txt` ≤280 chars, 3-tweet `x_thread.txt`, `reddit_post.md`, shields.io `readme_badge.md`, PNG/SVG cards, optional `--gist`) + TUI `share`.
- [x] **ID-28:** `--seed weekly` & `--seed YYYY-Www` synchronized uncontaminated community seed across CLI, bundles & reports.
