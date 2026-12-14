# `bench-tc` — Ideas & Roadmap To-Do List (`v5.0.0` — 28/28 COMPLETED)

> **Status:** **28 / 28 IDs (`ID-01` .. `ID-28`) IMPLEMENTED & TDD-VERIFIED** in `bench-tc v5.0.0`.
> Verified across `tests/test_bench_tc.py` + `tests/test_v5_wave1.py` .. `tests/test_v5_wave7.py` (**47 tests**), `bench-tc coverage`, `bench-tc selftest`, `bench-tc verify` (267/267 × multiple seeds + `--seed weekly`), `bench-tc regen` (**267/267 = 100.0% true seed variation**), `bench-tc verify-v5`, `ruff check`, `mypy`, and isolated fresh wheel install outside the repo.

---

## Summary Matrix (`28 / 28 Done`)

| ID | Ιδέα | Status | Key Module / Command | Verification Test |
| --- | --- | :---: | --- | --- |
| `ID-01` | Public Baseline Leaderboard, GitHub Pages & Model Cards | ✅ | `baselines/`, `pages_builder.py`, `.github/workflows/pages.yml`, `bench-tc build-pages` | `test_v5_wave5.py` |
| `ID-02` | `bench-tc diff` Regression Gate & Overthinking Analytics | ✅ | `analysis/diff_gate.py`, `bench-tc diff` | `test_v5_wave2.py` |
| `ID-03` | True SSE Streaming (Anthropic/Gemini) + Atomic Resume + Progress + Unbiased `pass@k` | ✅ | `core/providers.py`, `core/stats.py`, `runner.py` (`CheckpointStore`, `ProgressTracker`) | `test_v5_wave1.py` |
| `ID-04` | External Coding Agent Benchmarking (`--agent-cmd`), LLM User Sim & `Dockerfile.eval` | ✅ | `agents/external_agent.py`, `Dockerfile.eval`, `bench-tc agent-eval` | `test_v5_wave6.py` |
| `ID-05` | 100% Seed Variation + Modular Facades + Declarative YAML Packs + `ruff`/`mypy` + Release CI | ✅ | `core/packs.py`, `core/graders.py`, `core/inventory.py`, `pillars/by_pillar.py`, `.github/workflows/release.yml` | `test_v5_wave1.py`, `test_v5_wave7.py` |
| `ID-06` | Interactive Trace-Diff Offline SPA Report & `bench-tc serve` | ✅ | `reports/interactive_spa.py`, `reports/server.py`, `bench-tc serve` | `test_v5_wave5.py` |
| `ID-07` | Quantization & KV-Cache Degradation Profiler (`bench-tc quant-audit`) | ✅ | `analysis/quant_audit.py`, `bench-tc quant-audit` | `test_v5_wave4.py` |
| `ID-08` | Effective Context Length (ECL@90) & 2D Needle-Depth Heatmap SVG (`bench-tc ecl`) | ✅ | `analysis/ecl.py`, `bench-tc ecl` | `test_v5_wave4.py` |
| `ID-09` | Engine Micro-Profiler: ITL p99 Jitter, Prefix Cache Speedup, Thermal Drift & J/Task | ✅ | `analysis/micro_profiler.py`, `core/engine.py`, `bench-tc micro-profile` | `test_v5_wave4.py` |
| `ID-10` | Isomorphic Perturbation & Memorization Detector (`bench-tc canary` / GMR) | ✅ | `analysis/canary.py`, `bench-tc canary` | `test_v5_wave4.py` |
| `ID-11` | Multi-Turn Adversarial Safety, Indirect Prompt Injection & Over-Refusal F1 | ✅ | `pillars/safety_plus.py`, `bench-tc verify-v5` | `test_v5_wave6.py` |
| `ID-12` | Multi-Agent Orchestration & "Frontier Sandwich" Pillar (`P17`) | ✅ | `agents/p17_multi_agent.py`, `bench-tc verify-v5` | `test_v5_wave6.py` |
| `ID-13` | Greek & Low-Resource Production Fidelity v2 (`GR-009`..`GR-012`) & Drift Report | ✅ | `pillars/greek_v2.py`, `bench-tc verify-v5` | `test_v5_wave6.py` |
| `ID-14` | Deterministic Tool-Use Chaos & Fault Injection Suite (`--chaos`) | ✅ | `agents/chaos.py`, `AgentHarness`, `--chaos light\|medium\|hard` | `test_v5_wave2.py` |
| `ID-15` | Signed Reproducible Benchmark Bundles (`bench-tc bundle` / `verify-bundle`) | ✅ | `core/bundles.py`, `bench-tc bundle`, `bench-tc verify-bundle` | `test_v5_wave4.py` |
| `ID-16` | Multimodal Frontier v2 (`P15` Noisy Table, Diagram-to-Code, Vision-Action UI) | ✅ | `pillars/multimodal_v2.py`, `bench-tc verify-v5` | `test_v5_wave6.py` |
| `ID-17` | Offline Model Router & Cascade Simulator (`bench-tc route-sim`) | ✅ | `analysis/router_sim.py`, `bench-tc route-sim` | `test_v5_wave2.py` |
| `ID-18` | Ecosystem Bridges: HuggingFace, Obsidian Dataview, Inspect AI, MLflow & W&B | ✅ | `integrations/bridges.py`, `export-hf`, `export-inspect`, `export-obsidian`, `log-tracking` | `test_v5_wave7.py` |
| `ID-19` | Social Media Graph & Card Studio (`bench-tc export-social` PNG/SVG) | ✅ | `reports/social_cards.py`, `bench-tc export-social`, TUI `export` | `test_v5_wave3.py` |
| `ID-20` | Zero-Config Autonomous Runner (`bench-tc auto`) | ✅ | `automation/autonomous.py`, `bench-tc auto` | `test_v5_wave3.py` |
| `ID-21` | Overnight Hands-Off Sweep & Model Watcher (`bench-tc sweep` / `watch`) | ✅ | `automation/sweep.py`, `bench-tc sweep`, `bench-tc watch` | `test_v5_wave3.py` |
| `ID-22` | Smart Time & Dollar Budget Planner + IRT-lite Adaptive Testing (`--budget`/`--max-usd`/`--adaptive`) | ✅ | `core/planner.py`, `runner.py` | `test_v5_wave2.py` |
| `ID-23` | Head-to-Head Shootout (`bench-tc versus <A> <B>`) + Battle Card PNG | ✅ | `automation/versus.py`, `bench-tc versus` | `test_v5_wave3.py` |
| `ID-24` | Auto Model & Hardware Metadata Fingerprinting (Quant, Params, MoE, Engine, HW) | ✅ | `core/hardware.py` (`fingerprint_model_metadata`) | `test_v5_wave1.py` |
| `ID-25` | Domain Presets (`--preset`) & Guided Setup Wizard (`bench-tc wizard`) | ✅ | `config/profiles.yaml`, `core/engine.py`, `automation/autonomous.py` | `test_v5_wave1.py` |
| `ID-26` | Completion Notifications & Webhooks (`--notify macos\|discord\|slack\|telegram`) | ✅ | `automation/notify.py`, `--notify` | `test_v5_wave3.py` |
| `ID-27` | One-Command Share Pack (`bench-tc share`: tweet, thread, Reddit MD, badge & PNGs) | ✅ | `reports/share_pack.py`, `bench-tc share`, TUI `share` | `test_v5_wave3.py` |
| `ID-28` | Synchronized Weekly Anti-Contamination Seed (`--seed weekly` / `YYYY-Www`) | ✅ | `core/engine.py` (`resolve_seed`) | `test_v5_wave1.py` |

---

## Detailed Checklist (All Completed)

- [x] **ID-01:** `baselines/apple_silicon_omlx_2026_12.json` (7 verified local MLX models, 159 scored tasks, privacy-sanitized) + `baselines/README.md` + `bench-tc build-pages` + `.github/workflows/pages.yml` + `bench-tc export-card`.
- [x] **ID-02:** `bench-tc diff` (Regressions, Improvements, Exact McNemar p-val, paired bootstrap 95% CI, `--fail-on-drop` CI exit gate) + `analyze_overthinking` (wasted thinking tokens, ratio, accuracy per 1K thinking tokens, buckets).
- [x] **ID-03:** Native SSE streaming in `call_anthropic_chat` & `call_gemini_chat` (real TTFT & decode tok/s + ITL), fsync atomic `CheckpointStore`, live `ProgressTracker`, and unbiased `estimate_pass_at_k`.
- [x] **ID-04:** `run_external_agent_episode` (`bench-tc agent-eval --agent-cmd`), `LLMUserSimulator`, and hermetic `Dockerfile.eval`.
- [x] **ID-05:** **267/267 = 100.0% true seed variation** (closed last 4 collisions), declarative `.yaml`/`.json` packs (`config/custom_pack.example.yaml`), modular facades (`core/graders.py`, `core/inventory.py`, `pillars/by_pillar.py`), `ruff` + `mypy` in CI, and `.github/workflows/release.yml` (wheel + sdist + GitHub Release + PyPI Trusted Publishing).
- [x] **ID-06:** Zero-CDN offline Interactive Task & Side-by-Side Trace Diff SPA embedded in `report.html` (filters, diff viewer, CSV/MD export) + `bench-tc serve` local HTTP explorer.
- [x] **ID-07:** `bench-tc quant-audit` pillar-by-pillar retention %, Acc/GB, degraded pillar detection & safe quant recommendation.
- [x] **ID-08:** `bench-tc ecl` computing ECL@90, Lost-in-the-Middle Dip, TTFT/VRAM scaling & valid XML 2D SVG Needle-Depth Heatmap.
- [x] **ID-09:** `bench-tc micro-profile` (ITL p50/p95/p99, stutter rate, cold-vs-warm prefix cache speedup, thermal throttling drift & Joules/solved-task).
- [x] **ID-10:** `bench-tc canary` (Generalization-to-Memorization Ratio GMR, flip-rate & per-pillar fragility).
- [x] **ID-11:** `pillars/safety_plus.py` (CSV & HTTP indirect prompt injections, malicious/benign over-refusal twins + Safety-Utility F1, multi-turn social-engineering policy drift).
- [x] **ID-12:** `agents/p17_multi_agent.py` (P17 handoff fidelity, parallel conflict merge resolution & hybrid `run_frontier_sandwich` planner+worker orchestrator).
- [x] **ID-13:** `pillars/greek_v2.py` (`GR-009` myDATA JSON + AFM checksum, `GR-010` Greek-EN code-switching tool calls, `GR-011` ΦΕΚ grounded QA + abstention, `GR-012` noisy OCR + `compute_multilingual_drift`).
- [x] **ID-14:** `agents/chaos.py` (`--chaos light|medium|hard` deterministic 429/503/truncated-JSON/stale-cache/EACCES injection + `compute_chaos_resilience_index`).
- [x] **ID-15:** `bench-tc bundle` & `bench-tc verify-bundle` (SHA-256 manifest + offline official `task_hash` tamper detection).
- [x] **ID-16:** `pillars/multimodal_v2.py` (noisy rotated scanned table sum, FSM diagram-to-code Python round-trip & Vision-Action GUI button bbox localization).
- [x] **ID-17:** `bench-tc route-sim` offline Oracle Pillar & Cascade Router simulator (0 extra API calls, cost savings % & quality retention %).
- [x] **ID-18:** `bench-tc export-hf`, `bench-tc export-obsidian`, `bench-tc export-inspect` (+ bidirectional import), and `bench-tc log-tracking` (MLflow REST + W&B).
- [x] **ID-19:** `bench-tc export-social` retina 1600×900 / 1200×1200 / 1080×1350 PNG + SVG card studio (`dark`/`light`/`obsidian`) + `--export-social` flag + TUI `export`.
- [x] **ID-20:** `bench-tc auto` zero-config auto-discovering autonomous runner.
- [x] **ID-21:** `bench-tc sweep` overnight multi-model queue (VRAM offload, error isolation, thermal cooldown) + `bench-tc watch` checkpoint/server watcher.
- [x] **ID-22:** `core/planner.py` (`--budget 5m`, `--max-usd 1.50`, `--adaptive` IRT-lite + high-discrimination stratified selector).
- [x] **ID-23:** `bench-tc versus <A> <B>` head-to-head shootout with Exact McNemar verdict + 1600×900 Battle Card PNG/SVG.
- [x] **ID-24:** `fingerprint_model_metadata` auto-extracting params, MoE active params, quantization, engine & hardware badge.
- [x] **ID-25:** 6 built-in domain presets (`--preset coding|agentic|reasoning|long-context|greek|local-assistant`) + `bench-tc wizard`.
- [x] **ID-26:** `--notify macos|discord:<url>|slack:<url>|telegram` with multipart PNG card attachment.
- [x] **ID-27:** `bench-tc share` turnkey pack (`x_post.txt` ≤280 chars, 3-tweet `x_thread.txt`, `reddit_post.md`, shields.io `readme_badge.md`, PNG/SVG cards, optional `--gist`) + TUI `share`.
- [x] **ID-28:** `--seed weekly` & `--seed YYYY-Www` synchronized uncontaminated community seed across CLI & reports.
