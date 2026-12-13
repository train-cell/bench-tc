# bench-tc — Getting Started

`bench-tc` is the one-word entry point to the **bench-tc** frontier LLM benchmark suite:
a local, reproducible, contamination-resistant benchmark harness for LLMs. It runs the full
16-pillar / 267-task suite against any local (oMLX / Splash) **or** frontier (remote
OpenAI-compatible) model, scores it deterministically, and shows everything in a colorful
terminal UI.

---

## 1. Install

```zsh
git clone <repo> bench-tc
cd bench-tc
uv sync --python 3.11 --extra full          # creates .venv with all deps

# One-word launcher on your PATH:
chmod +x bench-tc && ln -sf "$PWD/bench-tc" /opt/homebrew/bin/bench-tc
# (or ~/.local/bin, /usr/local/bin — anywhere on your PATH)
```

Now `bench-tc` works from any directory.

## 2. Open the UI

```zsh
bench-tc
```

You get the BENCH-TC hero panel (sea-blue gradient), then a `bench-tc ❯` prompt. Type `help`
for the full command list, `quit` to exit. Inside the UI:

| Command   | What it does |
|-----------|--------------|
| `run`     | Run the benchmark for a model/profile/samples; live scoring (5 indices, per-pillar + 95% CIs, telemetry, failures). Writes `runs/<id>/{leaderboard.md,report.html,ui_result.md}`. |
| `judge`   | Preference judge eval (EQ-Bench / Design Arena / GDPval) with a fixed local judge; preference score + intra-judge reliability. |
| `calibrate` | Difficulty calibration: per-task pass rate vs the 20–70% frontier window. |
| `trend`   | Leaderboard history: per-model index time series + sparklines. |
| `graph`   | Per-model performance graph: colored index bars + `runs/graph.html`. |
| `models`  | List all configured local + frontier models with their backend and endpoint. |
| `docs`    | Browse every benchmark Markdown document. |
| `vault save` / `vault find` | Save latest results into the Vault / search Vault notes. |
| `help` / `clear` / `quit` | Help / redraw / exit. |

## 3. Run from the command line (no UI)

```zsh
bench-tc verify                 # verify all 267 tasks (oracles 100%, negative controls 0%) + 873 coverage
bench-tc list                   # list the task inventory
bench-tc coverage               # regenerate COVERAGE.md / coverage.json / task_inventory.json
bench-tc run --models all --profile standard --samples 3 --resume bench-tc-v3-std
bench-tc calibrate --model Inkling-2-Mini-pi-adapted-MLX-4-8bit --profile quick
bench-tc trend --runs-dir runs
bench-tc graph --runs-dir runs
bench-tc models                 # list all configured models (local + frontier)
bench-tc judge-run --models all --judge-model DaisyRose-27B-MLX-6bit
bench-tc ab-compare --model-a <A> --model-b <B>   # Engine A/B (oMLX vs Splash)
```

## 4. Models: local + frontier

`config/models.yaml` is the single source of truth:

- **Backends** — `omlx` (`:8000`), `splash` (`:8001`), and frontier backends
  (`frontier_openai`, `frontier_custom`, or any you add). Each backend has a `base_url` and
  optionally an `api_key_env`.
- **Models** — each model lists its `backend`. Local models run on oMLX/Splash; frontier models
  point at a remote OpenAI-compatible endpoint.

API keys are **never** hardcoded — they are read from the environment variable named by the
backend's `api_key_env`:

```zsh
export OPENAI_API_KEY=***        # for frontier_openai models
export FRONTIER_API_KEY=***     # for frontier_custom
# oMLX key comes from OMLX_API_KEY or ~/.omlx/settings.json automatically
```

Add a frontier model by appending to `config/models.yaml`:

```yaml
  - id: "my-frontier-model"
    backend: "frontier_openai"
    native_context: 200000
    recommended_temperature: 0.2
```

Then `bench-tc models` shows it and `bench-tc run --models all` includes it.

## 5. Vault integration

Results can be saved into and searched from your Obsidian Vault:

```zsh
export BENCH_TC_VAULT_DIR=~/AI-Lab/vault    # or pass --vault-dir (TCBS_VAULT_DIR also supported)
bench-tc                                    # then: vault save / vault find <query>
```

Notes land in `<vault>/benchmarks/bench-tc/<run>.md`.

## 6. Profiles

| Profile  | Tasks | Purpose |
|----------|------:|---------|
| `quick`  | ~57   | Fast smoke / regression |
| `standard` | 267 | Full 16-pillar frontier evaluation (default) |
| `full`   | 801   | standard × 3 seeds for tight bootstrap 95% CIs |

## 7. Methodology (short)

- 16 pillars, 3 tiers (A intelligence / B agentic / C multimodal), 267 deterministic tasks.
- 100% deterministic grading: unit tests, SymPy/Fraction, AST/JSON-schema, state hashes,
  programmatic IFEval, CER/WER, IoU, SSIM. Optional `--judge` is reported separately.
- 873-entry coverage matrix over `benchmarks_source.md` (0 unmapped): every benchmark is
  PROXIED / GATED / NOT_LOCALLY_REPRODUCIBLE with a reason and proxy.
- Full SSE telemetry: TTFT, prefill/decode tok/s, peak VRAM, prefix-cache hit rate, energy,
  thinking-truncation rate, per-pillar p50/p90/p99.
- Indices: Intelligence (P1–P8), Agentic (P9–P14+P16), Coding, Multimodal, Composite
  (45/40/15, renormalized for N/A). Bootstrap 95% CIs.

## 8. Troubleshooting

- `bench-tc: command not found` → re-run the `ln -sf` install line, or use the full path to
  `.venv/bin/python tcbs_cli.py`.
- A frontier model errors → its `api_key_env` is unset; `export` the key (see §4).
- No color → the terminal is piped or `NO_COLOR=1`; run interactively.
- Vault features say "unset" → set `BENCH_TC_VAULT_DIR` or pass `--vault-dir`.