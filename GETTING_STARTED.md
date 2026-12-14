# bench-tc — Getting Started (v4.0.0)

`bench-tc` is a local-first, 100% deterministic, contamination-resistant frontier LLM benchmark suite. It evaluates **local servers** (oMLX, Splash, Ollama, LM Studio, vLLM on macOS Apple Silicon or Linux/CUDA) and **remote frontier APIs** (OpenAI, Anthropic, Google Gemini, OpenRouter) across **16 pillars and 267 original tasks**.

---

## 1. Install

```zsh
# Option A: 1-command global CLI install
uv tool install git+https://github.com/train-cell/bench-tc

# Option B: local clone
git clone https://github.com/train-cell/bench-tc.git
cd bench-tc
uv sync --python 3.11 --extra full --group dev
chmod +x bench-tc && ln -sf "$PWD/bench-tc" /opt/homebrew/bin/bench-tc
```

## 2. Open the Interactive UI

```zsh
bench-tc
```

Running `bench-tc` with no arguments opens the sea-blue TUI and auto-discovers live models on your local inference server. Inside the UI:

| Command | What it does |
| --- | --- |
| `run` | Pick a live-discovered or configured model, profile (`quick`/`ceiling`/`standard`/`full`), and samples; live scoring + writes `runs/<id>/{leaderboard.md,report.html,ui_result.md}`. |
| `inspect` | Inspect failed tasks, thinking, tool trajectories & grader diffs from the latest run. |
| `judge` | Optional preference judge eval (EQ-Bench / Design Arena / GDPval) reported separately from deterministic indices. |
| `calibrate` | Difficulty calibration + cross-model item discrimination (`U−L`, point-biserial `r`). |
| `trend` | Leaderboard history: per-model index time series + ASCII sparklines. |
| `graph` | Per-model performance graph: colored index bars + `runs/graph.html`. |
| `models` | List configured local/frontier models + live-discovered server models. |
| `docs` | Browse every benchmark Markdown document. |
| `vault save` / `vault find` | Save latest results into your Obsidian Vault / search Vault notes. |
| `help` / `clear` / `quit` | Help / redraw / exit. |

## 3. Command-Line Usage

```zsh
bench-tc models --discover                 # show configured + live local models
bench-tc verify                            # verify all 267 tasks (oracles 100%, neg 0%) + MIT taxonomy
bench-tc regen --seed 99                   # verify true procedural seed variation
bench-tc run --models <id> --profile ceiling
bench-tc run --models <id> --tool-mode prompted   # fallback for models without native tool templates
bench-tc run --models <id> --pack ~/private_evals/holdout.py
bench-tc inspect                           # group failures by failure_reason + pillar
bench-tc inspect runs/<id> --task <tid>    # full prompt/thinking/tool/grader drilldown
bench-tc calibrate --from-results runs/<id>/results.json
bench-tc report --results runs/<id>/results.json  # leaderboard.md + Pareto & McNemar HTML report
bench-tc trend --runs-dir runs
bench-tc graph --runs-dir runs
bench-tc ab-compare --model-a <A> --model-b <B>
```

## 4. Models: Local + Multi-Provider Frontier

`config/models.yaml` ships presets for `omlx`, `splash`, `ollama`, `lmstudio`, `vllm`, `frontier_openai` (`protocol: openai`), `frontier_anthropic` (`protocol: anthropic`), `frontier_gemini` (`protocol: gemini`), `frontier_openrouter`, and `frontier_custom`.

```zsh
export OPENAI_API_KEY=...        # gpt-5.2
export ANTHROPIC_API_KEY=...     # claude-sonnet-4-5
export GEMINI_API_KEY=...        # gemini-2.5-pro
export OPENROUTER_API_KEY=...    # OpenRouter models
export FRONTIER_API_KEY=...      # custom OpenAI-compatible server
```

API keys are **never** hardcoded. Local backends default to `concurrency: 1` (clean VRAM/TTFT); cloud frontier backends default to `concurrency: 6` with automatic 429 exponential backoff.

## 5. Private Holdout Packs (Zero Contamination)

Keep sealed evaluation tasks outside git and run them with the full `bench-tc` harness:

```zsh
cp config/private_pack.example.py ~/private_holdout.py
bench-tc run --models <id> --pack ~/private_holdout.py --pack-only
```

## 6. Vault Integration

```zsh
export BENCH_TC_VAULT_DIR=~/vault           # or pass --vault-dir (legacy TCBS_VAULT_DIR supported)
bench-tc                                    # then: vault save / vault find <query>
```

Notes land in `<vault>/benchmarks/bench-tc/<run>.md`.

## 7. Troubleshooting

- `bench-tc: command not found` → reinstall via `uv tool install .` or symlink `./bench-tc` onto your `PATH`.
- A model skips Tier B (`skipped_no_tools`) → check `[PROBE-DIAG]` output or retry with `--tool-mode prompted`.
- Frontier model skipped → its `api_key_env` is unset; `export` the key (see §4).
- No color → stdout is piped or `NO_COLOR=1`; run interactively.
