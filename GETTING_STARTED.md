# bench-tc — Getting Started (v5.0.0)

`bench-tc` is a local-first, 100% deterministic, contamination-resistant frontier LLM & coding-agent benchmark platform for **Apple Silicon** (oMLX, Splash, Ollama, LM Studio), **Linux / NVIDIA CUDA** (vLLM, SGLang), **external CLI coding agents**, and **cloud frontier APIs** (OpenAI, Anthropic, Google Gemini, OpenRouter).

---

## 1. Install (1 Command)

```zsh
# Option A: global CLI tool install via uv (all runtime deps bundled)
uv tool install git+https://github.com/train-cell/bench-tc

# Option B: local clone
git clone https://github.com/train-cell/bench-tc.git
cd bench-tc
uv sync --python 3.11 --group dev
chmod +x bench-tc && ln -sf "$PWD/bench-tc" /opt/homebrew/bin/bench-tc
```

## 2. Fastest Ways to Start

```zsh
bench-tc                                   # open full-color interactive TUI
bench-tc wizard                            # 3-step guided setup wizard
bench-tc auto --budget 10m --seed weekly   # zero-config auto-discover + run + X/Twitter PNG cards
```

## 3. Social Media Exports & Head-to-Head Shootouts

```zsh
# Retina 1600x900 PNG + SVG cards (dark | light | obsidian; 16x9 | square | carousel)
bench-tc export-social runs/<run-id> --theme dark --aspect 16x9

# Complete turnkey share pack: tweet (<=280 chars), 3-tweet thread, Reddit MD, badge & PNG cards
bench-tc share runs/<run-id>

# Head-to-head shootout with Exact McNemar p-value + 1600x900 Battle Card PNG
bench-tc versus Qwen4-35B-A3B-oQ6e-mtp gpt-5.2 --profile quick
```

## 4. Core, Autonomous & Lab Commands

```zsh
bench-tc models --discover                 # configured + live local server models
bench-tc run --models <id> --preset coding --seed weekly --export-social
bench-tc run --models <id> --budget 15m --max-usd 1.50 --adaptive --chaos medium
bench-tc sweep --all-live --profile standard --cooldown-s 30 --notify macos
bench-tc watch --weights-dir ~/checkpoints --once
bench-tc diff runs/<base> runs/<cand> --fail-on-drop 2.0
bench-tc quant-audit --ref runs/<bf16> --candidates runs/<q6> runs/<q4>
bench-tc ecl --from-results runs/<run-id>/results.json
bench-tc micro-profile runs/<run-id>
bench-tc route-sim runs/<local>/results.json runs/<frontier>/results.json
bench-tc canary --canonical runs/<s42> --mutated runs/<s99>
bench-tc inspect runs/<run-id>
bench-tc serve --runs-dir runs --port 8765
```

## 5. Private Holdout Packs (Python OR Declarative YAML)

```zsh
# Python seeded pack
bench-tc run --models <id> --pack config/private_pack.example.py --pack-only

# Zero-Python declarative YAML pack
bench-tc run --models <id> --pack config/custom_pack.example.yaml --pack-only
```

## 6. External CLI Coding Agents & Signed Bundles

```zsh
# Benchmark any CLI coding agent (OpenCode, Claude Code, Codex CLI, Aider) on Tier B workspaces
bench-tc agent-eval --agent-cmd "my-agent --dir {workspace} --prompt-file {prompt_file}" --pillars p09

# Sign & verify tamper-evident benchmark bundles for public leaderboard PRs
bench-tc bundle runs/<run-id>
bench-tc verify-bundle runs/<run-id>/<run-id>.bench-bundle.tar.gz

# Export to HuggingFace, Inspect AI, Obsidian Vault, or MLflow/W&B
bench-tc export-hf runs/<run-id>/results.json --out model_card.md
bench-tc export-inspect runs/<run-id>/results.json --out inspect_log.json
bench-tc export-obsidian runs/<run-id>/results.json --vault-dir ~/vault
bench-tc log-tracking runs/<run-id>/results.json --mlflow-uri http://127.0.0.1:5000
```

## 7. API Keys & Secrets

Set frontier API keys in your shell (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `FRONTIER_API_KEY`). Keys are never hardcoded; unset frontier models are skipped cleanly.
