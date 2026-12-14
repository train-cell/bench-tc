# Contributing to bench-tc

Thank you for your interest in contributing to **bench-tc**! Whether you are adding new deterministic benchmark tasks, improving graders, expanding model/backend configs, fixing bugs, or sharpening documentation, your help is welcome.

## Core Principles

- **100% deterministic main indices:** Every task scored in the main Intelligence, Agentic, Coding, and Multimodal indices must have a deterministic grader (unit tests, SymPy/Fraction equivalence, AST/JSON-schema checks, DB state hashes, programmatic constraints, IoU/SSIM, etc.). Preference judging (`--judge`) is strictly separate.
- **Contamination resistance:** Parameterize procedural tasks by `seed` so `seed=42` is byte-identical across runs while `seed=99` regenerates distinct problem instances.
- **Self-verified oracles & negative controls:** Every task must pass its oracle (`100%`) and fail its negative control (`0%`) under `bench-tc verify`.
- **Safe & local-first:** Never commit API keys, personal Vault data, or real offensive exploits. Security tasks under `P13` must remain strictly synthetic and local.

## Development Setup

Requires Python **3.11+** and [`uv`](https://docs.astral.sh/uv/) (or standard `venv` + `pip`).

```zsh
git clone https://github.com/train-cell/bench-tc.git
cd bench-tc
uv sync --python 3.11 --extra full
```

## Verification Before Opening a PR

Run the full verification suite and make sure everything passes cleanly:

```zsh
# 1. Regenerate & validate the 873-entry coverage matrix
uv run python tcbs_cli.py coverage

# 2. Verify all 267+ task oracles and negative controls
uv run python tcbs_cli.py verify --seed 42

# 3. Run the master pytest acceptance suite
uv run pytest -v tests/test_tcbs.py
```

## How to Contribute

1. **Report bugs or propose tasks:** Open an issue using the templates in [Issues](https://github.com/train-cell/bench-tc/issues) or start a conversation in [Discussions](https://github.com/train-cell/bench-tc/discussions).
2. **Fork & branch:** Create a descriptive branch from `main` (e.g., `feat/p02-new-task` or `fix/sse-timeout`).
3. **Keep changes focused:** Add regression tests in `tests/test_tcbs.py` for new graders, CLI commands, or parameterized tasks.
4. **Open a Pull Request:** Fill out the PR checklist and link any related issue or discussion.

### Adding a New Benchmark Task

When proposing or implementing a new task:
- Specify its pillar (`P01`–`P16`) and tier (`Tier A` / `Tier B` / `Tier C`).
- Include both a verified **oracle** and a **negative control**.
- Parameterize problem generation by `seed` so the task stays contamination-resistant.
- Update `benchmarks_source.md` / coverage mapping if it proxies a catalog benchmark, and verify `0 unmapped` via `bench-tc coverage`.
