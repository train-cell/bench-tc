# `bench-tc` Verified Baselines

This directory stores verified, privacy-sanitized reference evaluation runs used to build the public GitHub Pages leaderboard (`.github/workflows/pages.yml` -> `bench-tc build-pages`).

## Included Runs

- **`apple_silicon_omlx_2026_12.json`** — 7 local Apple Silicon (128GB unified memory) MLX models evaluated sequentially on oMLX (`seed=42`, 159 scored tasks across Intelligence, Agentic, Coding & Multimodal pillars).

## Submitting a Community Baseline

1. Run `bench-tc run --models <id> --seed weekly` (or `bench-tc auto`).
2. Create a tamper-evident bundle: `bench-tc bundle runs/<run-id>`.
3. Verify offline integrity: `bench-tc verify-bundle runs/<run-id>/<run-id>.bench-bundle.tar.gz`.
4. Open a PR adding your sanitized `results.json` under `baselines/`!
