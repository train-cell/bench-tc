## What & Why

<!-- Describe your change and link any related issue or discussion (e.g., Closes #12). -->

## Verification Checklist

- [ ] `uv run bench-tc verify --seed 42 && uv run bench-tc verify --seed 99` pass (100% oracles, 0% negative controls)
- [ ] `uv run pytest -v tests/test_bench_tc.py` passes
- [ ] `uv run bench-tc coverage` reports `0 unmapped` (if tasks or `config/taxonomy.yaml` changed)
- [ ] True content-only seed determinism verified (`bench-tc regen --seed 99 --baseline-seed 42`) for new procedural tasks
- [ ] No hardcoded API keys, secrets, or personal paths in the diff
- [ ] Documentation (`README.md` / `GETTING_STARTED.md`) updated if CLI or config changed
