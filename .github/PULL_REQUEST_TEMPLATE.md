## What & Why

<!-- Describe your change and link any related issue or discussion (e.g., Closes #12). -->

## Verification Checklist

- [ ] `uv run python tcbs_cli.py verify --seed 42` passes (100% oracles, 0% negative controls)
- [ ] `uv run pytest -v tests/test_tcbs.py` passes
- [ ] `uv run python tcbs_cli.py coverage` reports `0 unmapped` (if tasks or coverage changed)
- [ ] Seed determinism verified (`seed=42` identical across runs, `seed=99` regenerates variants) for new procedural tasks
- [ ] No hardcoded API keys, secrets, or personal paths in the diff
- [ ] Documentation (`README.md` / `GETTING_STARTED.md`) updated if CLI or config changed
