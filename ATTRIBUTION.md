# Attribution & Open-Source Provenance

## 100% Original MIT Work

All code, configurations, taxonomy definitions, and benchmark tasks in this repository are **100% original work** written for **bench-tc** (`v4.0.0`) and released under the [MIT License](LICENSE):

- **Core harness (`src/bench_tc/`):** multi-provider streaming client (OpenAI-compatible, native Anthropic Messages, native Google Gemini), 429 exponential-backoff retry, live local model discovery, macOS Seatbelt + Docker sandbox, cross-platform macOS Apple Silicon + Linux/CUDA hardware & VRAM telemetry, 18 deterministic graders, ReAct agent harness, stdio JSON-RPC MCP bridge, paired McNemar significance + item discrimination stats, Pareto SVG reports, failure inspector (`bench-tc inspect`), CLI, and interactive TUI.
- **267 Original Contamination-Resistant Tasks:** hand-authored or procedurally parameterized from a seed — never copied from public benchmark datasets. Every task ships a 100% passing oracle and at least one failing negative control verified continuously in CI across multiple seeds.
- **Capability Taxonomy (`config/taxonomy.yaml`):** original MIT capability taxonomy mapping all 16 pillars, 11 domains, and 8 Greek technical families (`GR-001`..`GR-008`) to `bench-tc` task IDs. Users who wish to audit against an external markdown benchmark directory can optionally pass `bench-tc coverage --source /path/to/external_catalog.md`.

## No Vendored Upstream Code & Zero Hardcoded Secrets

- `bench-tc` does **not** vendor third-party benchmark implementations or copyrighted datasets.
- Remote frontier API keys are read strictly from environment variables declared via `api_key_env` in `config/models.yaml` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `FRONTIER_API_KEY`). Local oMLX auth is read in-memory from `OMLX_API_KEY` or `~/.omlx/settings.json`. No key, token, or personal path is ever stored in this repository.
