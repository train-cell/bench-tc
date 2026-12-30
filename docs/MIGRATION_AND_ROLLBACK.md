# Migration & Rollback Guide (v5.0.0 → v6.0.0 / Protocol v2.0.0)

## 1. Non-Destructive Handling of Legacy Runs (`v2..v5`)
- **Zero retroactive overwrites:** `bench-tc v6.0.0` never mutates existing `runs/*/results.json` files on disk.
- **Read-only compatibility:** Legacy runs load transparently through `normalize_legacy_run()`, attaching `schema_version="1.0-legacy"` and explicit protocol warnings.
- **Strict leaderboard isolation:** `bench-tc build-pages` and `bench-tc serve` automatically place pre-Protocol-2.0.0 runs under **Legacy Protocol Archive** so historical scores are never mixed into new Protocol v2.0.0 rankings.
- **Cross-protocol comparisons:** Comparing a legacy `v5.0.0` run against a `Protocol 2.0.0` run returns `verdict_code = "incompatible"` with `winner = None` rather than producing a misleading delta.

## 2. Regrading Historical Private Runs Without Re-Running Models
To evaluate historical runs under the upgraded `json_exact` grader while keeping originals bit-for-bit untouched:
```zsh
bench-tc regrade runs/<old-run-id>/results.json --out-dir runs/<old-run-id>-regraded
```
This writes a separate derivative `regraded_results.json` preserving original provenance, `content_correct`, and `format_compliant` breakdowns.

## 3. Breaking CLI Default Changes to Note
| Setting | Old Default (v5.0.0) | New Default (v6.0.0) | How to Opt Back In |
| --- | --- | --- | --- |
| `bench-tc auto` cloud discovery | Auto-selected cloud API keys if set | **Local-only** (0 cloud calls) | Pass `--allow-cloud` explicitly |
| Model offload mode | Unload/restart heuristics | **`--offload-mode shared`** (safe) | Pass `--offload-mode exclusive` only on dedicated hosts |
| `bench-tc serve` host bind | Any host | **Loopback only** (`127.0.0.1` / `localhost`) | Pass `allow_remote=True` in trusted LAN only |
| `--resume` safety | Loose checkpoint match | **Strict manifest verification** (seed, revision, template, budgets) | Start a new `--run-dir` if parameters changed |
| Public bundle (`--public`) | Included all run files | **Strict allowlist** (excludes `traces.jsonl` & raw artifacts) | Omit `--public` for local full archival backup |

## 4. Rollback Procedure
Because `v6.0.0` does not alter existing run directories or the 267 standard task IDs:
1. Check out the previous release tag or commit (`git checkout v5.0.0` or commit `51edfef`), OR install the prior wheel in an isolated virtual environment (`uv venv && uv pip install bench-tc==5.0.0`).
2. Existing `runs/` directories remain completely readable by `v5.0.0`.
3. Any new `v6` runs written under `runs/<new-run-id>/` are self-contained and can simply be archived or ignored by `v5.0.0`.
