# Attribution & Third-Party Content

## Original work (this repository)

All code in this repository — the coverage parser, streaming client, capability
probe, telemetry samplers, VRAM-offload manager, the 18 deterministic graders,
the macOS sandbox executor, the agent harness, the MCP bridge, the simulated
environments, the scoring/index/reporting layer, the CLI and the test suite — is
original work written for Train Cell Benchmark Suit (implementing the AFMBS / TCBS v3.0.0 Absolute Frontier Model Benchmark System methodology).

All 262 benchmark tasks are **original and contamination-resistant**: they are
hand-authored or procedurally generated from a seed, never copied from public
benchmark items, per the project's prime directives. Every task ships a 100%
passing oracle and at least one failing negative control.

The 8 Greek supplement families (`GR-001`..`GR-008`) are AFMBS-original test
families (Greek document extraction, code review, grounded QA with abstention,
EN→EL translation, Greek reasoning MC, long-document grounding, Greek strict
instruction following, Greek tool-calling/schema).

## Third-party content: `benchmarks_source.md`

`benchmarks_source.md` is **not** original work. It is a snapshot mirror of the
public BenchLM benchmark directory (https://benchlm.ai/benchmarks), saved on
2026-12-11, used here as the *normative coverage reference* that AFMBS maps its
tasks against. It contains 865 BenchLM rows plus the 8 AFMBS-original Greek
supplement rows that replaced the source's Korean section.

BenchLM content is the property of its respective publishers/compilers. Before
publishing this repository publicly, resolve the status of `benchmarks_source.md`
by one of:

1. **Exclude it** from the public repo and ship a pointer/instructions to
   regenerate a local catalogue snapshot (recommended default), or
2. **Include it with attribution** after confirming BenchLM's terms of use allow
   redistribution, or
3. **Replace the BenchLM rows** with an AFMBS-original capability taxonomy and
   keep only the Greek supplement.

The coverage artifacts (`COVERAGE.md`, `coverage.json`, `TASK_INVENTORY.md`,
`task_inventory.json`) are generated from `benchmarks_source.md` and are
gitignored; regenerate them with `tcbs_cli.py coverage`.

## No vendored upstream benchmark code

Unlike some local evaluation suites, AFMBS does **not** vendor upstream benchmark
implementations (EvalPlus, IFEval, BFCL, etc.). The graders are independent,
deterministic implementations written for this project, so there are no upstream
license obligations beyond the catalogue note above.

## Local configuration / secrets

The harness reads the local oMLX API key in-memory from `~/.omlx/settings.json`
at runtime. No API key, token, or password is hardcoded or stored in this
repository. Host-specific default paths (output directories, the sandbox `PATH`)
are configurable via CLI flags and should be parameterized further before a
public release.