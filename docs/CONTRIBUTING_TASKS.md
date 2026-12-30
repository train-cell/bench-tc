# Contributing Tasks to `bench-tc` (Οδηγός Συνεισφοράς Tasks)

> **EN:** Practical guide for authoring deterministic, contamination-resistant, high-signal tasks and opt-in packs.
> **EL:** Πρακτικός οδηγός για συγγραφή νέων ντετερμινιστικών tasks με μηδενικά false-rejects, near-boundary negative controls και σαφή calibration gate.

---

## 1. Core Quality Rules (Βασικοί Κανόνες Ποιότητας)

Every new task MUST satisfy all 7 requirements before review:

1. **Parametric seeding (`seed`):** Never hardcode a single static example. Changing `seed` (e.g., `42` -> `99`) must change substantive data and the expected outcome — verified via `task.task_hash()`.
2. **Deterministic grader:** Prefer `json_exact`, `jsonschema`, `unit_tests`, `numeric`, `math_sympy`, `bbox_iou`, `cer_wer`, `state_hash`, or `design2code` (real browser DOM + SSIM). Never use string-whitespace `exact` for JSON payloads.
3. **Positive oracle (`oracle`):** Must pass with `score == 1.0`.
4. **Alternative valid solution (`alt_valid_responses`):** At least one genuinely different valid answer (e.g., reordered JSON keys with markdown fences, or an alternative Python algorithm passing the same behavioral tests) MUST also pass — preventing grader false-rejects.
5. **Near-boundary negative control (`negative_controls`):** At least one realistic *almost-right* failure (e.g., stale revision value, wrong VAT rate, off-by-one boundary, hallucinated missing field, or leaked PII) MUST fail — preventing grader false-accepts.
6. **No mechanical clones:** Each task must test a distinct goal, edge case, or state transition (checked automatically by `detect_near_duplicates()`).
7. **Calibration before certified ranking:** New opt-in packs start with `certified_ranking_eligible = False` and graduate only after passing `evaluate_calibration_gate()` (pass rate inside `[0.15, 0.85]` and item discrimination `U - L >= 0.15` on >=70% of items across reference models).

---

## 2. Minimal Declarative YAML Task Example

Save as `my_pack.yaml` and dry-run with `bench-tc run --pack my_pack.yaml --pack-only --dry-run`:

```yaml
pack_version: "1.0.0"
tasks:
  - id: custom_p05_idempotent_refund_01
    pillar: p05
    title: "Idempotent Refund Retry Guard"
    difficulty: hard
    language: en
    system: 'Deduplicate refunds by key. Return JSON {"refunded_eur": int, "ignored": int}.'
    variants:
      - prompt: "Refund requests: key=R1 40 EUR, key=R1 40 EUR (retry), key=R2 15 EUR."
        grader:
          type: json_exact
          params:
            expected:
              refunded_eur: 55
              ignored: 1
        oracle:
          content: '{"refunded_eur":55,"ignored":1}'
        negative_controls:
          - content: '{"refunded_eur":95,"ignored":0}'
      - prompt: "Refund requests: key=R8 70 EUR, key=R8 70 EUR (retry), key=R9 25 EUR."
        grader:
          type: json_exact
          params:
            expected:
              refunded_eur: 95
              ignored: 1
        oracle:
          content: '{"refunded_eur":95,"ignored":1}'
        negative_controls:
          - content: '{"refunded_eur":165,"ignored":0}'
```

---

## 3. Python Pack / Core Expansion Example (With Alternative Valid Solution)

```python
from bench_tc.core.engine import TaskSpec

task = TaskSpec(
    id="v6_p01_example_01",
    pillar="p01",
    title="Backward-Compatible Helper",
    version="1.0.0",
    difficulty="hard",
    language="en",
    system="Return Python code in ```python```.",
    prompt="Implement `clamp_pct(v, lo=0.0, hi=100.0)` clamping `v` to `[lo, hi]`.",
    grader={
        "type": "unit_tests",
        "params": {
            "test_code": (
                "assert clamp_pct(-5) == 0.0\n"
                "assert clamp_pct(42.5) == 42.5\n"
                "assert clamp_pct(150, 0, 100) == 100.0\n"
            )
        },
    },
    oracle={"content": "```python\ndef clamp_pct(v, lo=0.0, hi=100.0):\n    return max(lo, min(hi, float(v)))\n```"},
    negative_controls=[{"content": "```python\ndef clamp_pct(v, lo=0.0, hi=100.0):\n    return float(v)\n```"}],
    budgets={
        "max_tokens": 2048,
        "max_turns": 1,
        "wall_s": 120,
        "alt_valid_responses": [
            {"content": "```python\ndef clamp_pct(v, lo=0.0, hi=100.0):\n    if v < lo: return float(lo)\n    if v > hi: return float(hi)\n    return float(v)\n```"}
        ],
    },
    certified_ranking_eligible=False,
)
```

---

## 4. Mandatory Pre-PR Verification Commands

```bash
bench-tc verify --seed 42
bench-tc verify --seed 99
bench-tc verify-v5 --seed 42
bench-tc verify-v6 --seed 42
bench-tc verify-v6 --seed 99
pytest tests/test_expansion_v6.py
```

Checklist before opening a PR:
- [ ] `oracle` passes on seeds `42` and `99`
- [ ] At least 1 `alt_valid_responses` entry passes (0 false-rejects)
- [ ] All near-boundary `negative_controls` fail (0 false-accepts)
- [ ] `task_hash(seed=42) != task_hash(seed=99)` for parametric tasks
- [ ] `detect_near_duplicates()` reports 0 unintended clones
- [ ] Zero private/proprietary data, API keys, or local paths in prompts/fixtures
