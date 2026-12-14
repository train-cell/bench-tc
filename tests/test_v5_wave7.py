"""TDD acceptance tests for Wave 7 (ID-05b, ID-18)."""
from __future__ import annotations

import json
import pathlib
import yaml

from bench_tc import cli as bench_cli
from bench_tc import runner as w6
from bench_tc.core import engine as w1
from bench_tc.core.packs import load_external_pack

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_id05b_declarative_yaml_packs_modular_facades_and_release_workflow() -> None:
    """ID-05b: Declarative YAML/JSON packs, modular core/pillar facades & PyPI release workflow."""
    ypack = ROOT / "config" / "custom_pack.example.yaml"
    assert ypack.exists(), "Missing config/custom_pack.example.yaml"

    s42, _ = load_external_pack(ypack, seed=42)
    s99, _ = load_external_pack(ypack, seed=99)
    assert len(s42) >= 2
    assert s42[0].task_hash() != s99[0].task_hash()  # seeded YAML variants!
    for t in s42:
        assert w1.GraderRegistry.grade(t.oracle, t.grader).passed, f"YAML pack oracle failed: {t.id}"
        for neg in t.negative_controls:
            assert not w1.GraderRegistry.grade(neg, t.grader).passed, f"YAML pack neg passed: {t.id}"

    # Dry-run CLI with declarative YAML pack
    assert bench_cli.main(["run", "--models", "gpt-5.2", "--pack", str(ypack), "--pack-only", "--dry-run"]) == 0

    # Clean modular contributor facades
    from bench_tc.core import graders, inventory
    from bench_tc.pillars import by_pillar

    assert hasattr(graders, "GraderRegistry")
    assert len(inventory.STANDARD_TASK_INVENTORY) == 267
    assert len(by_pillar.list_pillar_modules()) == 16
    assert len(by_pillar.load_pillar_tasks("p01", seed=42)) == 31

    # PyPI / GitHub Release workflow exists
    rel = ROOT / ".github" / "workflows" / "release.yml"
    assert rel.exists() and "uv build" in rel.read_text(encoding="utf-8")


def test_id18_ecosystem_bridges_hf_obsidian_inspect_and_tracking(tmp_path: pathlib.Path) -> None:
    """ID-18: HuggingFace model-index card, Obsidian Dataview export, Inspect AI round-trip & MLflow/W&B payload."""
    from bench_tc.integrations.bridges import (
        export_hf_model_card,
        export_inspect_ai_log,
        export_obsidian_vault_note,
        import_inspect_ai_log,
        log_to_tracking,
    )

    run_dir = tmp_path / "run_bridge"
    run_dir.mkdir()
    tasks = [
        {"task_id": "p01_lcb_01", "pillar": "p01", "pass_at_1": 1.0, "decode_tps": 90.0, "estimated_cost_usd": 0.0, "failure_reason": "none"},
        {"task_id": "p02_aime_01", "pillar": "p02", "pass_at_1": 0.0, "decode_tps": 88.0, "estimated_cost_usd": 0.0, "failure_reason": "wrong_answer"},
    ]
    mr = {"model": "Qwen4-35B-A3B-oQ6e-mtp", "backend": "omlx", "summary": w6.compute_all_indices(tasks), "tasks": tasks}
    res_p = run_dir / "results.json"
    res_p.write_text(json.dumps({"run_id": "bridge_run", "version": "5.0.0", "seed": 42, "hardware": {"chip": "Apple Silicon"}, "models": [mr]}), encoding="utf-8")

    # 1. HuggingFace Model Card YAML frontmatter + Markdown
    hf_md = tmp_path / "hf_card.md"
    export_hf_model_card(res_p, hf_md)
    hf_txt = hf_md.read_text(encoding="utf-8")
    assert hf_txt.startswith("---\n") and "model-index:" in hf_txt and "bench-tc" in hf_txt
    fm = yaml.safe_load(hf_txt.split("---")[1])
    assert fm["model-index"][0]["name"] == "Qwen4-35B-A3B-oQ6e-mtp"

    # 2. Obsidian Dataview-ready Vault note
    note_p = export_obsidian_vault_note(res_p, tmp_path / "vault")
    note_txt = note_p.read_text(encoding="utf-8")
    assert note_txt.startswith("---\n") and "composite:" in note_txt and "tags:" in note_txt

    # 3. Inspect AI / lm-eval bidirectional round-trip
    ins_json = tmp_path / "inspect_log.json"
    export_inspect_ai_log(res_p, ins_json)
    reimported = import_inspect_ai_log(ins_json)
    assert reimported["models"][0]["model"] == "Qwen4-35B-A3B-oQ6e-mtp"
    assert len(reimported["models"][0]["tasks"]) == 2

    # 4. MLflow / W&B tracking payload (dry-run)
    tr = log_to_tracking(res_p, mlflow_uri="http://127.0.0.1:5000", wandb_project="bench-tc-test", dry_run=True)
    assert tr["metrics"]["composite"] is not None and tr["logged_targets"] == ["mlflow", "wandb"]

    # 5. CLI commands
    assert bench_cli.main(["export-hf", str(res_p), "--out", str(tmp_path / "hf2.md")]) == 0
    assert bench_cli.main(["export-inspect", str(res_p), "--out", str(tmp_path / "ins2.json")]) == 0
