"""
Ecosystem Bridges (`ID-18`):
  - HuggingFace Hub `model-index` Model Card export (`bench-tc export-hf`)
  - Obsidian Dataview-ready Vault note export (`bench-tc export-obsidian`)
  - Inspect AI / lm-eval bidirectional JSON converter (`bench-tc export-inspect`)
  - MLflow REST & Weights & Biases experiment logger (`bench-tc log-tracking`)
"""
from __future__ import annotations

import datetime
import json
import pathlib
import urllib.request
from typing import Any, Dict, List, Optional

import yaml


def _load_doc(results_path: pathlib.Path) -> Dict[str, Any]:
    p = pathlib.Path(results_path)
    if p.is_dir():
        p = p / "results.json"
    return json.loads(p.read_text(encoding="utf-8"))


def export_hf_model_card(results_path: pathlib.Path, out_path: pathlib.Path, model_filter: Optional[str] = None) -> pathlib.Path:
    """Export HuggingFace Hub compatible YAML `model-index` frontmatter + Markdown table."""
    doc = _load_doc(results_path)
    models = doc.get("models") or []
    mr = next((m for m in models if not model_filter or model_filter.lower() in m["model"].lower()), models[0])
    idx = (mr.get("summary") or {}).get("indices") or {}
    ps = (mr.get("summary") or {}).get("pillar_scores") or {}

    metrics = [
        {"name": "Composite", "type": "composite", "value": idx.get("composite")},
        {"name": "Intelligence", "type": "intelligence", "value": idx.get("intelligence")},
        {"name": "Agentic", "type": "agentic", "value": idx.get("agentic")},
        {"name": "Coding", "type": "coding", "value": idx.get("coding")},
        {"name": "Multimodal", "type": "multimodal", "value": idx.get("multimodal")},
    ]
    metrics = [m for m in metrics if m["value"] is not None]
    frontmatter = {
        "model-index": [{
            "name": mr["model"],
            "results": [{
                "task": {"type": "text-generation", "name": "Frontier Multi-Pillar Evaluation"},
                "dataset": {"type": "bench-tc", "name": f"bench-tc v{doc.get('version', '5.0.0')} (seed={doc.get('seed', 42)})"},
                "metrics": metrics,
            }],
        }]
    }
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()
    lines = [
        "---",
        fm_yaml,
        "---",
        "",
        f"## `bench-tc` Evaluation Results — `{mr['model']}`",
        "",
        "| Index | Score |",
        "| --- | ---: |",
        *[f"| {m['name']} | **{m['value']}** |" for m in metrics],
        "",
        "### Per-Pillar Breakdown",
        "| Pillar | Accuracy (%) |",
        "| --- | ---: |",
        *[f"| `{k.upper()}` | {v} |" for k, v in sorted(ps.items()) if v is not None],
        "",
        "*Evaluated deterministically with [bench-tc](https://github.com/train-cell/bench-tc).*",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_obsidian_vault_note(results_path: pathlib.Path, vault_dir: pathlib.Path) -> pathlib.Path:
    """Export Dataview-ready Obsidian Markdown note with YAML frontmatter."""
    doc = _load_doc(results_path)
    run_id = str(doc.get("run_id") or "run")
    models = doc.get("models") or []
    top: Dict[str, Any] = models[0] if models else {"model": "unknown", "summary": {}}
    top_sum: Dict[str, Any] = top.get("summary") or {}
    idx: Dict[str, Any] = top_sum.get("indices") or {}
    tel: Dict[str, Any] = top_sum.get("telemetry") or {}

    dest_dir = pathlib.Path(vault_dir) / "benchmarks" / "bench-tc"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{run_id}.md"

    raw_cost = tel.get("total_cost_usd") if tel.get("total_cost_usd") is not None else tel.get("estimated_cost_usd")
    fm = {
        "type": "benchmark-run",
        "tool": "bench-tc",
        "run_id": run_id,
        "date": datetime.date.today().isoformat(),
        "model": top["model"],
        "composite": idx.get("composite"),
        "intelligence": idx.get("intelligence"),
        "agentic": idx.get("agentic"),
        "coding": idx.get("coding"),
        "multimodal": idx.get("multimodal"),
        "decode_tps_p50": tel.get("decode_tps_p50"),
        "estimated_cost_usd": float(raw_cost) if isinstance(raw_cost, (int, float)) else 0.0,
        "seed": doc.get("seed", 42),
        "tags": ["benchmark", "bench-tc", "llm-eval"],
    }
    lines = [
        "---",
        yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip(),
        "---",
        "",
        f"# bench-tc Run — `{run_id}`",
        "",
        "| Model | Composite | Intelligence | Agentic | Coding | Multimodal |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mr in models:
        ix = (mr.get("summary") or {}).get("indices") or {}
        lines.append(f"| `{mr['model']}` | **{ix.get('composite')}** | {ix.get('intelligence')} | {ix.get('agentic')} | {ix.get('coding')} | {ix.get('multimodal')} |")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def export_inspect_ai_log(results_path: pathlib.Path, out_path: pathlib.Path) -> pathlib.Path:
    """Convert bench-tc results.json to an Inspect AI / lm-eval compatible JSON eval log."""
    doc = _load_doc(results_path)
    models = doc.get("models") or []
    mr: Dict[str, Any] = models[0] if models else {"model": "unknown", "tasks": [], "summary": {}}
    samples = []
    for i, t in enumerate(mr.get("tasks") or [], 1):
        samples.append({
            "id": t.get("task_id"),
            "epoch": 1,
            "metadata": {"pillar": t.get("pillar"), "failure_reason": t.get("failure_reason")},
            "scores": {"deterministic": {"value": t.get("pass_at_1"), "explanation": t.get("details", "")}},
            "usage": {"input_tokens": t.get("prompt_tokens", 0), "output_tokens": t.get("completion_tokens", 0)},
        })
    mr_sum: Dict[str, Any] = mr.get("summary") or {}
    results_metrics = mr_sum.get("indices") or {}
    log = {
        "version": 2,
        "status": "success",
        "eval": {
            "run_id": doc.get("run_id"),
            "task": "bench-tc",
            "model": mr.get("model"),
            "backend": mr.get("backend"),
            "config": {"seed": doc.get("seed", 42)},
        },
        "results": {"scores": [{"name": "bench_tc_indices", "metrics": results_metrics}]},
        "samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def import_inspect_ai_log(log_path: pathlib.Path) -> Dict[str, Any]:
    """Import an Inspect AI JSON log back into bench-tc results.json structure."""
    log = json.loads(pathlib.Path(log_path).read_text(encoding="utf-8"))
    ev = log.get("eval") or {}
    tasks: List[Dict[str, Any]] = []
    for s in log.get("samples") or []:
        sc_obj: Dict[str, Any] = next(iter((s.get("scores") or {}).values()), {}) if isinstance(s.get("scores"), dict) else {}
        val = sc_obj.get("value")
        tasks.append({
            "task_id": str(s.get("id")),
            "pillar": str((s.get("metadata") or {}).get("pillar") or "p01"),
            "pass_at_1": float(val) if isinstance(val, (int, float)) else None,
            "failure_reason": str((s.get("metadata") or {}).get("failure_reason") or "none"),
            "details": str(sc_obj.get("explanation") or ""),
        })
    return {
        "run_id": ev.get("run_id") or pathlib.Path(log_path).stem,
        "seed": (ev.get("config") or {}).get("seed", 42),
        "models": [{"model": ev.get("model", "imported-model"), "backend": ev.get("backend", "imported"), "tasks": tasks}],
    }


def log_to_tracking(
    results_path: pathlib.Path,
    *,
    mlflow_uri: Optional[str] = None,
    wandb_project: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Log indices & telemetry to MLflow REST API and/or Weights & Biases (ID-18)."""
    doc = _load_doc(results_path)
    mr = (doc.get("models") or [{}])[0]
    idx = (mr.get("summary") or {}).get("indices") or {}
    tel = (mr.get("summary") or {}).get("telemetry") or {}
    metrics = {k: float(v) for k, v in {**idx, **tel}.items() if isinstance(v, (int, float))}
    logged: List[str] = []

    if mlflow_uri:
        if dry_run:
            logged.append("mlflow")
        else:
            # Pure stdlib MLflow REST API (no heavy mlflow SDK required)
            base = mlflow_uri.rstrip("/")
            req = urllib.request.Request(
                f"{base}/api/2.0/mlflow/runs/create",
                data=json.dumps({"experiment_id": "0", "run_name": f"bench-tc:{mr.get('model','model')}"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                run_uuid = json.loads(resp.read().decode("utf-8"))["run"]["info"]["run_id"]
            batch = {"run_id": run_uuid, "metrics": [{"key": k, "value": v, "timestamp": int(datetime.datetime.now().timestamp() * 1000)} for k, v in metrics.items()]}
            req2 = urllib.request.Request(
                f"{base}/api/2.0/mlflow/runs/log-batch",
                data=json.dumps(batch).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=10):
                logged.append("mlflow")

    if wandb_project:
        if dry_run:
            logged.append("wandb")
        else:
            import wandb  # type: ignore
            run = wandb.init(project=wandb_project, name=f"bench-tc-{mr.get('model', 'model')}")
            wandb.log(metrics)
            run.finish()
            logged.append("wandb")

    return {"model": mr.get("model"), "metrics": metrics, "logged_targets": logged}
