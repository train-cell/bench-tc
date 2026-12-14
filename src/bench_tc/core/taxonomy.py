"""
100% Original MIT Capability Taxonomy Loader & Coverage Artifact Generator.

Generates `coverage.json`, `COVERAGE.md`, `COVERAGE_AUDIT.md`, `TASK_INVENTORY.md`,
and `task_inventory.json` from `config/taxonomy.yaml` with zero third-party data
dependencies. Optional `--source <external_catalog.md>` remains supported for
auditing against external benchmark directories.
"""
from __future__ import annotations

import collections
import datetime
import json
import pathlib
from typing import Any, Dict, List


def generate_taxonomy_coverage(
    taxonomy_yaml: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    version: str,
    standard_inventory: List[Dict[str, Any]],
    yaml_loader: Any,
) -> Dict[str, Any]:
    raw = yaml_loader(taxonomy_yaml)
    valid_ids = {t["id"] for t in standard_inventory}

    entries: List[Dict[str, Any]] = []
    cat_breakdown: Dict[str, Dict[str, int]] = {}
    for dom in raw.get("domains") or []:
        cat = str(dom["name"])
        c_rows: List[Dict[str, Any]] = []
        for e in dom.get("entries") or []:
            tids = list(e.get("task_ids") or [])
            for tid in tids:
                if tid not in valid_ids:
                    raise AssertionError(f"taxonomy.yaml entry {e['id']} references unknown task_id '{tid}'")
            row = {
                "id": str(e["id"]),
                "benchmark": str(e["capability"]),
                "family": str(e["capability"]),
                "category": cat,
                "status": str(e["status"]),
                "task_ids": tids,
                "gate": e.get("gate"),
                "proxy": str(e.get("proxy") or dom.get("pillar", "").upper()),
                "notes": str(e.get("notes") or ""),
            }
            entries.append(row)
            c_rows.append(row)
        cat_breakdown[cat] = {
            "total": len(c_rows),
            "PROXIED": sum(1 for r in c_rows if r["status"] == "PROXIED"),
            "GATED": sum(1 for r in c_rows if r["status"] == "GATED"),
            "NOT_LOCALLY_REPRODUCIBLE": sum(1 for r in c_rows if r["status"] == "NOT_LOCALLY_REPRODUCIBLE"),
        }

    # Verify every single task in STANDARD_TASK_INVENTORY is covered by at least one taxonomy entry
    covered_ids = {tid for r in entries for tid in r["task_ids"]}
    uncovered = sorted(valid_ids - covered_ids)
    if uncovered:
        raise AssertionError(f"Uncovered tasks in taxonomy.yaml ({len(uncovered)}): {uncovered[:10]}")

    status_counts = dict(collections.Counter(r["status"] for r in entries))
    cov_obj = {
        "bench_tc_version": version,
        "afmbs_version": version,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_file": taxonomy_yaml.name,
        "license": "MIT",
        "total_entries": len(entries),
        "total_families": len(entries),
        "total_tasks_covered": len(covered_ids),
        "unmapped_count": 0,
        "status_counts": status_counts,
        "category_breakdown": cat_breakdown,
        "entries": entries,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "coverage.json").write_text(json.dumps(cov_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "task_inventory.json").write_text(
        json.dumps({"bench_tc_version": version, "standard_task_count": len(standard_inventory), "tasks": standard_inventory}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Render COVERAGE.md & COVERAGE_AUDIT.md
    md = [
        f"# bench-tc (v{version}) — Capability Coverage Matrix ({len(entries)} Domains/Capabilities · {len(covered_ids)} Tasks)",
        "",
        f"- **Generated:** `{cov_obj['generated_at']}` · **Source:** `{taxonomy_yaml.name}` (100% MIT original)",
        f"- **Status Totals:** PROXIED=**{status_counts.get('PROXIED', 0)}**, GATED=**{status_counts.get('GATED', 0)}**, NOT_LOCALLY_REPRODUCIBLE=**{status_counts.get('NOT_LOCALLY_REPRODUCIBLE', 0)}** · **Uncovered Tasks:** **0**",
        "",
        "| Domain | Entries | PROXIED | GATED | NOT_LOCALLY_REPRODUCIBLE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat, st in cat_breakdown.items():
        md.append(f"| {cat} | {st['total']} | {st['PROXIED']} | {st['GATED']} | {st['NOT_LOCALLY_REPRODUCIBLE']} |")
    md.extend(["", "## Complete Capability Audit", "", "| ID | Domain | Capability | Status | Tasks | Gate | Notes |", "| --- | --- | --- | --- | --- | --- | --- |"])
    for r in entries:
        tstr = ", ".join(r["task_ids"]) if r["task_ids"] else r["proxy"]
        md.append(f"| `{r['id']}` | {r['category']} | {r['benchmark']} | {r['status']} | {tstr} | {r['gate'] or '—'} | {r['notes']} |")
    rendered = "\n".join(md) + "\n"
    (out_dir / "COVERAGE.md").write_text(rendered, encoding="utf-8")
    (out_dir / "COVERAGE_AUDIT.md").write_text(rendered, encoding="utf-8")

    # Render TASK_INVENTORY.md
    by_p = collections.defaultdict(list)
    for t in standard_inventory:
        by_p[t["pillar"]].append(t)
    inv = [
        f"# bench-tc (v{version}) — 16-Pillar Standard Task Inventory ({len(standard_inventory)} Scored Tasks)",
        "",
        "| Pillar | Count | Task IDs |",
        "| --- | ---: | --- |",
    ]
    for p in sorted(by_p):
        inv.append(f"| `{p.upper()}` | {len(by_p[p])} | {', '.join('`'+x['id']+'`' for x in by_p[p])} |")
    inv.extend(["", "## Detailed Task Blueprint", "", "| Task ID | Pillar | Difficulty | Capabilities | Title |", "| --- | --- | --- | --- | --- |"])
    for t in standard_inventory:
        inv.append(f"| `{t['id']}` | {t['pillar'].upper()} | {t['difficulty']} | {', '.join(t['capabilities_required']) or '—'} | {t['title']} |")
    (out_dir / "TASK_INVENTORY.md").write_text("\n".join(inv) + "\n", encoding="utf-8")

    return cov_obj
