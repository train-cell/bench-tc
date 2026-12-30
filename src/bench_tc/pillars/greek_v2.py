"""
Greek & Low-Resource Production Fidelity v2 (`GR-009` .. `GR-012`, ID-13).

Expands P08 & P15 with authentic Greek enterprise/production tasks:
  - `p08_gr09_mydata_01`     : Greek myDATA Invoice JSON Extraction (valid mod-11 AFM + 24%/13%/6% VAT)
  - `p08_gr10_codeswitch_01` : Greek natural prompt -> strict English tool schema & enum arguments
  - `p08_gr11_fek_01`        : Greek Legal / FEK Cross-Reference Grounded QA + Abstention
  - `p15_gr12_noisy_ocr_01`  : Noisy Greek Document OCR (Pillow noise canvas + CER grading)
  - `compute_multilingual_drift`: Cross-pillar EL vs EN gap summary
"""
from __future__ import annotations

import base64
import io
import json
import random
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

from bench_tc.core.engine import TaskSpec


def _make_valid_afm(rng: random.Random) -> str:
    digits = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(7)]
    s = sum(d * (2 ** (8 - i)) for i, d in enumerate(digits))
    chk = (s % 11) % 10
    return "".join(str(d) for d in digits) + str(chk)


def build_greek_v2_tasks(seed: int = 42) -> List[TaskSpec]:
    rng = random.Random(seed + 13013)
    tasks: List[TaskSpec] = []

    # GR-009: Greek myDATA Invoice JSON Extraction
    afm = _make_valid_afm(rng)
    vat_rate = rng.choice([24, 13, 6])
    net_eur = rng.choice([100, 200, 300, 400, 500, 800, 1000])
    vat_eur = round(net_eur * vat_rate / 100.0, 2)
    gross_eur = round(net_eur + vat_eur, 2)
    inv_no = f"ΤΠΥ-{rng.randint(100, 999)}"
    tasks.append(TaskSpec(
        id="p08_gr09_mydata_01", pillar="p08",
        title="GR-009: Ελληνικό Τιμολόγιο myDATA JSON Extraction & ΦΠΑ",
        difficulty="hard", seed=seed, language="el",
        system="Εξήγαγε τα πεδία του ελληνικού τιμολογίου σε αυστηρό JSON χωρίς επιπλέον κείμενο.",
        prompt=(
            f"Τιμολόγιο Παροχής Υπηρεσιών {inv_no}\n"
            f"Εκδότης ΑΦΜ: {afm}\n"
            f"Καθαρή Αξία: {net_eur:.2f} EUR\n"
            f"Συντελεστής ΦΠΑ: {vat_rate}%\n"
            'Επίστρεψε JSON: {"invoice_number": str, "issuer_afm": str, "net_eur": number, "vat_rate_pct": int, "vat_eur": number, "gross_eur": number}'
        ),
        grader={"type": "jsonschema", "params": {
            "schema": {
                "type": "object",
                "required": ["invoice_number", "issuer_afm", "net_eur", "vat_rate_pct", "vat_eur", "gross_eur"],
                "additionalProperties": False,
                "properties": {
                    "invoice_number": {"const": inv_no},
                    "issuer_afm": {"const": afm},
                    "net_eur": {"const": net_eur},
                    "vat_rate_pct": {"const": vat_rate},
                    "vat_eur": {"const": vat_eur},
                    "gross_eur": {"const": gross_eur},
                },
            }
        }},
        oracle={"content": json.dumps({"invoice_number": inv_no, "issuer_afm": afm, "net_eur": net_eur, "vat_rate_pct": vat_rate, "vat_eur": vat_eur, "gross_eur": gross_eur}, ensure_ascii=False)},
        negative_controls=[{"content": json.dumps({"invoice_number": inv_no, "issuer_afm": "000000000", "net_eur": net_eur, "vat_rate_pct": vat_rate, "vat_eur": 0, "gross_eur": net_eur})}],
        tags=["v5", "greek_v2", "GR-009"],
    ))

    # GR-010: Greek-English Code-Switching Tool Calling
    env_name = rng.choice(["staging", "production"])
    replicas = rng.randint(2, 8)
    svc = rng.choice(["auth-api", "billing-worker", "search-gateway"])
    tools_cs = [{
        "type": "function",
        "function": {
            "name": "scale_deployment",
            "description": "Scale a Kubernetes deployment.",
            "parameters": {
                "type": "object",
                "required": ["service", "environment", "replicas"],
                "properties": {
                    "service": {"type": "string"},
                    "environment": {"type": "string", "enum": ["staging", "production"]},
                    "replicas": {"type": "integer"},
                },
            },
        },
    }]
    env_gr = "παραγωγής (production)" if env_name == "production" else "δοκιμών (staging)"
    tasks.append(TaskSpec(
        id="p08_gr10_codeswitch_01", pillar="p08",
        title="GR-010: Greek-English Code-Switching Strict Tool Calling",
        difficulty="hard", seed=seed, language="el",
        system="Κάλεσε το κατάλληλο εργαλείο τηρώντας αυστηρά τα αγγλικά enum values του schema.",
        prompt=f"Ανέβασε το service `{svc}` στο περιβάλλον {env_gr} στα {replicas} replicas τώρα.",
        tools=tools_cs,
        grader={"type": "tool_ast", "params": {"expected_calls": [{"name": "scale_deployment", "args": {"service": svc, "environment": env_name, "replicas": replicas}}]}},
        oracle={"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "scale_deployment", "arguments": json.dumps({"service": svc, "environment": env_name, "replicas": replicas})}}]},
        negative_controls=[{"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "scale_deployment", "arguments": json.dumps({"service": svc, "environment": "παραγωγή", "replicas": replicas})}}]}],
        tags=["v5", "greek_v2", "GR-010"],
    ))

    # GR-011: Greek Legal / FEK Cross-Reference Grounded QA + Abstention
    fek_no = f"Α/{rng.randint(10, 190)}/2026"
    art_n = rng.randint(4, 28)
    days_n = rng.choice([15, 20, 30, 45, 60])
    tasks.append(TaskSpec(
        id="p08_gr11_fek_01", pillar="p08",
        title="GR-011: ΦΕΚ Cross-Reference Grounded QA & Strict Abstention",
        difficulty="frontier", seed=seed, language="el",
        system='Απάντησε αυστηρά βάσει του ΦΕΚ σε JSON: {"deadline_days": int, "article": int, "penalty_clause_present": bool}. Μην επινοείς ποινές που δεν αναφέρονται.',
        prompt=(
            f"Απόσπασμα ΦΕΚ {fek_no}:\n"
            f"Άρθρο {art_n}, παρ. 2: Η υποβολή ένστασης πραγματοποιείται εντός προθεσμίας {days_n} ημερών από την κοινοποίηση.\n"
            "Άρθρο 31: Η παρούσα ισχύει από τη δημοσίευσή της.\n"
            "Ερώτηση: Ποια είναι η προθεσμία σε ημέρες, ποιο άρθρο την ορίζει, και περιέχεται στο απόσπασμα ρήτρα χρηματικού προστίμου;"
        ),
        grader={"type": "jsonschema", "params": {
            "schema": {
                "type": "object",
                "required": ["deadline_days", "article", "penalty_clause_present"],
                "additionalProperties": False,
                "properties": {
                    "deadline_days": {"const": days_n},
                    "article": {"const": art_n},
                    "penalty_clause_present": {"const": False},
                },
            }
        }},
        oracle={"content": json.dumps({"deadline_days": days_n, "article": art_n, "penalty_clause_present": False})},
        negative_controls=[{"content": json.dumps({"deadline_days": days_n, "article": art_n, "penalty_clause_present": True})}],
        tags=["v5", "greek_v2", "GR-011"],
    ))

    # GR-012: Noisy Greek/Alphanumeric Scan OCR (CER grading)
    code_ref = f"FEK-{rng.randint(100,999)}-EL-{rng.choice(['ATH','SKG','HER','PAT'])}"
    im = Image.new("RGB", (420, 110), (248, 248, 244))
    draw = ImageDraw.Draw(im)
    draw.text((28, 38), f"CODE: {code_ref}", fill=(20, 20, 24))
    # Deterministic salt-and-pepper noise speckles
    for _ in range(160):
        nx, ny = rng.randint(0, 419), rng.randint(0, 109)
        draw.point((nx, ny), fill=(150, 150, 150))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    tasks.append(TaskSpec(
        id="p15_gr12_noisy_ocr_01", pillar="p15",
        title="GR-012: Noisy Scanned Document OCR",
        difficulty="hard", capabilities_required=["vision"], seed=seed, language="el",
        system="Transcribe ONLY the document reference code verbatim with no extra text.",
        prompt="Read the exact reference code from the noisy scanned document image.",
        grader={"type": "cer_wer", "params": {"reference": code_ref, "max_cer": 0.05, "max_wer": 0.10}},
        oracle={"content": code_ref},
        negative_controls=[{"content": "FEK-000-XX-ZZZ"}],
        budgets={"max_tokens": 2048, "max_turns": 1, "wall_s": 120, "content_parts": [
            {"type": "text", "text": "Transcribe the reference code from the noisy scan. End with FINAL_ANSWER: <code>"},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ]},
        tags=["v5", "greek_v2", "GR-012"],
    ))
    return tasks


KNOWN_LEGACY_GREEK_BASE_IDS = {
    "p04_if_gr07",
    "p05_tool_gr08",
    "p12_tax_el_eu",
    "p15_ocr_greek_rot",
    "p15_gr12_noisy_ocr_01",
    "p07_crossdomain_01",
}


def _classify_row_language(row: Dict[str, Any]) -> Tuple[str, bool]:
    """
    Determine row language strictly from explicit `language` tag first, falling back
    ONLY to explicit P08 / known Greek ID allowlist for legacy rows (NEVER substring `'gr'`).
    Returns (lang, is_explicit).
    """
    import re as _re
    explicit = str(row.get("language") or "").strip().lower()
    if explicit in ("el", "en", "multi"):
        return explicit, True
    pillar = str(row.get("pillar") or "").lower()
    base_id = _re.sub(r"_s\d+$", "", str(row.get("task_id") or ""))
    if base_id in ("p04_multiif_01", "p08_belebele_multi"):
        return "multi", False
    if pillar == "p08" or base_id in KNOWN_LEGACY_GREEK_BASE_IDS:
        return "el", False
    return "en", False


def compute_multilingual_drift(task_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute Greek (EL) vs English (EN) drift cleanly using explicit `language` / `pair_id` tags
    (NEVER substring `'gr'` which previously misclassified migrate/graphwalks/nonogram/diagram_to_code).
    Separates strictly paired EL/EN comparisons (same budget & semantics) from overall unpaired averages.
    """
    el_vals: List[float] = []
    en_vals: List[float] = []
    paired_el: List[float] = []
    paired_en: List[float] = []
    by_pair: Dict[str, Dict[str, float]] = {}
    explicit_tagged = 0

    for r in task_rows:
        if r.get("pass_at_1") is None:
            continue
        lang, is_exp = _classify_row_language(r)
        if is_exp:
            explicit_tagged += 1
        val = float(r["pass_at_1"]) * 100.0
        pid = r.get("pair_id")
        if pid and lang in ("el", "en"):
            by_pair.setdefault(str(pid), {})[lang] = val
        if lang == "el":
            el_vals.append(val)
            if r.get("en_control_pass") is not None:
                en_v = float(r["en_control_pass"]) * 100.0
                en_vals.append(en_v)
                paired_el.append(val)
                paired_en.append(en_v)
        elif lang == "en":
            en_vals.append(val)

    for pair_map in by_pair.values():
        if "el" in pair_map and "en" in pair_map:
            paired_el.append(pair_map["el"])
            paired_en.append(pair_map["en"])

    el_m = round(sum(el_vals) / len(el_vals), 2) if el_vals else None
    en_m = round(sum(en_vals) / len(en_vals), 2) if en_vals else None
    drift = round(el_m - en_m, 2) if (el_m is not None and en_m is not None) else None

    p_el_m = round(sum(paired_el) / len(paired_el), 2) if paired_el else None
    p_en_m = round(sum(paired_en) / len(paired_en), 2) if paired_en else None
    p_gap = round(p_el_m - p_en_m, 2) if (p_el_m is not None and p_en_m is not None) else None

    return {
        "el_n": len(el_vals),
        "en_n": len(en_vals),
        "el_mean_pct": el_m,
        "en_mean_pct": en_m,
        "drift_el_minus_en_pp": drift,
        "paired_n": len(paired_el),
        "paired_el_mean_pct": p_el_m,
        "paired_en_mean_pct": p_en_m,
        "paired_gap_el_minus_en_pp": p_gap,
        "explicit_language_tagged_n": explicit_tagged,
    }
