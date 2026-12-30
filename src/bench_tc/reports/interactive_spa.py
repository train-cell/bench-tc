"""
Interactive Offline Single-File Trace-Diff SPA Section for `report.html` (ID-06).

Zero external CDN dependencies (pure vanilla JS + CSS) embedded directly inside
`report.html`:
  - Live filter by Pillar, Status (PASS / FAIL / SKIP), Failure Reason & Search text
  - Click any task row to open a Side-by-Side Trace Diff between Model A & Model B
    (thinking, response, tool calls & grader details)
  - One-click Export CSV & Export Markdown directly from the browser
"""
from __future__ import annotations

import json
from typing import Any, Dict, List


def render_interactive_spa_section(model_reports: List[Dict[str, Any]]) -> str:
    from bench_tc.core import engine as w1

    diff_lookup = {t["id"]: str(t.get("difficulty") or "unknown") for t in w1.STANDARD_TASK_INVENTORY}
    compact_models: List[Dict[str, Any]] = []
    for mr in model_reports:
        t_list = []
        for t in mr.get("tasks") or []:
            tid = str(t.get("task_id", ""))
            base_tid = tid.split("_s")[0] if "_s" in tid and tid not in diff_lookup else tid
            real_diff = str(t.get("difficulty") or diff_lookup.get(tid) or diff_lookup.get(base_tid) or "unknown")
            t_list.append({
                "id": tid,
                "p": str(t.get("pillar", "")).upper(),
                "pass": t.get("pass_at_1"),
                "reason": str(t.get("failure_reason") or t.get("status") or "none"),
                "details": str(t.get("details") or "")[:240],
                "thinking": str(t.get("thinking") or "")[:600],
                "content": str(t.get("content") or "")[:800],
                "tools": json.dumps(t.get("tool_calls") or [], ensure_ascii=False)[:400] if t.get("tool_calls") else "",
                "diff": real_diff,
                "tps": t.get("decode_tps"),
                "cost": float(t.get("estimated_cost_usd") or 0.0),
            })
        compact_models.append({"model": str(mr.get("model", "")), "backend": str(mr.get("backend", "")), "tasks": t_list})

    payload_json = json.dumps(compact_models, ensure_ascii=False).replace("</", "<\\/")
    return f"""
<section class="spa-explorer" style="margin-top:14px;background:#ffffff;border:1px solid #d6d8d2;border-radius:10px;padding:16px">
  <h3 style="margin-top:0;color:#112e3e">Interactive Task &amp; Side-by-Side Trace Diff Explorer</h3>
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px">
    <select id="spaModelA" style="background:#fcfcf8;color:#142734;border:1px solid #c9cfc8;padding:6px 10px;border-radius:6px;font-size:13px"></select>
    <select id="spaModelB" style="background:#fcfcf8;color:#142734;border:1px solid #c9cfc8;padding:6px 10px;border-radius:6px;font-size:13px"></select>
    <select id="spaPillar" style="background:#fcfcf8;color:#142734;border:1px solid #c9cfc8;padding:6px 10px;border-radius:6px;font-size:13px"><option value="">All Pillars</option></select>
    <select id="spaDiff" style="background:#fcfcf8;color:#142734;border:1px solid #c9cfc8;padding:6px 10px;border-radius:6px;font-size:13px"><option value="">All Difficulty</option><option value="sanity">sanity</option><option value="hard">hard</option><option value="frontier">frontier</option><option value="ceiling">ceiling</option><option value="unknown">unknown</option></select>
    <select id="spaStatus" style="background:#fcfcf8;color:#142734;border:1px solid #c9cfc8;padding:6px 10px;border-radius:6px;font-size:13px">
      <option value="">All Status</option><option value="FAIL">FAIL only</option><option value="PASS">PASS only</option><option value="DIFF">Disagreements (A != B)</option>
    </select>
    <input id="spaQuery" placeholder="Filter task_id / reason / details..." style="flex:1;min-width:160px;background:#fcfcf8;color:#142734;border:1px solid #c9cfc8;padding:6px 10px;border-radius:6px;font-size:13px"/>
    <button type="button" onclick="exportTasksCSV()" style="background:#00634f;color:#fff;border:none;padding:7px 12px;border-radius:6px;cursor:pointer;font-weight:600;font-size:12.5px">Export CSV</button>
    <button type="button" onclick="exportTasksMD()" style="background:#112e3e;color:#fff;border:none;padding:7px 12px;border-radius:6px;cursor:pointer;font-weight:600;font-size:12.5px">Export MD</button>
  </div>
  <div style="max-height:360px;overflow:auto;border:1px solid #d6d8d2;border-radius:8px">
    <table id="spaTable" style="width:100%;border-collapse:collapse;font-size:13px">
      <thead><tr style="background:#f4f3ec;position:sticky;top:0">
        <th style="padding:8px;text-align:left;color:#112e3e">Task ID</th><th style="padding:8px;color:#112e3e">Pillar</th>
        <th style="padding:8px;color:#112e3e">Model A</th><th style="padding:8px;color:#112e3e">Model B</th>
        <th style="padding:8px;text-align:left;color:#112e3e">Reason (A)</th><th style="padding:8px;text-align:left;color:#112e3e">Details (A)</th>
      </tr></thead>
      <tbody id="spaBody"></tbody>
    </table>
  </div>
  <div id="spaDiffBox" style="margin-top:14px;display:none;background:#f4f3ec;border:1px solid #00634f;border-radius:10px;padding:14px"></div>
</section>
<script>
const BENCH_TC_SPA_DATA = {payload_json};
(function initBenchTcSpa() {{
  const selA = document.getElementById("spaModelA");
  const selB = document.getElementById("spaModelB");
  const selP = document.getElementById("spaPillar");
  const selD = document.getElementById("spaDiff");
  const selS = document.getElementById("spaStatus");
  const qIn  = document.getElementById("spaQuery");
  if (!selA || !BENCH_TC_SPA_DATA.length) return;
  BENCH_TC_SPA_DATA.forEach((m, i) => {{
    selA.add(new Option("A: " + m.model, i));
    selB.add(new Option("B: " + m.model, i));
  }});
  if (BENCH_TC_SPA_DATA.length > 1) selB.selectedIndex = 1;
  const pillars = [...new Set(BENCH_TC_SPA_DATA.flatMap(m => m.tasks.map(t => t.p)))].sort();
  pillars.forEach(p => selP.add(new Option(p, p)));
  function esc(s) {{ return String(s || "").replace(/[&<>]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;"}}[c])); }}
  window.renderTraceDiff = function(tid) {{
    const mA = BENCH_TC_SPA_DATA[+selA.value], mB = BENCH_TC_SPA_DATA[+selB.value];
    const tA = (mA.tasks || []).find(x => x.id === tid) || {{}};
    const tB = (mB.tasks || []).find(x => x.id === tid) || {{}};
    const box = document.getElementById("spaDiffBox");
    box.style.display = "block";
    box.innerHTML = `<div style="font-weight:700;color:#112e3e;margin-bottom:8px">Side-by-Side Trace Diff: ${{esc(tid)}}</div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px">
        <div style="background:#ffffff;padding:10px;border-radius:8px;border:1px solid #d6d8d2">
          <div style="font-weight:700;color:#142734">${{esc(mA.model)}} — pass=${{tA.pass}} (${{esc(tA.reason)}})</div>
          <div style="color:#4a5d6a;font-size:12px;margin:4px 0">Grader: ${{esc(tA.details)}}</div>
          <pre style="white-space:pre-wrap;font-size:11px;color:#4a5d6a;background:#fcfcf8;padding:6px;border-radius:4px;max-height:140px;overflow:auto">Thinking: ${{esc(tA.thinking)}}</pre>
          <pre style="white-space:pre-wrap;font-size:11px;color:#142734;background:#fcfcf8;padding:6px;border-radius:4px;max-height:160px;overflow:auto">Response: ${{esc(tA.content)}}</pre>
          ${{tA.tools ? `<pre style="white-space:pre-wrap;font-size:11px;color:#00634f;background:#fcfcf8;padding:6px;border-radius:4px;max-height:100px;overflow:auto">Tools: ${{esc(tA.tools)}}</pre>` : ""}}
        </div>
        <div style="background:#ffffff;padding:10px;border-radius:8px;border:1px solid #d6d8d2">
          <div style="font-weight:700;color:#142734">${{esc(mB.model)}} — pass=${{tB.pass}} (${{esc(tB.reason)}})</div>
          <div style="color:#4a5d6a;font-size:12px;margin:4px 0">Grader: ${{esc(tB.details)}}</div>
          <pre style="white-space:pre-wrap;font-size:11px;color:#4a5d6a;background:#fcfcf8;padding:6px;border-radius:4px;max-height:140px;overflow:auto">Thinking: ${{esc(tB.thinking)}}</pre>
          <pre style="white-space:pre-wrap;font-size:11px;color:#142734;background:#fcfcf8;padding:6px;border-radius:4px;max-height:160px;overflow:auto">Response: ${{esc(tB.content)}}</pre>
          ${{tB.tools ? `<pre style="white-space:pre-wrap;font-size:11px;color:#00634f;background:#fcfcf8;padding:6px;border-radius:4px;max-height:100px;overflow:auto">Tools: ${{esc(tB.tools)}}</pre>` : ""}}
        </div>
      </div>`;
  }};
  function getFiltered() {{
    const mA = BENCH_TC_SPA_DATA[+selA.value], mB = BENCH_TC_SPA_DATA[+selB.value];
    const mapB = Object.fromEntries((mB.tasks || []).map(t => [t.id, t]));
    const pF = selP.value, dF = selD ? selD.value : "", sF = selS.value, q = (qIn.value || "").toLowerCase();
    return (mA.tasks || []).map(tA => ({{ tA, tB: mapB[tA.id] || {{}} }})).filter(({{tA, tB}}) => {{
      if (pF && tA.p !== pF) return false;
      if (dF && tA.diff !== dF) return false;
      const stA = tA.pass === null ? "SKIP" : (tA.pass >= 1 ? "PASS" : "FAIL");
      const stB = tB.pass === null || tB.pass === undefined ? "SKIP" : (tB.pass >= 1 ? "PASS" : "FAIL");
      if (sF === "FAIL" && stA !== "FAIL") return false;
      if (sF === "PASS" && stA !== "PASS") return false;
      if (sF === "DIFF" && stA === stB) return false;
      if (q && !(tA.id + " " + tA.reason + " " + tA.details).toLowerCase().includes(q)) return false;
      return true;
    }});
  }}
  function renderRows() {{
    const body = document.getElementById("spaBody");
    const rows = getFiltered();
    body.innerHTML = rows.map(({{tA, tB}}) => {{
      const bA = tA.pass === null ? "SKIP" : (tA.pass >= 1 ? "PASS" : "FAIL");
      const bB = tB.pass === null || tB.pass === undefined ? "—" : (tB.pass >= 1 ? "PASS" : "FAIL");
      const cA = bA === "PASS" ? "#00634f" : (bA === "FAIL" ? "#a43a24" : "#4a5d6a");
      const cB = bB === "PASS" ? "#00634f" : (bB === "FAIL" ? "#a43a24" : "#4a5d6a");
      return `<tr onclick="renderTraceDiff('${{esc(tA.id)}}')" style="cursor:pointer;border-top:1px solid #e4e6e0">
        <td style="padding:6px 8px;font-family:ui-monospace,monospace;color:#112e3e;font-weight:600">${{esc(tA.id)}}</td>
        <td style="padding:6px;text-align:center">${{esc(tA.p)}}</td>
        <td style="padding:6px;text-align:center;font-weight:700;color:${{cA}}">${{bA}}</td>
        <td style="padding:6px;text-align:center;font-weight:700;color:${{cB}}">${{bB}}</td>
        <td style="padding:6px">${{esc(tA.reason)}}</td>
        <td style="padding:6px;color:#4a5d6a">${{esc(tA.details)}}</td>
      </tr>`;
    }}).join("");
  }}
  window.exportTasksCSV = function() {{
    const rows = getFiltered();
    const lines = ["task_id,pillar,model_a_pass,model_b_pass,reason_a,details_a"];
    rows.forEach(({{tA, tB}}) => lines.push([tA.id, tA.p, tA.pass, tB.pass, JSON.stringify(tA.reason), JSON.stringify(tA.details)].join(",")));
    const blob = new Blob([lines.join("\\n")], {{type:"text/csv"}});
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "bench_tc_tasks.csv"; a.click();
  }};
  window.exportTasksMD = function() {{
    const rows = getFiltered();
    const lines = ["| Task | Pillar | Model A | Model B | Reason |", "| --- | --- | --- | --- | --- |"];
    rows.forEach(({{tA, tB}}) => lines.push(`| ${{tA.id}} | ${{tA.p}} | ${{tA.pass}} | ${{tB.pass}} | ${{tA.reason}} |`));
    const blob = new Blob([lines.join("\\n")], {{type:"text/markdown"}});
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "bench_tc_tasks.md"; a.click();
  }};
  [selA, selB, selP, selD, selS].filter(Boolean).forEach(el => el.addEventListener("change", renderRows));
  qIn.addEventListener("input", renderRows);
  renderRows();
}})();
</script>
"""
