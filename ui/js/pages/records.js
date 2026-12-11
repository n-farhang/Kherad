import { api } from "../api.js";
import { paged } from "../components/tabs.js";
import { $, esc, label, pill, badge } from "../dom.js";
import { rerender } from "../runtime.js";
import { app } from "../state.js";

async function viewRecords() {
  const f = app.recordFilters; const qs = new URLSearchParams(); if (f.stage) qs.set("stage", f.stage); if (f.decision) qs.set("decision", f.decision); if (f.q) qs.set("q", f.q);
  app.records = await api(`/api/records?${qs}`);
  const o = app.overview; const st = Object.fromEntries(o.stages.map((s) => [s.key, s]));
  const cand = (st.deduplication.metrics.ambiguous_candidates || 0);
  const rows = app.records.records;
  const cell = (d) => d ? `${badge(d.human_decision || "none")}${d.human_decision ? "" : `<br><small class="muted">AI: ${esc(d.ai_recommendation || "—")}</small>`}` : "<span class='muted'>—</span>";
  // Keyed by the filter, so a new filter starts on its first page.
  const list = paged(`records:${f.stage}:${f.decision}:${f.q}`, rows.map((r) => recordRow(r, cell)));
  return `<div class="card"><div class="card-head"><h2>Records (${rows.length} of ${app.records.total})</h2>${cand ? `<span class="pill s-needs_verification">${cand} possible duplicate(s) to resolve</span>` : ""}</div>
    <form id="recordFilters" class="row" style="margin-bottom:.6rem">
      <input type="text" id="fq" placeholder="Search title or identifier" value="${esc(f.q)}" style="max-width:300px">
      <select id="fstage"><option value="">All stages</option>${["search", "screening", "retrieval", "eligibility", "extraction", "risk_of_bias"].map((s) => `<option value="${s}" ${f.stage === s ? "selected" : ""}>${esc(label(s))}</option>`).join("")}</select>
      <select id="fdecision"><option value="">Any human decision</option>${["include", "exclude", "uncertain"].map((s) => `<option value="${s}" ${f.decision === s ? "selected" : ""}>${s}</option>`).join("")}</select>
      <button class="btn-sm">Filter</button></form>
    ${cand ? duplicatesPanel() : ""}
    <div class="table-wrap"><table><thead><tr><th>Title</th><th>Year</th><th>Source</th><th>Stage</th><th>Title/abstract</th><th>Full text</th><th>Eligibility</th><th>Extraction</th><th>Risk of bias</th></tr></thead>
    <tbody>${list.rows || `<tr><td colspan="9" class="empty">No records. Import records under Protocol &amp; search.</td></tr>`}</tbody></table></div>${list.bar}</div>`;
}
function recordRow(r, cell) {
  return `<tr class="clickable" data-id="${esc(r.record_id)}"><td>${esc(r.title || r.record_id)}${r.has_abstract ? "" : ' <small class="muted">(no abstract)</small>'}</td><td>${esc(r.year || "")}</td><td>${esc(r.source || "")}</td><td>${esc(label(r.stage))}</td>
      <td>${cell(r.screening)}</td><td>${r.retrieval ? (r.retrieval.available
        ? (r.retrieval.verified ? '<span class="ground ok">obtained</span>'
           : `<span class="ground ok">obtained</span><br><small class="ground bad">not confirmed</small>`)
        : `<span class="ground bad">missing</span><br><small>${esc(r.retrieval.failure_reason || "")}</small>`) : "<span class='muted'>—</span>"}</td>
      <td>${cell(r.eligibility)}</td><td>${r.extraction ? `${r.extraction.fields} fields${r.extraction.conflicts ? ` · <span class="ground bad">${r.extraction.conflicts} conflicts</span>` : ""}` : "<span class='muted'>—</span>"}</td>
      <td>${r.risk_of_bias ? `${esc(r.risk_of_bias.framework)}${r.risk_of_bias.uncertain_domains ? ` · ${r.risk_of_bias.uncertain_domains} unclear` : ""}${
        r.risk_of_bias.adjudicated ? ' · <span class="ground ok">adjudicated</span>'
        : r.risk_of_bias.auto_adjudicated ? ' · <span class="ground bad">auto-derived</span>'
        : ' · <span class="muted">provisional</span>'}` : "<span class='muted'>—</span>"}</td></tr>`;
}
function duplicatesPanel() {
  return `<div class="notice verify" id="dupPanel">Possible duplicates detected by title similarity. Open a record to compare and resolve them; identifier matches (DOI/PMID) are merged automatically.</div>`;
}
function bindRecords() {
  $("#recordFilters").onsubmit = (e) => { e.preventDefault(); app.recordFilters = { stage: $("#fstage").value, decision: $("#fdecision").value, q: $("#fq").value }; rerender(); };
  document.querySelectorAll("tr.clickable").forEach((tr) => (tr.onclick = () => { location.hash = `#record/${encodeURIComponent(tr.dataset.id)}`; }));
}

export { viewRecords, duplicatesPanel, bindRecords };
