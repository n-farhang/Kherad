import { api, post } from "../api.js";
import { uploadFile } from "../components/bulk_fulltext.js";
import { agentCard, setAside, adjudicationLine, robTables, robByFramework, extractionTable } from "../components/cards.js";
import { askText } from "../components/dialog.js";
import { documentDetails } from "../components/document_details.js";
import { eventRows, bindEventRows } from "../components/events.js";
import { rowTables, rowTotal } from "../components/extraction_rows.js";
import { fold } from "../components/tabs.js";
import { $, esc, n, fmtTs, label, toast, pill, badge, actorSymbol, actorTag } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

// The identifiers, as the way to go and get the paper. This is the page where a
// reviewer discovers retrieval failed and has to fetch the full text themselves,
// so printing the DOI as text asks them to copy it somewhere by hand.
function identifierLinks(r) {
  const out = [];
  if (r.doi) out.push(`<a href="https://doi.org/${encodeURIComponent(r.doi)}" target="_blank" rel="noopener noreferrer">DOI ${esc(r.doi)}</a>`);
  if (r.pmid) out.push(`<a href="https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(r.pmid)}/" target="_blank" rel="noopener noreferrer">PMID ${esc(r.pmid)}</a>`);
  if (r.pmcid) out.push(`<a href="https://www.ncbi.nlm.nih.gov/pmc/articles/${encodeURIComponent(r.pmcid)}/" target="_blank" rel="noopener noreferrer">${esc(r.pmcid)}</a>`);
  if (!out.length && r.url) out.push(`<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">source record</a>`);
  return out.length ? "· " + out.join(" · ") : "";
}
async function viewRecord(id) {
  let d;
  try { d = await api(`/api/records/${encodeURIComponent(id)}`); } catch (err) { return `<div class="card blocked"><h2>Record not found</h2><p>${esc(err.message)}</p></div>`; }
  app.detail = d; const r = d.record || {};
  const step = (title, inner, cls) => `<div class="chain-step ${cls || ""}"><div class="step-title"><span>${cls === "human" ? actorSymbol("human") : ""}${esc(title)}</span></div>${inner}</div><div class="chain-arrow">▲ derived from</div>`;
  const dec = (v, phase, independence) => { if (!v) return `<p class="empty">No ${phase} assessment yet.</p>`; const h = v.human_final_decision; const c = v.automated_consensus || {}; return `${h ? `<p><b>Final:</b> ${badge(h.decision)} by ${actorTag("human", h.reviewer)}${h.standardized_reason ? ` (${esc(label(h.standardized_reason))})` : ""}${h.note ? ` — “${esc(h.note)}”` : ""}</p>` : `<p>${pill("awaiting_human", "no human decision yet")}</p>`}<p class="muted">${actorTag("agent", "Agents")} ${badge(c.recommendation)} ${esc(c.agreement || "")}${(independence || v.evaluator_independence) === "replicated_single_evaluator" ? " · one model ×3, not independent" : ""}</p>`; };
  // Each step shows its result; what it rests on folds away, so the chain reads at a glance.
  const agents = (v, phase) => v ? fold(`record.agents.${phase}`, "What each agent said",
    `<div class="agents">${["agent_decision_a", "agent_decision_b", "agent_decision_c"].map((k, i) => agentCard(v[k], i, setAside(v))).join("")}</div>`) : "";
  const fields = (d.extraction && d.extraction.fields) || [];
  return `<div class="card"><div class="card-head"><h1>${esc(r.title || id)}</h1><a href="#records">← Records</a></div>
    <p class="muted">${esc((r.authors || []).join("; "))} · ${esc(r.journal || "")} · ${esc(r.publication_date || "")}
      ${identifierLinks(r)} · key <code>${esc(id)}</code></p>
    ${d.duplicate_candidates.length ? `<div class="notice verify">Possible duplicate: ${d.duplicate_candidates.map((c) => `${esc(c.record_key)} ↔ ${esc(c.matched_key)} (${esc(c.reason)}) — ${c.resolved ? `resolved as <b>${esc(c.resolved)}</b>` : `<button class="btn-sm dupBtn" data-key="${esc(c.record_key)}" data-res="duplicate">Mark duplicate</button> <button class="btn-sm dupBtn" data-key="${esc(c.record_key)}" data-res="distinct">Mark distinct</button>`}`).join("<br>")}</div>` : ""}
  </div>
  <div class="grid grid-record"><div>
    <h4>Decision trail (final decision → source)</h4>
    <div class="chain">
      ${step("Risk of bias", d.risk_of_bias ? `<p>${esc(robByFramework(d.risk_of_bias).map(([name]) => label(name)).join(", ") || d.risk_of_bias.framework)} · ${adjudicationLine(d.risk_of_bias.final_adjudication)}</p>${fold("record.rob", "Domain judgements", robTables(d.risk_of_bias, false))}` : `<p class="empty">Not assessed.</p>`)}
      ${step("Data extraction", d.extraction ? `<p>${extractedLine(fields, d.extraction)}</p>${fold("record.extraction", "Extracted values", extractionTable({ [id]: d.extraction })
        + rowTables(d.extraction, ((((app.overview || {}).config || {}).extraction_schema || {}).groups)) + relationalTable(d.extraction))}` : `<p class="empty">Not extracted.</p>`)}
      ${step("Full-text eligibility · human decision", dec(d.eligibility, "eligibility", (d.independence || {}).eligibility) + agents(d.eligibility, "eligibility"), d.eligibility && d.eligibility.human_final_decision ? "human" : "")}
      ${step("Full-text retrieval", suppliedLine(d.supplied_upload) + (d.retrieval && !d.retrieval.withdrawn ? `<p>${d.retrieval.available
          ? `<span class="ground ok">obtained</span> from ${esc(d.retrieval.source)} · file fingerprint (SHA-256) <code>${esc((d.retrieval.artifact_hash || "").slice(0, 16))}…</code>`
          : `<span class="ground bad">not obtained</span> — ${esc(d.retrieval.failure_reason || "")}`}</p>
        ${documentDetails(d.retrieval) ? fold("record.details", "What the paper says it is", documentDetails(d.retrieval)) : ""}
        ${!d.retrieval.available && !d.retrieval.withdrawn ? `<div class="notice warn"><span>
          The automatic sources could not obtain this full text. Upload it yourself below, or retry the
          sources — retrying withdraws this attempt and any eligibility entry that depended on it.</span></div>
          <button class="btn-sm" id="retryRetrieval" data-id="${esc(id)}">Retry retrieval</button>${uploadFullText(id)}` : ""}` : d.supplied_upload ? "" : `<p class="empty">Not attempted.</p>`))}
      ${step("Title/abstract screening · human decision", dec(d.screening, "screening", (d.independence || {}).screening) + agents(d.screening, "screening"), d.screening && d.screening.human_final_decision ? "human" : "")}
      <div class="chain-step"><div class="step-title"><span>Source record (original as imported)</span></div><div class="abstract">${esc(r.abstract || "(no abstract)")}</div>
        ${(d.searches || []).length ? fold("record.searches", `Found by ${esc(n(d.searches.length))} search${d.searches.length === 1 ? "" : "es"}`, `<div class="table-wrap"><table><thead><tr><th>#</th><th>Kind</th><th>Source</th><th>Query</th><th>Searched at</th><th>Rank</th></tr></thead><tbody>${d.searches.map((oc) => `<tr><td>${esc(oc.seq)}</td><td>${esc(oc.kind || "—")}</td><td>${esc(oc.source)}</td><td><code>${esc(String(oc.query).slice(0, 70))}</code></td><td>${esc(fmtTs(oc.searched_at))}</td><td>${esc(oc.rank)}</td></tr>`).join("")}</tbody></table></div>
          <small class="muted">Every search that retrieved this paper, in order. A later search finding it again adds a row; it never replaces an earlier one.</small>`) : `<p class="muted">Origin: ${esc(r.source || "unknown")} (no query occurrence recorded)</p>`}</div>
    </div></div>
    <div class="card"><h4>History of this record</h4>${recordEvents(d.events, id)}</div></div>`;
}
// Uploading is not a second retrieval mechanism: the file goes where the
// supplied-artifact route already looks, so the ordinary retrieval step finds
// it, verifies it against the record, and eligibility continues. A report whose
// text arrived this way is retrieved by another route, not a retrieval failure.
// Arms, outcomes and results, when the review extracts relationally. Each row
// carries the sentence it came from, and a result the synthesis can combine is
// marked as such: an estimate without an interval is a finding, not a measure.
function relationalTable(extraction) {
  const st = (extraction || {}).structured; if (!st) return "";
  const arms = st.arms || [], outcomes = st.outcomes || [], results = st.results || [];
  const summary = extraction.structured_summary || {};
  const quote = (x) => x.evidence_span ? `<span class="phase-note">${esc(String(x.evidence_span).slice(0, 160))}</span>` : "";
  const num = (v) => (v === null || v === undefined || v === "") ? "" : esc(String(v));
  const effect = (r) => {
    const e = r.effect || {};
    if (e.value === null || e.value === undefined) return "";
    const ci = (e.ci_low !== null && e.ci_low !== undefined && e.ci_high !== null && e.ci_high !== undefined)
      ? ` (${num(e.ci_low)} to ${num(e.ci_high)})` : "";
    const poolable = ci || (e.se !== null && e.se !== undefined);
    return `<b>${esc(String(e.metric || "").toUpperCase())} ${num(e.value)}</b>${esc(ci)}
      ${poolable ? `<span class="badge j-low">poolable</span>` : `<span class="badge d-none">no interval</span>`}`;
  };
  const armName = (id) => (arms.find((a) => a.arm_id === id) || {}).label || id || "";
  const outcomeName = (id) => (outcomes.find((o) => o.outcome_id === id) || {}).name || id || "";
  return `<div class="card"><div class="card-head"><h3>Comparison structure</h3>
      <span class="muted">${esc(label(st.design || "design not stated"))} \u00b7 ${arms.length} arm${arms.length === 1 ? "" : "s"}
        \u00b7 ${results.length} result${results.length === 1 ? "" : "s"}
        \u00b7 ${esc(n(summary.poolable_results || 0))} poolable</span></div>
    ${(st.verification && st.verification.valid === false)
      ? `<div class="notice warn"><span>${(st.verification.ungrounded || []).length} quote(s) were not found in the document:
           ${(st.verification.ungrounded || []).map(esc).join(", ")}.</span></div>` : ""}
    ${arms.length ? `<h4>Arms</h4><div class="table-wrap"><table class="phase-table">
      <thead><tr><th>Arm</th><th class="num">Randomised</th><th class="num">Analysed</th></tr></thead><tbody>
      ${arms.map((a) => `<tr><td><b>${esc(a.label || a.arm_id)}</b>${quote(a)}</td>
        <td class="num">${num(a.n_randomised)}</td><td class="num">${num(a.n_analysed)}</td></tr>`).join("")}
      </tbody></table></div>` : ""}
    ${results.length ? `<h4>Results</h4><div class="table-wrap"><table class="phase-table">
      <thead><tr><th>Outcome</th><th>Arm</th><th class="num">n</th><th class="num">Events</th><th>Effect</th></tr></thead><tbody>
      ${results.map((r) => `<tr><td>${esc(outcomeName(r.outcome_id))}${quote(r)}</td>
        <td>${esc(armName(r.arm_id))}</td><td class="num">${num(r.n)}</td><td class="num">${num(r.events)}</td>
        <td>${effect(r)}</td></tr>`).join("")}
      </tbody></table></div>` : ""}
    <small class="muted">A ratio is combined on the log scale, and its interval travels with it. The interval printed
      in the paper is quoted above and kept beside the estimate.</small></div>`;
}

// The file the reviewer supplied for this report, and how far it has got. Until
// retrieval runs the report has no entry of its own, so without this line the
// page said "Not attempted" about a paper the reviewer had just handed over.
function suppliedLine(supplied) {
  if (!supplied) return "";
  const p = supplied.progress || {};
  const ready = ((app.phases || {}).phases || []).find((r) => r.status === "READY");
  const waiting = ["not_read", "awaiting_screening", "read", "assessed"].includes(p.step);
  return `<p>Your file <b>${esc(supplied.filename || "")}</b>: <span class="${waiting ? "ground warn" : "ground ok"}">${esc(p.label || "")}</span>
    ${waiting && ready ? `<br><small class="muted">Nothing reads it until the agents run — next: run <b>${esc(ready.label)}</b>.</small>` : ""}</p>`;
}

function uploadFullText(id) {
  return `<form id="uploadForm" data-id="${esc(id)}" style="margin-top:.6rem">
    <div class="field"><label for="upFile">Upload the full text (PDF, text, HTML or XML)</label>
      <input type="file" id="upFile" accept=".pdf,.txt,.html,.xml,application/pdf,text/plain" required></div>
    <div class="muted" id="upChosen">No file chosen yet.</div>
    <div class="field"><label for="upNote">Where did you get it? (recorded in the audit trail)</label>
      <input type="text" id="upNote" placeholder="publisher site via institutional access; sent by the author"></div>
    <button class="btn-sm" id="upSubmit">Attach full text</button>
    <small class="muted">Stored with its file fingerprint (SHA-256) and linked to this record by DOI or PMID where available.</small></form>`;
}
function bindUpload() {
  const f = $("#uploadForm"); if (!f) return;
  const input = $("#upFile"); const chosen = $("#upChosen");
  if (input) input.onchange = () => {
    const file = input.files && input.files[0];
    // Saying which file is held, because the only other evidence a selection
    // survived was the upload succeeding.
    chosen.textContent = file ? `${file.name} — ${(file.size / 1024).toFixed(0)}kB, not uploaded yet`
                              : "No file chosen yet.";
    chosen.classList.toggle("ground", !!file);
    chosen.classList.toggle("ok", !!file);
  };
  f.onsubmit = async (e) => {
    e.preventDefault();
    const file = $("#upFile").files[0];
    if (!file) return toast("Choose a file first", true);
    try {
      // In pieces, like the bulk upload: no size limit. The document is read
      // for what it says it is and kept beside this record as a comparison.
      const r = await uploadFile(file, { record_id: f.dataset.id, note: $("#upNote").value },
        (p) => { if (chosen) chosen.textContent = `${file.name} — uploading ${Math.round(p * 100)}%`; });
      const said = (r.details || {}).title ? ` — it says it is “${r.details.title}”` : "";
      // While the agents run, the server queues it for their next step rather than attaching it now.
      const verb = r.queued_for ? "Queued" : "Attached";
      const next = r.queued_for ? "the agents are running, and attach it before their next step" : "run the agents to assess it";
      if (chosen) chosen.textContent = `${verb} ${file.name} (${(r.bytes / 1024).toFixed(0)}kB)${said}`;
      toast(`${verb} ${file.name} (${(r.bytes / 1024).toFixed(0)}kB) — ${next}`);
      await refresh(true);
    } catch (err) { toast(err.message, true); }
  };
}
function bindRecord() {
  bindUpload();
  const retry = $("#retryRetrieval");
  if (retry) retry.onclick = async () => {
    // Read the id before awaiting: a background poll can rebuild the panel
    // while the dialog is open, which detaches this button.
    const recordId = retry.dataset.id;
    const note = await askText({ title: "Retry retrieval", label: "Why are you retrying?",
                                 message: "Recorded in this record's audit trail.", confirmText: "Retry" });
    if (note === null) return;
    try { await post("/api/retrieve", { record_id: recordId, note }); toast("Retrieval withdrawn; run the agents to try again"); await refresh(true); }
    catch (err) { toast(err.message, true); }
  };
  document.querySelectorAll(".dupBtn").forEach((b) => (b.onclick = async () => {
    const { key, res } = b.dataset;
    const note = await askText({ title: "Resolve duplicate", label: "Note (optional)",
                                 required: false, confirmText: "Resolve" });
    if (note === null) return;
    try { await post("/api/duplicates", { record_key: key, resolution: res, note }); toast("Resolved"); await refresh(true); }
    catch (err) { toast(err.message, true); }
  }));
  bindEventRows();
}


// The latest few in view, the earlier ones a click away: a record that has been
// through every phase has more events than the chain beside it has steps.
function recordEvents(events, id) {
  const list = events || [];
  if (list.length <= 6) return eventRows(list, { currentRecord: id });
  const recent = list.slice(-5); const earlier = list.slice(0, -5);
  return fold("record.events", `${n(earlier.length)} earlier entr${earlier.length === 1 ? "y" : "ies"}`,
    eventRows(earlier, { currentRecord: id })) + eventRows(recent, { currentRecord: id });
}

// What was extracted, in the form the review extracts: fields, the comparison structure, or both.
function extractedLine(fields, extraction) {
  const results = ((extraction.structured || {}).results || []).length;
  const parts = [];
  if (fields.length || !results) parts.push(`${esc(n(fields.length))} field${fields.length === 1 ? "" : "s"} extracted`);
  const rows = rowTotal(extraction);
  if (rows) parts.push(`${esc(n(rows))} row${rows === 1 ? "" : "s"} of repeating fields`);
  if (results) parts.push(`${esc(n(results))} result${results === 1 ? "" : "s"} in the comparison structure`);
  return parts.join(" · ");
}

export { identifierLinks, viewRecord, relationalTable, uploadFullText, bindUpload, bindRecord };
