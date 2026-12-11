import { api, post } from "../api.js";
import { askConfirm } from "../components/dialog.js";
import { $, esc, label, toast } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* Full texts the reviewer uploads. Each file is sent in pieces (no size
 * limit), stored, and read for what it says it is -- DOI, title, authors,
 * year, journal, abstract. Only then is it rechecked against the review: a
 * document that names a report sought for full text is attached to it, and
 * one that does not waits here, with what was read from it, for the reviewer
 * to attach. Nothing is matched on file names or against the searches. */

const CHUNK_BYTES = 4 * 1024 * 1024;

// Held here, not in the DOM: the stage is rebuilt by background polls, and a
// batch in progress must not vanish with it.
const bulk = { rows: [], busy: false, note: "", listing: null };

function base64Of(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return btoa(binary);
}

function uploadId() {
  const random = globalThis.crypto && crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;
  return `up-${random}`.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 60);
}

/** Send ``file`` in pieces, then finish it; ``extra`` goes with the finish (note, record_id). */
async function uploadFile(file, extra = {}, onProgress = () => {}) {
  const id = uploadId();
  const size = file.size || 0;
  let index = 0;
  for (let start = 0; start < size || index === 0; start += CHUNK_BYTES) {
    const bytes = new Uint8Array(await file.slice(start, start + CHUNK_BYTES).arrayBuffer());
    await post("/api/upload-chunk", { upload_id: id, index, content_base64: base64Of(bytes) });
    index += 1;
    onProgress(Math.min(1, (start + CHUNK_BYTES) / Math.max(size, 1)));
  }
  return post("/api/fulltext-upload", { upload_id: id, filename: file.name, content_type: file.type, ...extra });
}

const FILE_TYPES = /\.(pdf|txt|html?|xml)$/i;

function extracted(d) {
  if (!d) return "";
  const authors = d.authors && d.authors.length
    ? d.authors.slice(0, 3).join("; ") + (d.authors.length > 3 ? " et al." : "") : "";
  const bits = [d.doi ? `<code>${esc(d.doi)}</code>` : "", esc(authors), esc(d.year || ""),
    d.journal ? `<i>${esc(d.journal)}</i>` : ""].filter(Boolean).join(" · ");
  return `<b>${esc(d.title || "(no title found)")}</b><br><small>${bits}</small>
    ${d.abstract ? `<details><summary>Abstract</summary><div class="abstract">${esc(d.abstract)}</div></details>` : ""}
    ${(d.missing || []).length ? `<br><small class="muted">Not found in the document: ${esc(d.missing.join(", "))}</small>` : ""}`;
}

// What was chosen in a row's list, by document. Kept here because the stage is
// rebuilt by polls, and a choice read back from a rebuilt <select> is empty --
// which is how "Choose the report first" answered a reviewer who had chosen.
const choices = {};

function reportPicker(entry, options) {
  const chosen = choices[entry.sha256] ?? (options[0] || {}).record_id ?? "";
  choices[entry.sha256] = chosen;
  return `<select class="assignPick" data-sha="${esc(entry.sha256)}">${options.map((o) => `<option value="${esc(o.record_id)}"
    ${o.record_id === chosen ? "selected" : ""}>${esc(o.title || o.record_id)}</option>`).join("")}</select>
    <button class="btn-sm assignBtn" data-sha="${esc(entry.sha256)}">Attach</button>`;
}

// How far the pipeline has got with an attached document, from the server, and
// what attaching it withdrew. Both were missing: an upload read "attached" and
// then said nothing, and the synthesis it withdrew went without a word.
const DONE_STEPS = new Set(["extracted", "decided", "excluded_at_screening", "not_assessable", "superseded"]);

function progressLine(entry) {
  const p = entry.progress;
  const withdrew = entry.withdrew || [];
  return `${p ? `<div><small class="${DONE_STEPS.has(p.step) ? "ground ok" : "ground warn"}">${esc(p.label)}</small></div>` : ""}
    ${withdrew.length ? `<details><summary>This upload withdrew ${withdrew.length} thing${withdrew.length === 1 ? "" : "s"}</summary>
      <ul class="plain">${withdrew.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>
      <small class="muted">Kept in the audit trail; the agents rebuild them from the reports as they now stand.</small></details>` : ""}`;
}

function outcome(entry, reports) {
  const r = entry.recheck || {};
  const titleOf = (id) => (reports.find((x) => x.record_id === id) || {}).title || id;
  if (!entry.attached_to && r.status === "would_replace") {
    // A linking rule does not replace a copy someone's decision stands on: the
    // reviewer does, knowingly.
    return `<span class="ground warn">would replace a copy</span> <small class="muted">${esc(r.reason || "")}</small>
      <div><button class="btn-sm replaceBtn" data-sha="${esc(entry.sha256)}" data-id="${esc(r.record_id || "")}">Replace its copy</button></div>`;
  }
  if (!entry.attached_to && entry.queued_for) {
    return `<span class="ground warn">queued</span> for ${esc(titleOf(entry.queued_for))}
      <small class="muted">\u2014 the agents are running; it is attached before their next step</small>`;
  }
  if (entry.attached_to && r.status === "added") {
    return `<span class="ground ok">added to the review</span> as a new record, identified by another method
      <small class="muted">— screened on its abstract, then assessed on this full text</small>${progressLine(entry)}`;
  }
  if (entry.attached_to) {
    return `<span class="ground ok">attached</span> to ${esc(titleOf(entry.attached_to))}
      <small class="muted">${r.chosen_by_reviewer ? "(your choice)" : `(by its ${esc(r.method || "")})`}</small>${progressLine(entry)}`;
  }
  const why = `<span class="ground bad">${esc((r.status || "not attached").replace(/_/g, " "))}</span>
    <small class="muted">${esc(r.reason || "")}</small>`;
  const candidates = (r.candidates || []).filter((c) => c.sought !== false);
  if (candidates.length) return `${why}<div>${reportPicker(entry, candidates)}</div>`;
  if (r.status === "not_sought" && (r.candidates || []).length) {
    return `${why}<div><a href="#record/${encodeURIComponent(r.candidates[0].record_id)}">Open that record</a>
      <small class="muted">to revise its title/abstract decision, then upload again</small></div>`;
  }
  // Nothing in the review is this paper: it can become a record of its own. A
  // document with no readable title can still go to a report still missing one.
  const missing = reports.filter((x) => !["has_full_text", "decided"].includes(x.standing));
  return `${why}<div><button class="btn-sm addRecordBtn" data-sha="${esc(entry.sha256)}">Add to the review as a new record</button>
    ${missing.length ? `<details><summary>…or attach it to a report still without a full text</summary>${reportPicker(entry, missing)}</details>` : ""}</div>`;
}

function bulkImportCard(listing) {
  if (listing) bulk.listing = listing;
  const { uploads = [], reports = [] } = bulk.listing || {};
  // A completed review refuses every attachment; say so before files are chosen, not per row after.
  const closed = (app.overview || {}).status === "completed";
  // A batch can add records, which would reopen deduplication and screening
  // under a running review: the server refuses it until the run pauses.
  const running = !!(app.overview || {}).agent_running;
  const inBatch = new Set(bulk.rows.map((r) => r.entry && r.entry.sha256).filter(Boolean));
  // Every upload stays listed, not only the unattached: after a reload the card
  // was the one place an upload vanished from. The server's copy of an entry
  // carries its progress, so it wins over the one the upload answered with.
  const byHash = new Map(uploads.map((u) => [u.sha256, u]));
  const current = (entry) => (entry && byHash.get(entry.sha256)) || entry;
  const earlier = uploads.filter((u) => !inBatch.has(u.sha256));
  const waiting = uploads.filter((u) => !u.attached_to);
  const next = (bulk.listing || {}).next_phase;
  // Which waiting uploads can become records is the server's answer, not this page's.
  const addable = (bulk.listing || {}).addable || [];
  const row = (name, entry, state) => `<tr><td>${esc(name)}</td><td>${entry ? extracted(entry.details) : state}</td>
    <td>${entry ? outcome(entry, reports) : ""}</td></tr>`;
  return `<div class="card" id="bulkCard"><div class="card-head"><h2>Upload full texts</h2>
      ${waiting.length ? `<span class="muted">${waiting.length} waiting to be attached</span>` : ""}</div>
    <p class="muted">Upload the PDFs you have, one or a whole folder, of any size. Each is read for its DOI, title,
      authors, year, journal and abstract. A paper that is a report sought here is attached to it; a paper that is
      not in the review yet is added as a new record, identified by another method, and screened and assessed on
      what it says. Anything else is listed below with the reason.</p>
    ${closed ? `<div class="notice warn"><span>This review is completed and signed off, so no full text can be attached:
      it would change what was approved. Declare a new configuration version on
      <a href="#stage/planning">Protocol &amp; criteria</a> first. Nothing already decided is withdrawn, and the
      attached files are then retrieved, assessed and extracted.</span></div>` : ""}
    <div class="field"><label for="bulkNote">Where did they come from? (recorded in the audit trail for every file)</label>
      <input type="text" id="bulkNote" value="${esc(bulk.note)}" placeholder="publisher sites via university library access"></div>
    <div class="field"><label for="bulkFiles">Files</label>
      <input type="file" id="bulkFiles" multiple accept=".pdf,.txt,.html,.xml,application/pdf,text/plain" ${bulk.busy || closed || running ? "disabled" : ""}></div>
    <div class="field"><label for="bulkFolder">…or a whole folder</label>
      <input type="file" id="bulkFolder" webkitdirectory multiple ${bulk.busy || closed || running ? "disabled" : ""}></div>
    ${running && !closed ? `<div class="notice warn"><span>The agents are running. An upload can add records, so it waits until
      you pause the run; to give one paper its PDF now, use <a href="#stage/retrieval">Full-text retrieval</a>.</span></div>` : ""}
    ${next ? `<div class="notice warn"><span><b>Nothing reads an upload until the agents run.</b> Next: run
      <b>${esc(next.label)}</b>${next.key === "retrieval" ? " — it retrieves every uploaded paper, then assesses and extracts each"
        : " — a paper added as a new record is deduplicated and screened before its full text is read"}.</span></div>` : ""}
    ${bulk.rows.length || earlier.length ? `<div class="table-wrap"><table><thead><tr><th>File</th><th>What it says it is</th><th>Where it went</th></tr></thead><tbody>
      ${bulk.rows.map((r) => row(r.file.name, current(r.entry), r.error ? `<span class="ground bad">${esc(r.error)}</span>`
        : `<span class="muted">uploading ${Math.round((r.progress || 0) * 100)}%…</span>`)).join("")}
      ${earlier.map((u) => row(u.filename || u.sha256.slice(0, 12), u)).join("")}
      </tbody></table></div>
      ${addable.length > 1 && !bulk.busy && !closed ? `<button class="btn-sm" id="addAllBtn">Add all ${addable.length} as new records</button>` : ""}
      ${bulk.rows.length && !bulk.busy ? '<button class="btn-sm" id="bulkClear">Clear these files</button>' : ""}` : ""}</div>`;
}

function redraw() {
  const card = $("#bulkCard"); if (!card) return;
  card.outerHTML = bulkImportCard();
  bindBulkImport();
}

async function uploadAll(files) {
  const chosen = [...files].filter((f) => FILE_TYPES.test(f.name));
  if (!chosen.length) return toast("None of those are PDF, text, HTML or XML files", true);
  bulk.busy = true;
  bulk.rows = chosen.map((file) => ({ file, entry: null, progress: 0 }));
  redraw();
  for (const row of bulk.rows) {
    try {
      row.entry = await uploadFile(row.file, { note: bulk.note }, (p) => { row.progress = p; redraw(); });
    } catch (err) { row.error = err.message; }
    redraw();
  }
  bulk.busy = false;
  const attached = bulk.rows.filter((r) => r.entry && r.entry.attached_to).length;
  toast(`${attached} of ${bulk.rows.length} attached to their reports — run the agents to assess them`);
  await refresh(true);
}

function replaceEntry(entry) {
  // An upload acted on here stays in view with its outcome, rather than
  // leaving the waiting list without a word.
  if (!bulk.rows.some((r) => r.entry && r.entry.sha256 === entry.sha256)) {
    bulk.rows.push({ file: { name: entry.filename || entry.sha256.slice(0, 12) }, entry });
  }
  bulk.rows.forEach((r) => { if (r.entry && r.entry.sha256 === entry.sha256) r.entry = entry; });
  const listed = (bulk.listing || {}).uploads || [];
  listed.forEach((u, i) => { if (u.sha256 === entry.sha256) listed[i] = entry; });
}

async function addAsRecords(shas) {
  bulk.busy = true; redraw();
  let added = 0; const refused = [];
  for (const sha of shas) {
    try { replaceEntry(await post("/api/fulltext-add-record", { sha256: sha })); added += 1; }
    catch (err) { refused.push(err.message); }
    redraw();
  }
  bulk.busy = false;
  toast(`${added} added to the review as new records${refused.length ? `; ${refused.length} not: ${refused[0]}` : ""}`
    + " — run the agents to screen and assess them", refused.length > 0);
  await refresh(true);
}

/** Add every waiting upload as a record, confirmed against what the server says that is.
 *
 * The server holds the preview; the confirmation names exactly what it holds,
 * and the add refuses anything the preview did not list. A document attached
 * in another tab since the page was drawn is not added with this one's click. */
async function addPreviewedRecords() {
  let preview;
  try { preview = await post("/api/fulltext-add-records/preview", {}); } catch (err) { return toast(err.message, true); }
  const docs = preview.uploads || [];
  if (!docs.length) { toast("No uploaded document is waiting to be added"); return refresh(true); }
  const named = docs.slice(0, 5).map((d) => d.title || d.filename || d.sha256.slice(0, 12));
  const ok = await askConfirm({ title: `Add ${docs.length} document${docs.length === 1 ? "" : "s"} as new records?`,
    confirmText: `Add ${docs.length}`,
    message: `Each becomes a record identified by another method, screened on its abstract and assessed on its full text: `
      + `${named.join("; ")}${docs.length > named.length ? `; and ${docs.length - named.length} more` : ""}.` });
  if (!ok) return;
  bulk.busy = true; redraw();
  try {
    const done = await post("/api/fulltext-add-records", { preview_id: preview.preview_id,
                                                           selected: docs.map((d) => d.sha256) });
    (done.added || []).forEach(replaceEntry);
    const skipped = done.skipped || [];
    toast(`${(done.added || []).length} added to the review as new records`
      + `${skipped.length ? `; ${skipped.length} not: ${skipped[0].reason}` : ""} — run the agents to screen and assess them`,
      skipped.length > 0);
  } catch (err) { toast(err.message, true); }
  bulk.busy = false;
  await refresh(true);
}

async function assign(sha, recordId) {
  if (!recordId) return toast("Choose the report first", true);
  try {
    replaceEntry(await post("/api/fulltext-assign", { sha256: sha, record_id: recordId, note: bulk.note }));
    toast("Attached — run the agents to assess it");
    await refresh(true);
  } catch (err) { toast(err.message, true); }
}

function bindBulkImport() {
  const note = $("#bulkNote"); if (!note) return;
  note.oninput = () => { bulk.note = note.value; };
  for (const id of ["#bulkFiles", "#bulkFolder"]) {
    const input = $(id); if (input) input.onchange = () => input.files && input.files.length && uploadAll(input.files);
  }
  document.querySelectorAll(".assignPick").forEach((s) => (s.onchange = () => { choices[s.dataset.sha] = s.value; }));
  document.querySelectorAll(".assignBtn").forEach((b) => (b.onclick = () => assign(b.dataset.sha, choices[b.dataset.sha])));
  document.querySelectorAll(".addRecordBtn").forEach((b) => (b.onclick = () => addAsRecords([b.dataset.sha])));
  document.querySelectorAll(".replaceBtn").forEach((b) => (b.onclick = async () => {
    const { sha, id } = b.dataset;
    const ok = await askConfirm({ title: "Replace this report's copy?", confirmText: "Replace",
      message: "The eligibility decision made on its current copy, and the extraction and risk of bias built on it, "
        + "are withdrawn (kept in the audit trail), and the report is read and assessed again from this file." });
    if (ok) assign(sha, id);
  }));
  const all = $("#addAllBtn");
  if (all) all.onclick = addPreviewedRecords;
  const clear = $("#bulkClear"); if (clear) clear.onclick = () => { bulk.rows = []; redraw(); };
}

// One paper, chosen by its title: the report a reviewer has the PDF for. Held
// here, not in the DOM, so a background poll does not lose the choice or the
// upload in flight. It stays open while the agents run: giving one report its
// file does not pause the review (the server orders it against the run).
const single = { chosen: "", busy: false, progress: 0, last: null };


/** The retrieval page's upload: a paper retrieval could not get, picked by its title, then its file. */
function reportUploadCard(listing) {
  const reports = (listing && listing.reports) || [];
  if (!reports.length) return "";
  // Only the papers retrieval tried and could not get: those are what a
  // reviewer comes here to supply. A paper not reached yet may still be
  // fetched, and one with a full text is replaced from its own record page.
  const missing = reports.filter((r) => r.standing === "not_retrieved");
  if (!missing.some((r) => r.record_id === single.chosen)) single.chosen = (missing[0] || {}).record_id || "";
  const notTried = listing.reports_not_tried || 0;
  const closed = (app.overview || {}).status === "completed";
  const option = (r) => `<option value="${esc(r.record_id)}" ${r.record_id === single.chosen ? "selected" : ""}>${esc(r.title || r.record_id)}</option>`;
  // The outcome of this visit's upload, not a notice that outlives it.
  const last = single.last && Date.now() - single.last.at < 60000 ? single.last : null;
  const notice = last ? `<div class="notice ${last.error ? "fail" : "ok"}"><span>${last.error ? esc(last.error)
    : last.queued ? `Queued for <b>${esc(last.title)}</b> \u2014 the agents are running, and it is attached before their next step.`
    : `Attached to <b>${esc(last.title)}</b> \u2014 the agents read it next.`}
    ${(last.withdrew || []).length ? `<br><small>Withdrawn (kept in the audit trail): ${last.withdrew.map(esc).join("; ")}</small>` : ""}</span></div>` : "";
  const decided = listing.reports_missing_decided || 0;
  const later = [notTried ? `Retrieval has not reached ${notTried} paper${notTried === 1 ? "" : "s"} yet; any it cannot get will be listed here.` : "",
    decided ? `${decided} more ${decided === 1 ? "is" : "are"} missing but already carr${decided === 1 ? "ies" : "y"} your eligibility decision; revise it on the paper's record to supply one.` : ""]
    .filter(Boolean).join(" ");
  const head = `<div class="card" id="reportUploadCard"><div class="card-head"><h2>Upload a paper's full text</h2>
      <span class="muted">${missing.length ? `${missing.length} not retrieved` : "none to supply"}</span></div>`;
  if (!missing.length) {
    return `${head}<p class="muted">No paper is waiting for its full text. ${esc(later)}</p>${notice}</div>`;
  }
  return `${head}
    <p class="muted">These papers could not be retrieved. Choose one by its title, open its article to download the
      PDF, and give it the file: it goes to that paper and no other, and the agents read it next. The review keeps
      running while you do this. ${esc(later)}</p>
    <div class="row report-upload">
      <div class="field grow"><label for="reportPick">Paper</label>
        <select id="reportPick" ${single.busy || closed ? "disabled" : ""}>${missing.map(option).join("")}</select></div>
      <div class="field"><label for="reportFile">PDF</label>
        <input type="file" id="reportFile" accept=".pdf,.txt,.html,.xml,application/pdf,text/plain" ${single.busy || closed ? "disabled" : ""}></div>
    </div>
    ${articleLink(missing.find((r) => r.record_id === single.chosen))}
    ${single.busy ? `<small class="muted">uploading ${Math.round(single.progress * 100)}%\u2026</small>` : ""}
    ${notice}</div>`;
}

// Which paper is chosen, followed at the document, once: a handler on the
// <select> itself is only as good as the last rebind, and the page is rebuilt
// by background polls.
function followChoice(e) {
  const pick = e.target;
  if (!pick || pick.id !== "reportPick") return;
  single.chosen = pick.value;
  const box = $("#reportLink");
  if (box) box.outerHTML = articleLink(((current(null) || {}).reports || []).find((r) => r.record_id === single.chosen));
}
if (typeof document !== "undefined" && document.addEventListener) {
  document.addEventListener("change", followChoice);
  document.addEventListener("input", followChoice);
}

/** The chosen paper, and where to open it to download it: the server's link, never one built here. */
function articleLink(report) {
  if (!report) return "";
  const link = report.link
    ? `<a href="${esc(report.link)}" target="_blank" rel="noopener noreferrer">${esc(report.link_label || report.link)} \u2197</a>
       <small class="muted">\u2014 opens the article; download the PDF there, then choose it above</small>`
    : `<small class="muted">no DOI or PubMed ID recorded \u2014 search for the title at the publisher</small>`;
  return `<div class="report-link" id="reportLink"><b>${esc(report.title || report.record_id)}</b><br>${link}</div>`;
}

// The listing as the page now holds it: a background refresh during an upload
// replaces app.uploads, and redrawing from the one bound earlier would put the
// old standings back on screen.
const current = (fallback) => app.uploads || fallback;

function redrawSingle(listing) {
  const card = $("#reportUploadCard"); if (!card) return;
  card.outerHTML = reportUploadCard(current(listing));
  bindReportUpload(current(listing));
}

function bindReportUpload(listing) {
  const pick = $("#reportPick"); const file = $("#reportFile");
  if (!pick || !file) return;
  file.onchange = async () => {
    const chosen = file.files && file.files[0]; if (!chosen) return;
    if (!single.chosen) return;
    const report = ((current(listing) || {}).reports || []).find((r) => r.record_id === single.chosen) || {};
    single.busy = true; single.progress = 0; single.last = null; redrawSingle(listing);
    try {
      const done = await uploadFile(chosen, { record_id: single.chosen }, (p) => { single.progress = p; redrawSingle(listing); });
      single.last = { title: report.title || single.chosen, queued: !!(done && done.queued_for),
                      withdrew: (done && done.withdrew) || [], at: Date.now() };
    } catch (err) { single.last = { error: err.message, at: Date.now() }; }
    single.busy = false;
    await refresh(true);
  };
}

export { uploadFile, bulkImportCard, bindBulkImport, uploadAll, addAsRecords, reportUploadCard, bindReportUpload, followChoice };
