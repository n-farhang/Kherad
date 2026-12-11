import { api } from "../api.js";
import { $, esc, n, label, pill } from "../dom.js";

/* The search sources and whether each is reachable. */

function sourceRow(s) {
  const state = s.live ? (s.ready ? "completed" : "needs_verification") : "pending";
  const label = s.live ? (s.ready ? "searchable from here" : `needs ${s.key}`) : "import only";
  return `<div class="src">
    <div class="src-head"><b>${esc(s.label)}</b> ${pill(state, label)}
      <span class="muted">${s.records ? `${esc(s.records)} record(s) from ${esc(s.runs)} run(s)` : "nothing imported yet"}</span></div>
    ${s.note ? `<div class="muted">${esc(s.note)}</div>` : ""}
    <form class="importForm" data-source="${esc(s.name)}" data-protocol-query="${esc(s.query || "")}">
      <div class="src-step"><span class="src-step-n">1</span>
        <div class="src-step-body">
          <label for="q-${esc(s.name)}">Run this query in ${esc(s.label)}</label>
          <textarea class="impQuery" id="q-${esc(s.name)}" rows="3"
            placeholder="the Boolean query you run in this database">${esc(s.query || "")}</textarea>
          <div class="form-foot">
            ${s.live && s.ready
              ? `<button type="button" class="btn-sm btn-primary runQ" data-q="${esc(s.name)}">Search ${esc(s.label)} now</button>` : ""}
            <button type="button" class="btn-sm copyQ" data-q="${esc(s.name)}">Copy query</button>
            <small class="muted">${s.live && s.ready
              ? "This database can be searched from here, so step 2 is only needed if you would rather run it yourself."
              : "Adapt it to this database's syntax if you need to."}
              Whatever is here when you search or import is recorded as the query that produced those records.</small>
          </div>
        </div></div>
      <div class="src-step"><span class="src-step-n">2</span>
        <div class="src-step-body">
          <label>Import what the search returned</label>
          <div class="row">
            <input type="file" class="impFile" accept=".ris,.nbib,.bib,.csv,.tsv,.txt">
            <select class="impFormat"><option value="auto">detect format</option><option value="ris">RIS</option><option value="bibtex">BibTeX</option><option value="medline">PubMed / MEDLINE (.nbib, .txt)</option><option value="delimited">CSV / TSV</option></select>
            <input type="date" class="impDate" value="${esc(s.protocol_date || "")}" title="the date you ran the query">
            <button class="btn-sm">Import results</button>
          </div>
          <small class="muted">The file the database exported: RIS, NBIB, BibTeX or CSV. These are the search's
            results, not the search itself.</small>
        </div></div>
      <div class="impResult"></div>
    </form>
  </div>`;
}

async function loadSources() {
  // An older server process does not serve /api/sources. Degrade to the
  // protocol's own source list rather than failing the whole view.
  try { return await api("/api/sources"); }
  catch (err) { return { sources: null, error: err.message }; }
}

export { sourceRow, loadSources };
