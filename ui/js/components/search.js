import { api, post } from "../api.js";
import { $, esc, n, fmtTs, label, toast, pill, badge } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* The incremental-search cards: new search, batch history, hand search. */

// A review is searched again months after it was first searched. The form is
// the same shape for both ways that happens — a database query re-run, a
// paper someone sent you — because the review treats them the same way: a
// dated batch whose records join the pool it already holds.
function newSearchCard() {
  const t = app.batches || {};
  const confirmed = t.search_confirmed;
  const sources = ((app.sources && app.sources.sources) || []);
  const live = sources.filter((r) => r.live && r.ready);
  const summary = app.lastSearch;
  return `<div class="card"><div class="card-head"><h2>New search / update search</h2>
      ${pill("pending", `${(t.batches || []).length} search${(t.batches || []).length === 1 ? "" : "es"} so far`)}</div>
    <p class="muted">Runs another search on this review. Everything already screened, assessed or extracted stays exactly as it is;
      only papers no previous search found enter the review.</p>
    ${confirmed ? `<div class="notice warn"><span>The search has been confirmed once. An update re-opens that confirmation,
      because the claim about what was searched will have changed.</span></div>` : ""}
    <form id="newSearchForm">
      <div class="field"><label>Kind of search</label>
        <div class="choices">
          <label class="choice c-include"><input type="radio" name="nsKind" value="systematic" checked>
            <b>Systematic</b> — run a database query again</label>
          <label class="choice"><input type="radio" name="nsKind" value="manual">
            <b>Manual</b> — a paper found by hand, citation chasing or a colleague</label>
        </div></div>
      <div id="nsSystematic">
        <div class="row">
          <div class="field"><label for="nsSource">Database</label>
            <select id="nsSource">${live.map((r) => `<option value="${esc(r.name)}">${esc(r.label || r.name)}</option>`).join("")
              || `<option value="">no database with an API is selected</option>`}</select></div>
          <div class="field"><label for="nsFrom">Published from</label><input type="date" id="nsFrom"></div>
          <div class="field"><label for="nsTo">to</label><input type="date" id="nsTo"></div>
        </div>
        <div class="field"><label for="nsQuery">Query / strategy (blank uses the protocol query for that database)</label>
          <input type="text" id="nsQuery" placeholder="leave blank to re-run the protocol query"></div>
        ${live.length ? "" : `<div class="notice warn"><span>None of the protocol's databases can be searched over an API here.
          Export the results and use the per-database import above — it starts a search run in exactly the same way.</span></div>`}
      </div>
      <div id="nsManual" hidden>
        <div class="field"><label for="nsIds">DOIs or PubMed IDs (one per line)</label>
          <textarea id="nsIds" rows="3" placeholder="10.1000/example&#10;39123456"></textarea></div>
        <div class="field"><label for="nsMethod">How were they identified?</label>
          <select id="nsMethod"><option value="hand_search">Hand searching</option>
            <option value="citation_chasing">Citation searching (reference lists or citing articles)</option>
            <option value="other_method">Another method</option></select></div>
      </div>
      <div class="field"><label for="nsNote">Note (why this search, what changed)</label>
        <input type="text" id="nsNote" placeholder="annual update; reference list of Alvarez 2023"></div>
      <button class="btn-primary">Run this search</button>
      <div id="nsResult" style="margin-top:.7rem">${summary ? searchSummary(summary) : ""}</div>
    </form></div>`;
}
// The six numbers a researcher needs after an update: how much came back, how
// much of it the review had already seen, and how much work it just created.

function searchSummary(s) {
  const rows = [["Previous candidate records", s.previous_records], ["New retrieved records", s.retrieved],
                ["Duplicates", s.duplicates], ["New unique papers", s.new_unique],
                ["Already processed", s.already_processed], ["New papers requiring screening", s.new_requiring_screening]];
  return `<div class="notice ok"><span>Search recorded as ${s.batch_ids.length} search run${s.batch_ids.length === 1 ? "" : "s"}.</span></div>
    <table class="phase-table"><tbody>${rows.map(([l, v]) =>
      `<tr><td>${esc(l)}</td><td class="num"><b>${esc(n(v || 0))}</b></td></tr>`).join("")}</tbody></table>
    ${s.new_unique ? `<small class="muted">The synthesis and the PRISMA report now describe an evidence base that has changed;
      they are marked for re-running in the run controls.</small>`
      : `<small class="muted">Nothing new: every record this search returned was already in the review, and nothing in later steps changed.</small>`}`;
}

function batchHistoryCard() {
  const t = app.batches; if (!t || !(t.batches || []).length) return "";
  const rows = t.batches.map((b) => `<tr>
    <td><b>${esc(b.seq)}</b></td>
    <td>${esc(String(b.searched_at || "").replace("T", " ").slice(0, 16))}</td>
    <td>${esc(b.kind === "manual" ? "manual" : "systematic")}<span class="phase-note">${esc(b.method)}</span></td>
    <td>${esc(b.source)}${b.updates_batch ? `<span class="phase-note">updates search run ${esc((t.batches.find((x) => x.batch_id === b.updates_batch) || {}).seq || "?")}</span>` : ""}</td>
    <td><code title="${esc(b.query)}">${esc(String(b.query).slice(0, 60))}${String(b.query).length > 60 ? "…" : ""}</code>
      ${b.note ? `<span class="phase-note">${esc(b.note)}</span>` : ""}</td>
    <td class="num">${esc(n(b.retrieved))}</td><td class="num">${esc(n(b.new_records))}</td>
    <td class="num">${esc(n(b.already_known))}</td>
    <td class="num">${esc(n(b.screened_in))} / ${esc(n(b.included_studies))}</td>
    <td>${b.status === "failed" ? `<span class="badge d-exclude" title="${esc(b.error || "")}">failed</span>` : `<span class="badge j-low">ok</span>`}</td></tr>`).join("");
  return `<div class="card"><div class="card-head"><h2>Search history</h2>
      <span class="muted">${t.batches.length} search run${t.batches.length === 1 ? "" : "s"} · ${esc(n(t.records))} records collected</span></div>
    <div class="table-wrap"><table class="phase-table">
      <thead><tr><th>#</th><th>Date</th><th>Kind</th><th>Source</th><th>Query</th>
        <th class="num">Retrieved</th><th class="num">New</th><th class="num">Already held</th>
        <th class="num">Screened in / included</th><th></th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <small class="muted">Search runs are never overwritten: a search that is run again adds a search run and never rewrites an earlier one.
      "New" counts the records a search run was the first to retrieve, so the columns answer what each search actually contributed
      — including whether a database earned its place in the protocol.</small></div>`;
}
// Covidence shows each import as a row of counts rather than a table cell;
// the numbers are what you check, so they get the room.

function importHistory(history) {
  if (!history.length) return "";
  return `<div class="card"><div class="card-head"><h2>Search &amp; import history</h2><span class="muted">${history.length} run${history.length === 1 ? "" : "s"}</span></div>
    ${history.slice().reverse().map((h) => `<div class="import-run">
      <div class="import-head"><b>${esc(h.source)}</b>
        <span class="muted">${esc(fmtTs(h.searched_at))} · ${esc(h.method === "file_import" ? `import (${h.format || "?"})` : "API")}</span>
        ${h.truncated ? `<span class="pill s-completed_with_warnings"><span class="pill-dot"></span>truncated</span>`
                      : `<span class="pill s-completed"><span class="pill-dot"></span>complete</span>`}</div>
      ${h.query ? `<code class="import-query">${esc(h.query)}</code>` : ""}
      <div class="import-tiles">
        <div class="tile"><div class="v">${esc(n(h.retrieved))}</div><div class="l">Retrieved</div></div>
        <div class="tile"><div class="v">${esc(n(h.new_records))}</div><div class="l">New after removing duplicates</div></div>
        <div class="tile"><div class="v">${esc(n(h.total_available))}</div><div class="l">Available at source</div></div>
        <div class="tile"><div class="v">${esc(n(h.pages))}</div><div class="l">Pages fetched</div></div>
      </div></div>`).join("")}</div>`;
}
// PRISMA 2020 counts records a person found separately from records a query
// returned, so the form asks which method and will not accept "added manually"
// as an account of how it was found.

function handSearchCard() {
  return `<div class="card"><div class="card-head"><h2>Hand search &amp; manual import</h2>
      <span class="muted">papers you found outside the database search</span></div>
    <p class="muted">Counted and reported separately from database searching, and deduplicated against
      it — a paper you found by hand that the search also returned stays one record, identified by both.</p>
    <form id="handSearchForm">
      <div class="field"><label for="hsId">DOI or PubMed ID</label>
        <input type="text" id="hsId" placeholder="10.1136/bmj.n71 · 33782057 · a pubmed.ncbi.nlm.nih.gov link" required></div>
      <div class="field"><label for="hsMethod">How was it identified?</label>
        <select id="hsMethod">
          <option value="hand_search">Hand searching (journals, proceedings, registries)</option>
          <option value="citation_chasing">Citation searching (reference lists or citing articles)</option>
          <option value="other_method">Another method</option>
        </select></div>
      <div class="field"><label for="hsNote">Where exactly did you find it? (required)</label>
        <input type="text" id="hsNote" placeholder="reference list of Smith 2024; hand search of Sleep vol 47" required>
        <small class="muted">Recorded as where this record came from. Someone repeating the review has to be able to retrace it.</small></div>
      <button class="btn-primary">Add record</button></form></div>`;
}

// Citation searching from the included studies over OpenAlex, in two steps: find
// candidates, then send the ones you tick to screening. Mechanical, so no agent
// decides anything here; the filters are dates and work types, reported by reason.
function citationCard(dates = {}) {
  return `<div class="card"><div class="card-head"><h2>Citation searching</h2>
      <span class="muted">reference lists and citing articles of the included studies, via OpenAlex</span></div>
    <p class="muted">Starts from the studies included at full text. Nothing enters the review until you choose
      which candidates go to screening; those are reported under other methods and deduplicated against the search.</p>
    <form id="citationForm">
      <div class="checks"><label><input type="checkbox" name="citeDir" value="backward" checked> Reference lists (backward)</label>
        <label><input type="checkbox" name="citeDir" value="forward"> Citing articles (forward)</label></div>
      <p class="muted">Citing articles are off by default: a study published in the last year or two has few or none yet,
        and a much-cited one has thousands. Turn them on for older included studies.</p>
      <div class="checks"><span>Keep:</span>
        <label><input type="checkbox" name="citeType" value="article" checked> Research articles</label>
        <label><input type="checkbox" name="citeType" value="review"> Reviews</label>
        <label><input type="checkbox" name="citeType" value="preprint"> Preprints</label></div>
      <div class="row"><div class="field"><label for="citeFrom">Published from</label><input type="date" id="citeFrom" value="${esc(dates.from || "")}"></div>
        <div class="field"><label for="citeTo">to</label><input type="date" id="citeTo" value="${esc(dates.to || "")}"></div>
        <div class="field"><label for="citeMax">Citing articles per study, at most</label>
          <input type="number" id="citeMax" min="1" max="2000" value="200"></div>
        <button class="btn-primary">Find candidates</button></div>
      <small class="muted">The dates default to the ones the database search ran under; books, editorials and other
        non-studies are always left out, and every exclusion is counted.</small></form>
    <div id="citationResult" style="margin-top:.6rem"></div></div>`;
}

function candidateRow(c) {
  const found = c.found_by.map((f) => `${f.direction === "backward" ? "cited by" : "cites"} ${esc(f.seed)}`).join("; ");
  return `<li class="candidate"><label><input type="checkbox" name="citeKeep" value="${esc(c.key)}" ${c.in_review ? "checked disabled" : ""}>
      <b>${esc(c.title || "(untitled)")}</b></label>
    <div class="muted">${esc([c.date, c.journal, c.type].filter(Boolean).join(" · "))} · ${found}${c.in_review ? " · <i>already in the review</i>" : ""}</div>
    ${c.abstract ? `<details><summary>Abstract</summary><p>${esc(c.abstract)}</p></details>` : ""}</li>`;
}

function citationPreview(p) {
  const dropped = Object.entries(p.dropped || {}).map(([why, count]) => `${esc(count)} ${esc(why)}`).join(", ");
  const failed = p.failed_seeds.length
    ? `<div class="notice warn"><span>Not found in OpenAlex, so not searched: ${p.failed_seeds.map(esc).join(", ")}</span></div>` : "";
  const capped = p.per_seed.some((s) => s.capped)
    ? `<div class="notice warn"><span>At least one study had more citing articles than the limit; the rest were not fetched.</span></div>` : "";
  return `<p>${esc(n(p.retrieved))} found; ${dropped ? `left out: ${dropped}; ` : ""}<b>${esc(n(p.new))} new candidate(s)</b>${p.already_in_review ? `, ${esc(n(p.already_in_review))} already in the review` : ""}.</p>
    ${failed}${capped}
    ${p.candidates.length ? `<form id="citationImport" data-preview="${esc(p.preview_id)}">
      <p class="muted">Tick the ones worth screening. The rest are recorded as set aside by you, with the search, so it can be repeated.</p>
      <button type="button" class="btn btn-sm" id="citeAll">Tick all new</button>
      <ul class="candidates">${p.candidates.map(candidateRow).join("")}</ul>
      <button class="btn-primary">Send ticked to screening</button></form>` : `<p class="empty">Nothing left to choose from.</p>`}`;
}

function citationImported(r) {
  return `<p><b>${esc(n(r.new_records))} new record(s)</b>${r.screening_reopened ? " sent to screening" : ""};
    ${esc(n(r.set_aside))} set aside. Recorded as citation searching.</p>`;
}

function bindCitationChasing() {
  const f = $("#citationForm"); if (!f) return;
  f.onsubmit = async (e) => {
    e.preventDefault();
    const directions = [...f.querySelectorAll("[name=citeDir]:checked")].map((x) => x.value);
    const types = [...f.querySelectorAll("[name=citeType]:checked")].map((x) => x.value);
    if (!directions.length) { toast("Choose reference lists, citing articles or both", true); return; }
    if (!types.length) { toast("Choose at least one kind of work to keep", true); return; }
    const button = f.querySelector("button.btn-primary"); button.disabled = true; button.textContent = "Searching…";
    try {
      const p = await post("/api/citation-chasing/preview", { directions, include_types: types,
        date_from: $("#citeFrom").value, date_to: $("#citeTo").value, max_citing: Number($("#citeMax").value) });
      $("#citationResult").innerHTML = citationPreview(p);
      bindCitationImport();
    } catch (err) { toast(err.message, true); }
    finally { button.disabled = false; button.textContent = "Find candidates"; }
  };
}

function bindCitationImport() {
  const form = $("#citationImport"); if (!form) return;
  const all = $("#citeAll");
  if (all) all.onclick = () => form.querySelectorAll("[name=citeKeep]:not(:disabled)").forEach((x) => { x.checked = true; });
  form.onsubmit = async (e) => {
    e.preventDefault();
    const selected = [...form.querySelectorAll("[name=citeKeep]:checked:not(:disabled)")].map((x) => x.value);
    try {
      const r = await post("/api/citation-chasing/import", { preview_id: form.dataset.preview, selected });
      $("#citationResult").innerHTML = citationImported(r);
      toast(`Citation searching: ${r.new_records} record(s) sent to screening`);
      await refresh(true);
    } catch (err) { toast(err.message, true); }
  };
}

function bindHandSearch() {
  const f = $("#handSearchForm"); if (!f) return;
  f.onsubmit = async (e) => {
    e.preventDefault();
    try {
      const r = await post("/api/hand-search", { identifier: $("#hsId").value,
        method: $("#hsMethod").value, note: $("#hsNote").value });
      // "already identified by the search" rather than "duplicate": the reviewer
      // did find it, and the review now records that both methods did.
      toast(r.new_record ? `Added: ${r.title}`
            : `${r.title} — already identified by the database search; also recorded as found by ${r.method_label}`);
      $("#hsId").value = ""; $("#hsNote").value = "";
      await refresh(true);
    } catch (err) { toast(err.message, true); }
  };
}

function bindSearch() {
  bindHandSearch();
  bindCitationChasing();
  bindNewSearch();
  document.querySelectorAll(".copyQ").forEach((b) => (b.onclick = () => {
    // Whatever is in the box, not what the protocol says: the point of the box
    // is that a database sometimes needs the query written differently.
    const box = document.querySelector(`#q-${CSS.escape(b.dataset.q)}`);
    const text = box ? box.value : "";
    if (text && navigator.clipboard) navigator.clipboard.writeText(text).then(() => toast("Query copied"), () => toast("Copy failed", true));
  }));
  const sf = $("#searchForm");
  if (sf) sf.onsubmit = async (e) => {
    e.preventDefault(); const btn = e.target.querySelector("button"); btn.disabled = true;
    $("#searchResult").innerHTML = `<span class="spinner"></span> Searching…`;
    const sources = ((app.sources && app.sources.sources) || []).filter((r) => r.live && r.ready).map((r) => r.name);
    try {
      const r = await post("/api/search", { query: $("#query").value || null, sources,
        date_from: $("#dateFrom").value || null, date_to: $("#dateTo").value || null, max_pages: Number($("#maxPages").value || 50) });
      $("#searchResult").innerHTML = `<div class="notice ok"><span>Imported ${r.retrieved} records (${r.new_records} new).</span></div>`
        + (r.truncated ? `<div class="notice warn"><span>A source returned more results than were imported; raise max pages or narrow the query, otherwise the search is incomplete.</span></div>` : "")
        + (r.failures && r.failures.length ? `<div class="notice fail"><span>${r.failures.map((f) => `${esc(f.source)}: ${esc(f.error)}`).join("<br>")}</span></div>` : "");
      await refresh(true);
    } catch (err) { $("#searchResult").innerHTML = `<div class="notice fail"><span>${esc(err.message)}</span></div>`; }
    btn.disabled = false;
  };
  document.querySelectorAll(".runQ").forEach((b) => (b.onclick = async () => {
    const form = b.closest(".importForm");
    const out = form.querySelector(".impResult");
    const query = (form.querySelector(".impQuery").value || "").trim();
    if (!query) { out.innerHTML = `<div class="notice warn"><span>Type a query first.</span></div>`; return; }
    b.disabled = true;
    out.innerHTML = `<span class="spinner"></span> Searching ${esc(b.dataset.q)}\u2026`;
    try {
      const r = await post("/api/new-search", { kind: "systematic", sources: [b.dataset.q], query,
        date_from: null, date_to: null, update: true, note: "run from the per-database query box" });
      const s = r.summary || {};
      out.innerHTML = `<div class="notice ok"><span>Retrieved <b>${esc(n(s.retrieved))}</b> records;
        <b>${esc(n(s.new_unique))}</b> new after deduplication, ${esc(n(s.already_known))} already in the review.</span></div>`
        + ((r.failures || []).length ? `<div class="notice fail"><span>${r.failures.map((x) => `${esc(x.source)}: ${esc(x.error)}`).join("<br>")}</span></div>` : "");
      await refresh(true);
    } catch (err) { out.innerHTML = `<div class="notice fail"><span>${esc(err.message)}</span></div>`; }
    b.disabled = false;
  }));
  document.querySelectorAll(".importForm").forEach((f) => (f.onsubmit = async (e) => {
    e.preventDefault();
    const out = f.querySelector(".impResult"); const file = f.querySelector(".impFile").files[0];
    if (!file) { out.innerHTML = `<div class="notice warn"><span>Choose an exported file first.</span></div>`; return; }
    const btn = f.querySelector("button"); btn.disabled = true;
    out.innerHTML = `<span class="spinner"></span> Reading ${esc(file.name)}…`;
    try {
      const content = await file.text();
      const query = (f.querySelector(".impQuery").value || "").trim();
      if (!query) { out.innerHTML = `<div class="notice warn"><span>Say which query produced this file; without it
        nobody can repeat the search.</span></div>`; btn.disabled = false; return; }
      const adapted = query !== (f.dataset.protocolQuery || "").trim();
      const r = await post("/api/import", { source: f.dataset.source, content, filename: file.name, query,
        format: f.querySelector(".impFormat").value, searched_at: f.querySelector(".impDate").value || null,
        note: adapted ? "query adapted to this database's syntax" : null });
      out.innerHTML = `<div class="notice ok"><span>Read ${r.parsed} records as ${esc(r.format)};
        <b>${r.summary ? r.summary.new_unique : r.new_records}</b> new after deduplication against everything
        already in the review.</span></div>`
        + (adapted ? `<div class="notice"><span>Recorded as run, and it differs from the protocol query for this
           database. The search history shows both.</span></div>` : "");
      await refresh(true);
    } catch (err) { out.innerHTML = `<div class="notice fail"><span>${esc(err.message)}</span></div>`; }
    btn.disabled = false;
  }));
}

function bindNewSearch() {
  const form = $("#newSearchForm"); if (!form) return;
  const toggle = () => {
    const manual = (document.querySelector("[name=nsKind]:checked") || {}).value === "manual";
    $("#nsManual").hidden = !manual; $("#nsSystematic").hidden = manual;
  };
  form.querySelectorAll("[name=nsKind]").forEach((r) => (r.onchange = toggle));
  toggle();
  form.onsubmit = async (e) => {
    e.preventDefault();
    const button = form.querySelector("button"); button.disabled = true;
    const manual = (document.querySelector("[name=nsKind]:checked") || {}).value === "manual";
    const note = $("#nsNote").value.trim();
    $("#nsResult").innerHTML = `<span class="spinner"></span> Searching…`;
    const body = manual
      ? { kind: "manual", identifiers: $("#nsIds").value.split(/[\n,]+/).map((x) => x.trim()).filter(Boolean),
          method: $("#nsMethod").value, note }
      : { kind: "systematic", sources: [$("#nsSource").value], query: $("#nsQuery").value.trim() || null,
          date_from: $("#nsFrom").value || null, date_to: $("#nsTo").value || null, note, update: true };
    try {
      const result = await post("/api/new-search", body);
      app.lastSearch = result.summary;
      $("#nsResult").innerHTML = searchSummary(result.summary)
        + ((result.failures || []).length ? `<div class="notice fail"><span>${result.failures.map(
            (f) => esc(f.error || `${f.source}: ${f.error}`)).join("<br>")}</span></div>` : "");
      toast(result.summary.new_unique
        ? `${result.summary.new_unique} new paper(s) added; ${result.summary.new_requiring_screening} to screen`
        : "Nothing new: every record was already in the review");
      await refresh(true);
    } catch (err) {
      $("#nsResult").innerHTML = `<div class="notice fail"><span>${esc(err.message)}</span></div>`;
    }
    button.disabled = false;
  };
}

export { newSearchCard, searchSummary, batchHistoryCard, importHistory, handSearchCard, bindHandSearch, bindSearch,
  bindNewSearch, citationCard, citationPreview, citationImported, bindCitationChasing };
