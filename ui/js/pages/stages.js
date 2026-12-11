import { api, post } from "../api.js";
import { bulkImportCard, reportUploadCard } from "../components/bulk_fulltext.js";
import { askChoice, askText } from "../components/dialog.js";
import { newSearchCard, batchHistoryCard, handSearchCard, citationCard } from "../components/search.js";
import { sourceRow } from "../components/sources.js";
import { riskOfBiasTables } from "../components/tables.js";
import { tabbed, paged } from "../components/tabs.js";
import { $, esc, n, label, toast, pill, badge } from "../dom.js";
import { refresh } from "../runtime.js";
import { app, stageOf } from "../state.js";

function stageSearch() {
  const o = app.overview; const sm = stageOf("search").metrics;
  const rows = (app.sources && app.sources.sources) || [];
  const live = rows.filter((r) => r.live && r.ready);
  // One tab per thing a reviewer comes here to do; stacked, the page was the
  // longest in the workspace and the tool you wanted was always further down.
  const batches = (app.batches && app.batches.batches) || [];
  return tabbed("search", [
    // The API search and the databases searched by hand are different jobs, and the second
    // -- a query box and an import per database -- was long enough to bury the first.
    { key: "databases", label: "Search by API", count: live.length, body: `<div class="card"><div class="card-head"><h2>Search the databases that have an API</h2></div>
      ${(app.sources && app.sources.notes) ? `<div class="notice"><span>${esc(app.sources.notes)}</span></div>` : ""}
      <form id="searchForm">
        <div class="field"><label for="query">Override query (optional; blank uses each database's protocol query)</label><input type="text" id="query" placeholder="leave blank to use the protocol queries"></div>
        <div class="row"><div class="field"><label for="dateFrom">Published from</label><input type="date" id="dateFrom" value="${esc((sm.search_dates || {}).from || "")}"></div>
          <div class="field"><label for="dateTo">to</label><input type="date" id="dateTo" value="${esc((sm.search_dates || {}).to || "")}"></div>
          <div class="field"><label for="maxPages">Max pages/source</label><input type="number" id="maxPages" min="1" max="50" value="50"></div>
          <button class="btn-primary" ${live.length ? "" : "disabled"}>Search ${live.length} database${live.length === 1 ? "" : "s"}</button></div>
        ${live.length ? "" : `<p class="muted">No database can be searched from here; use the import controls below.</p>`}</form>
      <div id="searchResult" style="margin-top:.6rem"></div>
      <div class="kv" style="margin-top:.8rem"><dt>Records identified</dt><dd>${esc(n(sm.records_identified))}</dd>
        <dt>Unique records</dt><dd>${esc(n(sm.unique_records))}</dd>
        <dt>Sufficiency</dt><dd>${esc(sm.sufficiency_basis ? label(sm.sufficiency_basis) : "not yet confirmed by reviewer")}</dd></div></div>` },
    { key: "byhand", label: "Searched by hand", count: rows.filter((r) => !(r.live && r.ready)).length, body: `    <div class="card"><div class="card-head"><h2>Databases you search by hand</h2>
        <span class="muted">run the query there, import what it returns</span></div>
      <p class="muted">Two steps per database, kept apart on purpose: the query is what you run, the export file is
        what it produced. The review records both against the same search run, so the search can be repeated.</p>
      ${(app.sources && app.sources.error) ? `<div class="notice warn"><span>This server was started before the per-database search was added. Stop it and run <code>serve</code> again to enable imports.</span></div>` : ""}
      ${rows.map(sourceRow).join("") || `<p class="empty">No databases selected in the protocol.</p>`}</div>` },
    { key: "hand", label: "Hand search & import", body: handSearchCard() },
    { key: "fulltexts", label: "Upload full texts", body: bulkImportCard(app.uploads) },
    { key: "citations", label: "Citation searching", body: citationCard(sm.search_dates || {}) },
    { key: "update", label: "New / update search", body: newSearchCard() },
    batches.length && { key: "history", label: "Search history", count: batches.length, body: batchHistoryCard() },
  ]);
}

async function stageDeduplication() {
  const m = stageOf("deduplication").metrics;
  const detail = await api("/api/records?stage=");
  const rows = detail.records;
  const list = paged("deduplication", rows.map((r) => `<tr class="clickable" data-id="${esc(r.record_id)}"><td>${esc(r.title || r.record_id)}</td><td>${esc(r.year || "")}</td><td>${esc(r.source || "")}</td></tr>`));
  return `<div class="card"><div class="tiles">
      <div class="tile"><div class="v">${esc(n(m.duplicates_removed))}</div><div class="l">Duplicates removed</div><div class="sub">identifier matches, merged automatically</div></div>
      <div class="tile ${m.ambiguous_candidates ? "t-warn" : ""}"><div class="v">${esc(n(m.ambiguous_candidates))}</div><div class="l">Possible duplicates to check</div><div class="sub">title similarity, needs your judgement</div></div>
      <div class="tile"><div class="v">${esc(rows.length)}</div><div class="l">Unique records</div></div>
    </div>
    ${m.ambiguous_candidates ? `<div class="notice verify"><span>Open a record below to compare it with its match and resolve it. Identifier matches (DOI/PMID) were merged without asking.</span></div>` : ""}</div>
    <div class="card"><div class="card-head"><h2>Records after deduplication</h2><a href="#records">Open the full record list &rarr;</a></div>
      <div class="table-wrap"><table><thead><tr><th>Title</th><th>Year</th><th>Source</th></tr></thead><tbody>
      ${list.rows}
      </tbody></table></div>${list.bar}</div>`;
}

// Which routes the review can actually try. Presence of a credential only:
// the value is never sent here, and the point is to answer "why did nothing
// download" without anyone opening the file.

function retrievalRoutesCard() {
  const c = app.credentials; if (!c) return "";
  const routes = c.retrieval_routes || {};
  // Each route's label comes with its availability: the workspace reads both from its configuration.
  const named = (k) => esc((c.route_labels || {})[k] || k);
  const active = Object.keys(routes).filter((k) => routes[k]);
  const off = Object.keys(routes).filter((k) => !routes[k]);
  const needed = (c.credentials || []).filter((x) => x.purpose === "full text" && !x.present);
  return `<div class="card"><div class="card-head"><h2>Where full texts are fetched from</h2>
      ${pill(active.length > 1 ? "completed" : "pending", `${active.length} source${active.length === 1 ? "" : "s"} active`)}</div>
    <p class="muted">Each source is tried in turn until one returns the article. Open access is tried before a
      licensed entitlement is spent, and every attempt is recorded on the report.</p>
    <div class="checks-inline">${active.map((k) => `<span class="badge j-low">${named(k)}</span>`).join(" ")}
      ${off.map((k) => `<span class="badge d-none">${named(k)}</span>`).join(" ")}</div>
    ${needed.length ? `<div class="notice warn"><span>Not configured: ${needed.map((x) => `<code>${esc(x.name)}</code>`).join(", ")}.
      Add them to <code>${esc(c.env_file)}</code>${c.env_file_present ? "" : " (create it at the repository root)"} and restart the workspace.
      Values stay in that file; the review records only that a source was tried.</span></div>` : ""}</div>`;
}

async function stageRetrieval() {
  const m = stageOf("retrieval").metrics;
  const detail = await api("/api/records?stage=");
  const rows = detail.records.filter((r) => r.retrieval);
  return `${retrievalRoutesCard()}<div class="card"><div class="tiles">
      <div class="tile"><div class="v">${esc(n(m.obtained))}</div><div class="l">Full texts obtained</div></div>
      <div class="tile ${m.missing ? "t-warn" : ""}"><div class="v">${esc(n(m.missing))}</div><div class="l">Missing</div><div class="sub">cannot be included without one</div></div>
    </div>
    ${m.missing ? `<div class="notice warn"><span>Give a missing paper its PDF below, choosing it by its title, or
      upload a whole set of files on <a href="#stage/search">Search</a>.</span></div>` : ""}</div>
    ${reportUploadCard(app.uploads)}
    ${rows.length ? `<div class="card"><div class="card-head"><h2>Retrieval attempts</h2><span class="muted">${rows.length}</span></div>
      <div class="table-wrap"><table><thead><tr><th>Title</th><th>Outcome</th><th>Why</th></tr></thead><tbody>
      ${rows.map((r) => `<tr class="clickable" data-id="${esc(r.record_id)}"><td>${esc(r.title || r.record_id)}</td>
        <td>${r.retrieval.available ? '<span class="ground ok">obtained</span>' : '<span class="ground bad">not obtained</span>'}</td>
        <td class="muted">${esc(r.retrieval.failure_reason || "")}</td></tr>`).join("")}
      </tbody></table></div></div>` : `<div class="card"><div class="empty-block"><h3>No retrieval attempted yet</h3>
        <p class="muted">Retrieval starts once you have included records at title and abstract.</p></div></div>`}`;
}

// A review counts studies, not papers. One trial published twice is one study,
// and pooling both would count it twice — so the grouping is shown where the
// evidence table is built, with the reviewer's escape hatch on every pair the
// agents were not sure about.

function studiesCard() {
  const t = app.studyLinks; if (!t) return "";
  const multi = (t.studies || []).filter((s) => s.reports.length > 1);
  const open = t.unresolved || [];
  const rows = (t.studies || []).map((s) => `<tr>
    <td><b>${esc(s.titles[0] || s.study_id)}</b>${s.reports.length > 1
      ? `<span class="phase-note">${s.reports.length} reports: ${s.reports.map(esc).join(", ")}</span>` : ""}</td>
    <td class="num">${s.reports.length}</td></tr>`).join("");
  const pending = open.map((c) => `<div class="notice warn"><span>
      <b>${esc(c.report_id)}</b> and <b>${esc(c.matched_report)}</b> may describe one study: ${esc(c.reason)}.
      <span class="study-actions">
        <button class="btn btn-sm" data-link-same="${esc(c.report_id)}" data-link-other="${esc(c.matched_report)}">Same study</button>
        <button class="btn btn-sm btn-ghost" data-link-distinct="${esc(c.report_id)}" data-link-other="${esc(c.matched_report)}">Different studies</button>
      </span></span></div>`).join("");
  return `<div class="card"><div class="card-head"><h2>Studies</h2>
      <span class="muted">${esc(n(t.reports_included))} included report${t.reports_included === 1 ? "" : "s"}
        \u00b7 ${esc(n(t.studies_included))} stud${t.studies_included === 1 ? "y" : "ies"}</span></div>
    ${pending || ""}
    ${multi.length ? `<p class="muted">${multi.length} stud${multi.length === 1 ? "y is" : "ies are"} described by more than one report.
      The synthesis pools each study once and says so.</p>` : ""}
    <div class="table-wrap"><table class="phase-table">
      <thead><tr><th>Study</th><th class="num">Reports</th></tr></thead><tbody>${rows}</tbody></table></div>
    <small class="muted">A link is evidence about what the papers are, not a merge: both reports keep their own
      decisions and audit trail, and a link can be undone. Registration identifiers are linked by the agents;
      anything weaker is left for you.</small></div>`;
}
document.addEventListener("click", async (e) => {
  const same = e.target.closest && e.target.closest("[data-link-same]");
  const distinct = e.target.closest && e.target.closest("[data-link-distinct]");
  const button = same || distinct; if (!button) return;
  e.preventDefault();
  const report = button.dataset.linkSame || button.dataset.linkDistinct;
  const other = button.dataset.linkOther;
  const note = await askText({
    title: same ? "Same study" : "Different studies",
    message: same ? `Why do ${report} and ${other} describe the same study?`
                  : `Why are ${report} and ${other} different studies?`,
    label: "Reason (recorded in the audit trail)", confirmText: "Record link" });
  if (note === null) return;
  try {
    await post("/api/study-link", { report_id: report, matched_report: other,
                                    resolution: same ? "same_study" : "distinct", note });
    toast(same ? "Linked as one study" : "Recorded as different studies");
    await refresh(true);
  } catch (err) { toast(err.message, true); }
});

async function stageExtraction() {
  const m = stageOf("extraction").metrics;
  // The per-field values and their quoted evidence live on each report's
  // provenance page; this lists what was extracted from what, from real state.
  const rows = (await api("/api/records?stage=")).records.filter((r) => r.extraction);
  return `${studiesCard()}<div class="card"><div class="tiles">
      <div class="tile"><div class="v">${esc(n(m.extracted))} / ${esc(n(m.eligible_reports))}</div><div class="l">Reports extracted</div></div>
      <div class="tile ${m.with_conflicts ? "t-warn" : ""}"><div class="v">${esc(n(m.with_conflicts))}</div><div class="l">With conflicts</div><div class="sub">adjudicated at the phase's approval point</div></div>
      ${m.rows ? `<div class="tile"><div class="v">${esc(n(m.rows))}</div><div class="l">Rows of repeating fields</div><div class="sub">from ${esc(n(m.reports_with_rows))} report${m.reports_with_rows === 1 ? "" : "s"}</div></div>` : ""}
    </div>
    <p class="muted">Every extracted value carries the sentence it came from, and that sentence is checked against the source. Open a report to see each field and each row, its quote, and whether the quote was found.</p></div>
    ${rows.length ? `<div class="card"><div class="card-head"><h2>Extracted reports</h2><span class="muted">${rows.length}</span></div>
      <div class="table-wrap"><table><thead><tr><th>Report</th><th>Fields extracted</th><th>Rows</th><th>Conflicts</th></tr></thead><tbody>
      ${rows.map((r) => `<tr class="clickable" data-id="${esc(r.record_id)}"><td>${esc(r.title || r.record_id)}</td>
        <td>${esc(r.extraction.fields)}</td>
        <td>${r.extraction.rows ? esc(n(r.extraction.rows)) : '<span class="muted">none</span>'}</td>
        <td>${r.extraction.conflicts ? `<span class="ground bad">${esc(r.extraction.conflicts)}</span>` : '<span class="muted">none</span>'}</td></tr>`).join("")}
      </tbody></table></div></div>`
    : `<div class="card"><div class="empty-block"><h3>Nothing extracted yet</h3>
        <p class="muted">Extraction starts once reports are included at full text.</p></div></div>`}`;
}

function stageRiskOfBias() {
  const m = stageOf("risk_of_bias").metrics;
  return `<div class="card"><div class="tiles">
      <div class="tile"><div class="v">${esc(n(m.assessed))} / ${esc(n(m.eligible_reports))}</div><div class="l">Reports assessed</div></div>
      <div class="tile"><div class="v">${esc(n(m.human_adjudicated))}</div><div class="l">You adjudicated</div><div class="sub">an AI judgment alone is provisional</div></div>
      ${m.auto_adjudicated ? `<div class="tile t-warn"><div class="v">${esc(n(m.auto_adjudicated))}</div><div class="l">Auto-derived</div><div class="sub">taken from the worst assessed domain, not judged</div></div>` : ""}
    </div>
    <p class="muted">Each report is assessed under every framework the protocol selected that its study design fits, each separately (with none selected, under every framework its design fits), and each domain is judged with a quoted sentence. Domains the agents could not settle are brought to you as a checkpoint.</p></div>
    ${tabbed("risk_of_bias", [
      { key: "assessments", label: "Assessments", count: (m.assessments || []).length, body: `<div class="card">
    ${(m.assessments || []).length ? `<div class="table-wrap"><table><thead><tr>
      <th>Report</th><th>Frameworks</th><th>Domains</th><th>Adjudicated</th><th></th></tr></thead><tbody>
      ${m.assessments.map((a) => `<tr>
        <td class="mono"><a href="#record/${encodeURIComponent(a.report_id)}">${esc(a.report_id)}</a></td>
        <td>${esc((a.frameworks && a.frameworks.length ? a.frameworks : [a.framework || "none"]).map(label).join(", "))}${(a.not_applicable || []).length
          ? `<br><small class="muted">not applicable: ${esc(a.not_applicable.map(label).join(", "))}</small>` : ""}</td>
        <td class="mono">${esc(a.uncertain_domains)} unclear or high of ${esc(a.domains)}</td>
        <td>${a.adjudicated ? pill("completed", "by you") : pill("needs_verification", "provisional")}</td>
        <td><button class="btn btn-sm btn-ghost robFramework" data-report="${esc(a.report_id)}"
              data-framework="${esc(a.framework || "")}">Change framework</button></td></tr>`).join("")}
      </tbody></table></div>
      <p class="muted" style="margin-top:.5rem">A framework is chosen from the study design. Where the design was
      ambiguous, or the extraction read it wrongly, that choice is worth checking: it decides which domains the report
      was judged on. Changing it withdraws that report's assessment and assesses it again; the others keep theirs.</p>`
      : `<p class="empty">No report assessed yet.</p>`}
    <a class="btn" href="#records">Open the record list &rarr;</a></div>` },
      { key: "tables", label: "Risk-of-bias tables", body: riskOfBiasTables(app.riskOfBiasTables) },
    ])}`;
}

// The framework is chosen once at a gate and stored as an override that then
// outranks the extracted study design. Correcting it is the same act, so it
// goes through the same event, with the reviewer and their reason.
function bindRiskBias() {
  const frameworks = (app.overview.risk_frameworks || []).map((f) => ({
    value: f.name, label: `${label(f.name)} — ${f.designs.join(", ")}`,
  }));
  document.querySelectorAll(".robFramework").forEach((b) => (b.onclick = async () => {
    const { report, framework } = b.dataset;
    if (!frameworks.length) { toast("No frameworks were offered by the server", true); return; }
    const answer = await askChoice({
      title: "Change the risk-of-bias framework",
      message: `${report} is assessed under ${label(framework || "no framework")}. A different framework judges it on different domains, so this report is assessed again.`,
      label: "Framework", options: frameworks, value: framework,
      confirmText: "Change and re-assess", danger: true,
    });
    if (answer === null) return;
    if (answer.choice === framework) { toast("That is the framework it already has", true); return; }
    try {
      await post("/api/risk-framework", { report_id: report, framework: answer.choice, note: answer.note });
      toast("Framework changed — run risk of bias to assess it again");
      await refresh(true);
    } catch (err) { toast(err.message, true); }
  }));
}

function stageCompletion() {
  const o = app.overview;
  return `<div class="card"><div class="card-head"><h2>Final approval</h2>${pill(stageOf("completion").status)}</div>
    <p>Completion re-validates every human decision, the links between phases, the PRISMA accounting and the decision trail. It cannot be approved while anything is unresolved.</p>
    ${o.warnings.length ? `<div class="notice warn"><span>${o.warnings.length} warning${o.warnings.length === 1 ? "" : "s"} remain${o.warnings.length === 1 ? "s" : ""} — see the review summary.</span></div>`
                        : `<div class="notice ok"><span>No outstanding warnings.</span></div>`}</div>`;
}

export { bindRiskBias, stageSearch, stageDeduplication, retrievalRoutesCard, stageRetrieval, studiesCard, stageExtraction, stageRiskOfBias, stageCompletion };
