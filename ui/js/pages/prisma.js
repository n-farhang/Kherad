import { api } from "../api.js";
import { downloadReport } from "../components/figure_export.js";
import { prismaDiagram } from "../components/prisma_diagram.js";
import { reportFigures } from "../components/synthesis_view.js";
import { tabbed } from "../components/tabs.js";
import { $, esc, n, label, toast, pill } from "../dom.js";
import { app, stageOf } from "../state.js";

// What the review missed, measured against records known to belong in it. This
// is the one error the agreement figures cannot see, so it gets its own block
// rather than a line in a table.
function recallBlock(r) {
  if (!r) return "";
  if (!r.measured) {
    return `<h4 style="margin-top:.8rem">Recall validation</h4>
      <div class="notice warn"><span>No known-relevant records were declared in the protocol, so this
      review makes <b>no claim</b> about what its search and screening missed. Add some to the review's list of
      known relevant studies to measure it.</span></div>`;
  }
  const pct = (v) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
  return `<h4 style="margin-top:.8rem">Recall validation</h4>
    <div class="tiles">
      <div class="tile"><div class="v">${esc(r.seeds)}</div><div class="l">Known-relevant records</div><div class="sub">declared in the protocol</div></div>
      <div class="tile ${r.search_coverage !== null && r.search_coverage < 1 ? "t-warn" : ""}"><div class="v">${esc(pct(r.search_coverage))}</div><div class="l">Search coverage</div><div class="sub">found by the search</div></div>
      <div class="tile ${r.screening_recall !== null && r.screening_recall < 1 ? "t-fail" : ""}"><div class="v">${esc(pct(r.screening_recall))}</div><div class="l">Screening recall</div><div class="sub">of those, kept</div></div>
      <div class="tile ${r.false_exclusions ? "t-fail" : ""}"><div class="v">${esc(r.false_exclusions)}</div><div class="l">False exclusions</div><div class="sub">known-relevant, thrown away</div></div>
    </div>
    ${(r.misses || []).length ? `<ul class="plain" style="margin-top:.6rem">${r.misses.map((m) => `<li>
      <b>${esc(m.label)}</b> — <span class="ground bad">${esc(m.reason)}</span>
      ${m.record_key ? ` · <a href="#record/${encodeURIComponent(m.record_key)}">audit trail</a>` : ""}</li>`).join("")}</ul>` : ""}`;
}

function viewPrisma() {
  const p = app.prisma; const c = p.counts || {}; const rep = p.report;
  const row = (l, v, sub) => `<tr><td>${esc(l)}</td><td class="mono">${esc(n(v))}</td><td class="muted">${esc(sub || "")}</td></tr>`;
  const reasons = (obj) => Object.entries(obj || {}).map(([k, v]) => `${label(k)}: ${v}`).join(", ") || "—";
  // Three things a reader comes here for, one at a time: the figure, the counts behind it, and what was searched
  // and automated. Stacked, the disclosure was a long scroll below a figure most visits are for.
  const inconsistent = p.reconciliation_errors.length;
  return tabbed("prisma", [
    { key: "figure", label: "Flow diagram", body: `<div class="card"><div class="card-head"><h2>PRISMA 2020 flow diagram</h2>${p.reconciliation_errors.length ? pill("failed", "inconsistent") : pill("completed", "counts reconcile")}</div>
    <figure class="prisma-figure" data-prisma-figure>${prismaDiagram(p)}</figure>
    <div class="prisma-tools">
      <button type="button" class="btn btn-sm" data-prisma-download="svg">Download SVG</button>
      <button type="button" class="btn btn-sm btn-ghost" data-prisma-download="png">Download PNG</button>
      <button type="button" class="btn btn-sm btn-primary" id="prismaReport"
        title="One HTML file: the question, the PRISMA flow diagram and counts, each outcome's figures and tables, the narrative and the comparison tables">Download full report</button>
      <span class="muted">SVG is the vector figure for a manuscript; the PNG is rendered at three times this size.</span>
    </div>
    <p class="muted" style="margin:.9rem 0 0">Counts advance only on human decisions; “uncertain” decisions are not counted until revised.</p></div>` },
    { key: "counts", label: "Flow counts", warn: inconsistent, count: inconsistent ? "!" : null, body: `    <div class="card"><div class="card-head"><h2>PRISMA flow counts</h2>${p.reconciliation_errors.length ? pill("failed", "inconsistent") : pill("completed", "reconciles")}</div>
    ${p.reconciliation_errors.length ? `<div class="notice fail">${p.reconciliation_errors.map(esc).join("<br>")}</div>` : ""}
    <table><thead><tr><th>Item</th><th>Count</th><th>Note</th></tr></thead><tbody>
      ${row("Records identified (all methods)", c.records_identified, "database occurrences plus records found by other methods")}
      ${row("— from databases", c.identified_from_databases, "sum of database occurrences")}
      ${row("— from other methods", c.identified_from_hand_search, "hand search, citation chasing and uploaded papers; screened and assessed with the database records and counted with them in every row below")}
      ${row("Duplicate records removed", c.duplicate_occurrences)}
      ${row("Records after duplicates removed", c.unique_records, "unique records")}
      ${row("Records screened (title/abstract, human decision)", c.records_screened)}
      ${row("Records excluded at title/abstract", c.title_abstract_excluded, reasons(p.title_abstract_exclusion_reasons))}
      ${c.records_awaiting_screening ? row("Records not yet screened", c.records_awaiting_screening, "unique records with no screening decision yet; zero once screening is finished") : ""}
      ${row("Reports sought for retrieval", c.records_requiring_full_text)}
      ${row("Reports not retrieved", c.reports_not_retrieved)}
      ${c.reports_awaiting_assessment ? row("Reports not yet assessed", c.reports_awaiting_assessment, "sought, and neither assessed nor recorded as not retrieved yet; zero once full-text review is finished") : ""}
      ${row("Reports assessed for eligibility (human decision)", c.reports_assessed)}
      ${row("Reports excluded at full text", c.reports_excluded, reasons(p.full_text_exclusion_reasons))}
      ${c.reports_awaiting_classification ? row("Reports awaiting classification", c.reports_awaiting_classification, "recorded as uncertain before full-text review had to decide; revise each to include or exclude") : ""}
      ${row("Reports of included studies", c.reports_included)}
      ${row("Studies included", c.studies_included, "distinct studies among those reports")}
    </tbody></table>
    </div>` },
    { key: "disclosure", label: "Search & automation", body: `    <div class="card"><div class="card-head"><h2>Search &amp; automation disclosure</h2>${rep ? (p.report_approved ? pill("completed", "report approved") : pill("needs_verification", "report generated, not approved")) : pill("pending", "report not generated")}</div>
      <div class="kv"><dt>Sources</dt><dd>${esc((p.search.sources || []).join(", ") || "—")}</dd><dt>Date limits</dt><dd>${esc(p.search.dates ? `${p.search.dates.from || "…"} → ${p.search.dates.to || "…"}` : "—")}</dd><dt>Last query</dt><dd><code>${esc(p.search.last_query || "—")}</code></dd></div>
      ${rep ? `${rep.title_only_screened ? `<div class="notice warn"><span>${esc(rep.title_only_screened)} record(s) had no abstract and were screened on the title alone.</span></div>` : ""}${recallBlock(rep.recall_validation)}<h4 style="margin-top:.8rem">Automation used</h4>${(rep.automation || []).length ? `<div class="table-wrap"><table><thead><tr><th>Agent</th><th>Step</th><th>Model</th><th>Prompt</th><th>Actions</th></tr></thead><tbody>${rep.automation.map((a) => `<tr><td>${esc(a.agent)}</td><td>${esc(a.tool)}</td><td>${esc(a.model_version || "—")}</td><td>${esc(a.prompt_version || "—")}</td><td>${esc(a.actions)}</td></tr>`).join("")}</tbody></table></div>` : "<p class='empty'>none recorded</p>"}
        ${environmentBlock(rep.environments)}
        ${rep.agent_draft ? `<h4>Draft note for review</h4><p>${esc(rep.agent_draft.text)}</p><p class="muted">Check this model-generated note against the report before using it. Sources: ${(rep.agent_draft.references || []).map((ref) => esc(label(ref))).join(", ")}</p>` : ""}
        ${(rep.missing_fields || []).length ? `<div class="notice warn">Missing for reporting: ${rep.missing_fields.map(esc).join("; ")}</div>` : ""}
        <details><summary>Full report JSON</summary><pre class="json">${esc(JSON.stringify(rep, null, 2))}</pre></details>` : "<p class='muted'>The PRISMA report is generated by the reporting agent after synthesis is approved, then requires your approval.</p>"}
    </div>` },
  ]) + `<p class="muted" style="margin-top:1rem">The results narrative is on the <a href="#stage/synthesis">Synthesis</a> page, under Narrative draft.</p>`;
}

/** Build the whole-review report from what the server derived and download it. */
async function downloadFullReport() {
  const config = (app.overview || {}).config || {};
  const tables = await api("/api/synthesis/tables").catch(() => null);
  const metrics = (stageOf("synthesis") || {}).metrics || {};
  downloadReport({ review: { review_id: (app.overview || {}).review_id, title: config.title, research_question: config.research_question },
                   metrics, tables: (tables && tables.tables) || [], narrative: app.prisma.narrative, prisma: app.prisma,
                   prismaDiagram: prismaDiagram(app.prisma), figures: reportFigures(metrics.outcome_sections) });
}

function bindPrismaReport() {
  const button = $("#prismaReport");
  if (button) button.onclick = () => downloadFullReport().catch(() => toast("Could not build the report", true));
}

export { recallBlock, viewPrisma, bindPrismaReport };

/** The code and model settings each stretch of the review ran under, as the ledger recorded them.
 * Every field that can differ between two environments is shown, so two rows never look alike. */
function environmentBlock(environments) {
  if (!environments) return "";
  if (!environments.length) return `<h4 style="margin-top:.8rem">Software and models used</h4><p class="empty">not recorded</p>`;
  const code = (c) => { const commit = c.git_commit ? String(c.git_commit) : "";
    return `${esc(c.kherad_version || "—")} · ${commit ? `<code>${esc(commit.slice(0, 10))}</code>` : "no commit"}${c.git_dirty ? " (with uncommitted changes)" : ""}`; };
  const model = (m) => `${esc(m.ref)}${m.digest ? ` <code title="${esc(`Model version ID: ${m.digest}`)}">${esc(String(m.digest).slice(0, 12))}</code>` : ""} <small class="muted">${esc([m.persona ? `viewpoint ${m.persona}` : "", `T=${m.temperature}`, `max ${m.max_output_tokens}`,
    m.reasoning_effort ? `effort ${m.reasoning_effort}` : "", m.extra_body ? `body ${JSON.stringify(m.extra_body)}` : ""].filter(Boolean).join(" · "))}</small>`;
  const models = (m) => m.length ? m.map(model).join("<br>") : "rule-based stand-ins";
  const switches = (s) => Object.entries(s || {}).map(([k, v]) => `${k}=${v}`).join(", ");
  return `<h4 style="margin-top:.8rem">Software and models used</h4><div class="table-wrap"><table><thead><tr><th>From</th><th>Steps</th><th>Code</th><th>Models</th><th>Runtime</th><th>Switches</th></tr></thead><tbody>${
    environments.map((e) => { const env = e.environment || {}; const c = env.code || {};
      return `<tr><td>${esc(e.from || "—")}</td><td>${esc(e.automated_steps ?? "—")}</td><td>${code(c)}</td><td>${models(env.models || [])}</td><td>${esc(`Python ${c.python || "?"} · ${c.platform || "?"}`)}</td><td>${esc(switches(env.switches))}</td></tr>`; }).join("")}</tbody></table></div>`;
}
