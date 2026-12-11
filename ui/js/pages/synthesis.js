import { bindFigureDownloads } from "../components/figure_export.js";
import { metaAnalysisCard, bindMetaAnalysis } from "../components/meta_analysis_settings.js";
import { narrativeCard } from "../components/narrative.js";
import { outcomesCard, additionalFindings, bindOutcomes } from "../components/synthesis_outcomes.js";
import { outcomeSections, partitionGroups, singleAndNarrative } from "../components/synthesis_view.js";
import { comparisonTables, bindComparisonTables } from "../components/tables.js";
import { $, esc, n, label, pill, badge } from "../dom.js";
import { app, stageOf } from "../state.js";

/* The synthesis page: what the evidence says, and how that was worked out.
 *
 * One scroll had grown to hold the summary, a card and forest plot per
 * outcome, the single-study results, the studies with no number, the grouping
 * audit, every estimate read, the pooling rule and four comparison tables. The
 * summary stays in view; the rest is four tabs, in the order a reader asks:
 *
 *   Results by outcome      -- the pooled and compared groups, plotted;
 *   Single-study & narrative -- what only one study reported, and what no
 *                              study put a number on;
 *   Comparison tables       -- study characteristics, results, synthesis by
 *                              group, and their downloads;
 *   Method & audit          -- how descriptions were grouped, every estimate
 *                              read, and the rule that decided pooling.
 *
 * The tab a reviewer was on is remembered per review, in this browser only. */

const TABS = [["results", "Results by outcome"], ["single", "Single-study & narrative"],
  ["additional", "Additional findings"], ["narrative", "Narrative draft"], ["tables", "Comparison tables"],
  ["method", "Method & audit"]];

function storedTab(reviewId) {
  try { return localStorage.getItem(`kherad.synthesisTab.${reviewId}`); } catch { return null; }
}
function storeTab(reviewId, tab) {
  try { localStorage.setItem(`kherad.synthesisTab.${reviewId}`, tab); } catch { /* not remembered */ }
}

function harmonisationCard(h) {
  if (!h) return `<p class="muted">The synthesis has not grouped any descriptions yet.</p>`;
  const merged = Object.entries(h.merged || {});
  return `<div class="proto-block b-auto"><h3 class="proto-block-title">How study descriptions were grouped</h3>
    <p class="muted">${esc(h.method === "model" ? `Grouped by ${h.model_version}.` : "Grouped by exact wording: nothing worded differently was merged.")}
      Approving the synthesis approves this grouping; if two descriptions here are not the same thing, do not approve.</p>
    ${merged.length ? merged.map(([dim, groups]) => `<h4>${esc(label(dim))}</h4><ul class="syn-merged">
      ${groups.map((c) => `<li><b>${esc(c.category)}</b> ← ${c.members.map((x) => `“${esc(x)}”`).join(", ")}
        <span class="muted">— ${esc(c.rationale || "")}</span></li>`).join("")}</ul>`).join("")
      : `<p class="muted">No two differently worded descriptions were read as one.</p>`}
    ${(h.notes || []).map((x) => `<p class="muted">${esc(x)}</p>`).join("")}</div>`;
}

function estimatesTable(m) {
  if (!(m.measures || []).length) return "";
  return `<div class="proto-block b-auto"><h3 class="proto-block-title">Every estimate read from the extraction
      <span class="muted">(${esc(m.measures_total)})</span></h3>
    <div class="table-wrap comparison-wrap"><table class="comparison-table"><thead><tr><th scope="col" class="c-first">Report</th>
      <th scope="col">Outcome</th><th scope="col">Metric</th><th scope="col">Estimate</th><th scope="col">SE (pooling scale)</th>
      <th scope="col">95% interval</th><th scope="col">Precision</th></tr></thead><tbody>
    ${m.measures.map((x) => `<tr>
      <th scope="row" class="c-study mono">${esc(x.report_id)}</th>
      <td>${esc(x.outcome || "")}</td>
      <td>${esc(x.metric_label || x.metric || "")}</td>
      <td class="c-num">${esc(typeof x.value === "number" ? +x.value.toFixed(4) : x.value)}</td>
      <td class="c-num">${esc(typeof x.standard_error === "number" ? `${x.standard_error.toFixed(4)}${x.pooling_scale && x.pooling_scale !== "identity" ? ` (${x.pooling_scale})` : ""}` : "—")}</td>
      <td class="c-num">${x.interval ? `${esc(x.interval[0])} – ${esc(x.interval[1])}` : "—"}</td>
      <td>${(x.not_poolable || []).length ? `<span class="badge j-high" title="${esc(x.not_poolable.join(" "))}">not poolable</span>`
            : x.derived ? `<span class="badge j-unclear" title="${esc(x.assumptions.join(" "))}">derived</span>`
            : pill("completed", "as reported")}</td></tr>`).join("")}
    </tbody></table></div>
    ${m.measures_total > m.measures.length ? `<p class="muted">Showing ${esc(m.measures.length)} of ${esc(m.measures_total)}.</p>` : ""}
    ${m.measures.some((x) => x.derived) ? `<p class="muted">A derived value or standard error rests on an assumption --
      an interval symmetric on the pooling scale, a denominator, a conversion from a median. Each is recorded on the
      estimate; hover the badge to read it.</p>` : ""}</div>`;
}

function methodPanel(m) {
  return `${m.decision_rationale ? `<div class="proto-block b-auto"><h3 class="proto-block-title">When a group is pooled</h3>
      <p>${esc(m.decision_rationale)}</p>
      <p class="muted">Synthesis runs once every included report has been extracted and assessed, and needs your approval
        before the PRISMA report is generated.</p></div>` : ""}
    ${harmonisationCard(m.harmonisation)}
    ${estimatesTable(m)}`;
}

function header(stage, m, groups) {
  // A synthesis that pooled nothing used to render as three healthy-looking
  // numbers. What it stood on is the thing to show. Nothing pooled has two
  // causes and they need different words: no dimensions at all is a fault
  // upstream; dimensions that differ is a finding.
  const nothing = groups.length > 0 && !m.comparable_groups;
  const undimensioned = nothing && !m.dimensioned_groups;
  const reports = groups.reduce((a, g) => a + (g.reports || 0), 0);
  return `<div class="card syn-top"><div class="card-head"><h2>Synthesis</h2>
      <span>${pill(stage.status)}</span></div>
    ${undimensioned ? `<div class="notice warn"><span>Nothing was pooled, and no group shares a single
      data item. These ${esc(reports)} report(s) were extracted without an outcome and a metric with its value. The
      fix belongs in <a href="#stage/extraction">data extraction</a>; until then this synthesis says nothing about
      the evidence.</span></div>`
      : nothing ? `<div class="notice"><span>No group was pooled, so the synthesis describes the studies without
      combining them. Each card says why: too few studies with a standard error, a metric that depends on prevalence,
      or meta-analysis not authorised. That is a finding about this evidence base rather than a fault.</span></div>` : ""}
    <div class="tiles">
      <div class="tile"><div class="v small">${esc(m.method ? label(m.method) : "—")}</div><div class="l">Method</div></div>
      <div class="tile"><div class="v">${esc(n(m.groups))}</div><div class="l">Outcome × metric groups</div></div>
      <div class="tile ${m.comparable_groups ? "t-ok" : ""}"><div class="v">${esc(n(m.comparable_groups))}</div><div class="l">Pooled</div><div class="sub">by meta-analysis</div></div>
      <div class="tile"><div class="v">${esc(n(m.pooled))}</div><div class="l">Estimates read</div><div class="sub">from the extraction</div></div>
      <div class="tile ${m.validation_issues ? "t-warn" : ""}"><div class="v">${esc(n(m.validation_issues))}</div><div class="l">Validation issues</div></div>
    </div></div>`;
}

function stageSynthesis() {
  const stage = stageOf("synthesis");
  const m = stage.metrics;
  const groups = m.group_detail || [];
  const { plotted, single, narrative } = partitionGroups(groups);
  const tables = (app.synthesisTables && app.synthesisTables.tables) || [];
  const counts = { results: (m.outcome_sections || []).length, single: single.length + narrative.length,
                   additional: (m.additional_findings || []).length, narrative: null, tables: tables.length, method: null };
  // Open where there is something to read: the remembered tab, else the
  // plotted results, else the single-study ones, else the tables.
  const remembered = storedTab(app.overview && app.overview.review_id);
  const active = TABS.some(([key]) => key === remembered) ? remembered
    : counts.results ? "results" : counts.single ? "single" : "tables";
  const panel = (key, body) => `<section class="proto-panel" data-syn-panel="${key}" role="tabpanel" ${key === active ? "" : "hidden"}>${body}</section>`;
  return `<div class="synthesis-page">${header(stage, m, groups)}${outcomesCard(m)}${metaAnalysisCard(m)}
    <div class="card syn-body">
      <div class="tabs-row proto-tabs" role="tablist">${TABS.map(([key, text]) => `<button type="button" role="tab"
        class="tab${key === active ? " is-active" : ""}" data-syn-tab="${key}" aria-selected="${key === active}">${esc(text)}${
          counts[key] === null || counts[key] === undefined ? "" : `<span class="tab-n">${esc(counts[key])}</span>`}</button>`).join("")}</div>
      ${panel("results", outcomeSections(m.outcome_sections))}
      ${panel("single", singleAndNarrative(single, narrative))}
      ${panel("additional", additionalFindings(m.additional_findings))}
      ${panel("narrative", narrativeCard(app.synthesisNarrative) || `<p class="empty">The narrative is written from the review's records once there are results to report.</p>`)}
      ${panel("tables", comparisonTables(app.synthesisTables) || `<p class="empty">The comparison tables could not be loaded.</p>`)}
      ${panel("method", methodPanel(m))}
    </div></div>`;
}

function bindSynthesis() {
  document.querySelectorAll("[data-syn-tab]").forEach((button) => (button.onclick = () => {
    const tab = button.dataset.synTab;
    document.querySelectorAll("[data-syn-tab]").forEach((b) => {
      const on = b.dataset.synTab === tab; b.classList.toggle("is-active", on); b.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll("[data-syn-panel]").forEach((p) => { p.hidden = p.dataset.synPanel !== tab; });
    storeTab(app.overview && app.overview.review_id, tab);
  }));
  bindComparisonTables();
  bindOutcomes();
  bindMetaAnalysis();
  bindFigureDownloads();
}

export { stageSynthesis, bindSynthesis };
