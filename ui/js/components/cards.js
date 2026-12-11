import { api, post } from "../api.js";
import { askConfirm } from "../components/dialog.js";
import { rowTables, rowTotal } from "../components/extraction_rows.js";
import { warningList } from "../components/warnings.js";
import { $, esc, n, label, toast, pill, badge, jbadge, actorSymbol, actorTag } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* The cards a record is shown in: agent votes, adjudications, tables, checkpoints. */

/** Why an entry has no votes, when the phase agent set it aside for the reviewer. */
function setAside(entry) {
  return entry && entry.assessment_set_aside ? `Not assessed by the agents: ${entry.assessment_set_aside}. You decide this one.` : undefined;
}

function agentCard(a, i, text) {
  if (!a) return `<div class="agent"><div class="agent-head">${actorTag("agent", `Agent ${i + 1}`)}${badge("none")}</div><p class="muted">${esc(text || "No assessment (full text unavailable).")}</p></div>`;
  const ver = a.verification || {}; const spans = a.evidence ? a.evidence.map((e) => e.span) : (a.evidence_span ? [a.evidence_span] : []);
  const grounded = ver.valid !== false;
  const focus = a.focus ? ` <span class="muted">· ${esc(FOCUS_LABELS[a.focus] || a.focus)}</span>` : "";
  return `<div class="agent"><div class="agent-head">${actorTag("agent", `Agent ${i + 1}`)}${focus}${badge(a.decision)}</div>
    <div>${esc(a.rationale || "")}</div>
    ${spans.length ? spans.map((s) => `<div class="evidence ${grounded ? "grounded" : "ungrounded"}">“${esc(s)}”</div>`).join("")
      : a.absence_exclusion ? `<div class="evidence grounded"><i>Nothing to quote: the abstract never mentions ${esc(a.deciding_criterion || "a core criterion")}, and none of its terms is in it</i></div>`
      : `<div class="evidence ungrounded"><i>No evidence quoted</i></div>`}
    <div class="ground ${grounded ? "ok" : "bad"}">${!grounded ? "✗ evidence not found in source — treat as unverified"
      : a.absence_exclusion ? "✓ absence confirmed by searching the source" : "✓ evidence found in source"}</div>
    ${judgementList(a)}
    <small class="muted">Uncertainty: ${esc(a.uncertainty || "—")}${a.criteria_evaluated && a.criteria_evaluated.length ? ` · Criteria: ${esc(a.criteria_evaluated.join(", "))}` : ""}${a.exclusion_reason ? ` · Reason: ${esc(a.exclusion_reason)}` : ""}<br>Model: <code>${esc(a.model_version || "?")}</code></small></div>`;
}

// How the agent judged each criterion, where it judged them one at a time, with
// the one-line analysis it wrote before each judgement; the decision above is
// derived from these. A quote that was not found in the source
// is shown struck through: it was not counted.
const JUDGEMENT_MARK = { met: "✓ met", not_met: "✗ not met", unclear: "? unclear", absent: "– not mentioned",
  not_reported: "? not reported" };
function judgementList(a) {
  const items = a.criterion_judgements || [];
  if (!items.length) return "";
  const rows = items.map((j) => `<li><b>${esc(j.id)}</b> ${esc(JUDGEMENT_MARK[j.judgement] || j.judgement)}${j.id === a.deciding_criterion ? " <i>(decides)</i>" : ""}${j.quote
    ? ` <span class="${j.grounded === false ? "ungrounded" : "muted"}">${j.grounded === false ? "<s>" : ""}“${esc(j.quote)}”${j.grounded === false ? "</s> not found" : ""}</span>` : ""}${absenceNote(j)}${j.analysis
    ? `<br><small class="muted">${esc(j.analysis)}</small>` : ""}</li>`).join("");
  return `<details><summary>Judged per criterion (${items.length})</summary><ul class="plain">${rows}</ul></details>`;
}

// A core criterion the agent said the record never mentions is checked by
// searching the record for the concept's terms; say what the search found.
function absenceNote(j) {
  if (j.absence_confirmed === undefined) return "";
  if (j.absence_confirmed) return ' <span class="muted">— confirmed: none of the core terms is in the title or abstract</span>';
  return (j.terms_found || []).length
    ? ` <span class="ungrounded">— but the record uses ${j.terms_found.map((t) => `“${esc(t)}”`).join(", ")}: not counted</span>`
    : ' <span class="muted">— not counted: no abstract to confirm it</span>';
}

// An adjudication a runner derived is not a reviewer's judgment, and the
// provenance chain is exactly where that distinction has to be visible.
function adjudicationLine(adj) {
  if (!adj) return '<span class="muted">provisional (AI only, not adjudicated)</span>';
  if (adj.automated) return `derived automatically from the assessed domains: ${jbadge(adj.overall_judgment)}
    <span class="ground bad">not a reviewer's judgment</span>`;
  return `adjudicated by ${esc(adj.reviewer)}: ${jbadge(adj.overall_judgment)}`;
}

// Each instrument a report was assessed under, as [name, assessment]; an entry
// written before reports had several is its own one assessment.
function robByFramework(as) {
  if (!as) return [];
  const each = as.assessments && Object.keys(as.assessments).length ? Object.entries(as.assessments) : [[as.framework, as]];
  return each.filter(([name]) => name);
}

// A report's assessments, one table per instrument, headed by its name.
function robTables(as, editable) {
  const each = robByFramework(as);
  if (!each.length) return robTable(as, editable);
  return each.map(([name, one]) => `<h4>${esc(label(name))}</h4>${robTable(one, editable, name)}${editable
    ? `<div class="field"><label>Overall judgment under ${esc(label(name))} (your final adjudication)</label>
       <select class="overallJudgment" data-framework="${esc(name)}"><option value="">Select…</option>${app.overview.risk_judgments.map((j) => `<option value="${j}">${esc(label(j))}</option>`).join("")}</select></div>`
    : ""}`).join("") + ((as.not_applicable || []).length
    ? `<p class="muted">Not applicable to this report's design: ${esc(as.not_applicable.map(label).join(", "))}.</p>` : "");
}

function robTable(as, editable, framework) {
  const items = as.items || [];
  if (!items.length) return `<p class="empty">No domain assessments.</p>`;
  return `<div class="table-wrap"><table><thead><tr><th>Domain</th><th>${actorSymbol("agent")} AI judgment</th><th>Evidence</th><th>Rationale</th>${editable ? `<th>${actorSymbol("human")} Your judgment</th>` : ""}</tr></thead><tbody>${items.map((it) => `<tr><td>${esc(label(it.domain))}</td><td>${jbadge(it.judgment)}<br><small class="muted">${esc(it.uncertainty)}</small></td><td>${it.evidence_span ? `<i>“${esc(it.evidence_span)}”</i> <span class="ground ${it.verification && it.verification.valid === false ? "bad" : "ok"}">${it.verification && it.verification.valid === false ? "✗ not in text" : "✓"}</span>` : "<span class='muted'>not reported</span>"}</td><td>${esc(it.rationale || "")}</td>${editable ? `<td><select class="domainJudgment" data-domain="${esc(it.domain)}" data-framework="${esc(framework || as.framework || "")}"><option value="">(keep AI)</option>${app.overview.risk_judgments.map((j) => `<option value="${j}">${esc(label(j))}</option>`).join("")}</select></td>` : ""}</tr>`).join("")}</tbody></table></div>`;
}

/** The rows of every report at the extraction checkpoint, so they are approved seen and not unseen. */
function gateRows(extraction) {
  const groups = (((app.overview || {}).config || {}).extraction_schema || {}).groups;
  return Object.entries(extraction).filter(([, ex]) => rowTotal(ex))
    .map(([id, ex]) => `<p><code>${esc(id)}</code></p>${rowTables(ex, groups)}`).join("");
}

function extractionTable(extraction) {
  const rows = Object.entries(extraction);
  if (!rows.length) return "";
  return `<div class="table-wrap"><table><thead><tr><th>Report</th><th>Field</th><th>Value</th><th>Units</th><th>Evidence</th><th>Quote verified</th></tr></thead><tbody>${rows.flatMap(([id, ex]) => (ex.fields || []).map((f) => `<tr><td><code>${esc(id)}</code></td><td>${esc(f.field)}</td><td>${esc(f.value)}</td><td>${esc(f.units || "")}</td><td><i>${esc(f.evidence_span || "")}</i></td><td class="ground ${f.verification && f.verification.valid === false ? "bad" : "ok"}">${f.verification && f.verification.valid === false ? "✗" : "✓"}</td></tr>`).concat((ex.conflicts || []).map((c) => `<tr><td><code>${esc(id)}</code></td><td colspan="5" class="ground bad">⚠ ${esc(c)}</td></tr>`))).join("")}</tbody></table></div>`;
}

// The queries a phase agent tested before choosing its proposal. Titles are
// third-party text and are escaped like any other.
function probeComparison(probes) {
  if (!(probes || []).length) return "";
  const result = (p) => p.validation?.length ? `<span class="ground bad">not sent: ${esc(p.validation.join("; "))}</span>`
    : p.error ? `<span class="ground bad">${esc(p.error)}</span>` : esc(p.total_available ?? "unknown");
  return `<details><summary>The agent tested ${probes.length} quer${probes.length === 1 ? "y" : "ies"} before proposing this one</summary>
    <table><thead><tr><th>Query</th><th>Records</th><th>Sample titles</th></tr></thead><tbody>${probes.map((p) =>
      `<tr><td><code>${esc(p.query)}</code></td><td>${result(p)}</td><td>${(p.sample_titles || []).map(esc).join("<br>") || "—"}</td></tr>`).join("")}</tbody></table></details>`;
}

/** The checkpoints, by the names the server stores (``Gate`` in domain/state/keys.py).
 *  A copy, as the page cannot import Python; tests/application/test_gates.py holds it equal. */
const GATE = Object.freeze({
  APPROVE_CRITERIA: "approve_criteria",
  SEARCH_COMPLETE: "search_complete",
  SEARCH_SUFFICIENCY_ESCALATION: "search_sufficiency_escalation",
  APPROVE_SEARCH_REVISION: "approve_search_revision",
  EVIDENCE_HUMAN_REVIEW: "evidence_human_review",
  SCREENING_COMPLETE: "screening_complete",
  FULLTEXT_EXTRACTION_COMPLETE: "fulltext_extraction_complete",
  SELECT_RISK_FRAMEWORK: "select_risk_framework",
  RISK_BIAS_HUMAN_REVIEW: "risk_bias_human_review",
  RISK_OF_BIAS_COMPLETE: "risk_of_bias_complete",
  SYNTHESIS_COMPLETE: "synthesis_complete",
  REPORT_COMPLETE: "report_complete",
  COMPLETE_REVIEW: "complete_review",
  PLANNER_ESCALATION: "planner_escalation",
});

function gateCard(a) {
  const s = a.summary || {}; const d = s.details || {};
  let body = "";
  if (a.gate === GATE.APPROVE_CRITERIA) body = `<div class="kv"><dt>Research question</dt><dd>${esc(d.research_question || "<empty>")}</dd><dt>Inclusion</dt><dd>${(d.inclusion || []).map(esc).join("<br>") || "—"}</dd><dt>Exclusion</dt><dd>${(d.exclusion || []).map(esc).join("<br>") || "—"}</dd><dt>Sources</dt><dd>${esc((d.sources || []).join(", ") || "—")}</dd></div><p class="muted">Approving freezes the protocol for this version. Edit it under <a href="#stage/planning">Protocol &amp; criteria</a> first if needed.</p>`;
  else if (a.gate === GATE.SEARCH_COMPLETE || a.gate === GATE.SEARCH_SUFFICIENCY_ESCALATION) body = `<div class="kv"><dt>Sources searched</dt><dd>${esc((d.sources || []).join(", ") || "none")}</dd><dt>Records identified</dt><dd>${esc(n(d.records_identified))}</dd><dt>Unique records</dt><dd>${esc(n(d.unique_records))}</dd><dt>Last query</dt><dd><code>${esc(d.last_query || "—")}</code></dd><dt>Date range</dt><dd>${esc(d.search_dates ? `${d.search_dates.from || "…"} → ${d.search_dates.to || "…"}` : "—")}</dd></div>${d.unique_records ? "" : '<div class="notice warn">No records have been imported. Import records under Protocol &amp; search before confirming.</div>'}`;
  else if (a.gate === GATE.SCREENING_COMPLETE) body = `<div class="kv"><dt>Records</dt><dd>${esc(d.records)}</dd><dt>Human decisions</dt><dd>${esc(d.human_decided)} (${esc(d.included)} included, ${esc(d.excluded)} excluded)</dd><dt>Human overrides of AI</dt><dd>${esc(d.human_overrides)}</dd><dt>Ungrounded AI evidence</dt><dd>${esc(d.ungrounded_evidence)}</dd></div>`;
  else if (a.gate === GATE.FULLTEXT_EXTRACTION_COMPLETE) body = `<div class="kv"><dt>Eligible reports</dt><dd>${esc(d.eligible_reports)}</dd><dt>Extracted</dt><dd>${esc(d.extracted)}</dd><dt>With conflicts</dt><dd>${esc(d.with_conflicts)}</dd></div>${extractionTable(d.extraction || {})}${gateRows(d.extraction || {})}`;
  else if (a.gate === GATE.RISK_OF_BIAS_COMPLETE) body = `${d.not_assessed ? `<div class="notice warn"><span>Risk of bias is not assessed in this review, by its protocol: ${esc(d.not_assessed)} Approving confirms that no included study is appraised.</span></div>` : ""}<div class="kv"><dt>Assessed</dt><dd>${esc(d.assessed)} / ${esc(d.eligible_reports)}</dd><dt>With uncertain domains</dt><dd>${esc(d.with_uncertain_domains)}</dd><dt>Human adjudicated</dt><dd>${esc(d.human_adjudicated)}</dd></div>${Object.entries(d.assessments || {}).map(([id, as]) => `<details><summary>${esc(id)} · ${esc(robByFramework(as).map(([name]) => label(name)).join(", "))}</summary>${robTables(as, false)}</details>`).join("")}`;
  else if (a.gate === GATE.SYNTHESIS_COMPLETE) body = `<div class="kv"><dt>Method</dt><dd>${esc(label(d.method || "—"))}</dd><dt>Groups</dt><dd>${esc(d.groups)}</dd><dt>Validation issues</dt><dd>${esc(d.validation_issues)}</dd></div>${d.synthesis ? `<details><summary>Synthesis output</summary><pre class="json">${esc(JSON.stringify(d.synthesis, null, 2))}</pre></details>` : ""}`;
  else if (a.gate === GATE.REPORT_COMPLETE) body = `<p>PRISMA counts ${d.reconciliation_errors ? `<b class="ground bad">have ${d.reconciliation_errors} inconsistencies</b>` : `<span class="ground ok">reconcile</span>`}. <a href="#stage/reporting">Review the report</a> before approving.</p>`;
  else if (a.gate === GATE.COMPLETE_REVIEW) body = `<p>All phases are approved. Completion re-validates human decisions, cross-phase links, PRISMA accounting and the audit trail.</p>${(d.warnings || []).length ? `<div class="notice warn">${d.warnings.length} warning${d.warnings.length === 1 ? "" : "s"} remain${d.warnings.length === 1 ? "s" : ""} — see the review summary.</div>` : ""}`;
  else if (a.kind === "search_revision") {
    const p = a.probe || {};
    body = `<p>The agent proposes changing the <b>${esc(a.source)}</b> query.
      ${a.change ? `Change type: <b>${esc(label(a.change))}</b>.` : ""} ${a.concept_block ? `Concept group: <b>${esc(a.concept_block)}</b>.` : ""}</p>
      <div class="notice">${esc(a.rationale || "No rationale given.")}</div>
      ${a.expected_effect ? `<p class="muted">Expected effect: ${esc(a.expected_effect)}</p>` : ""}
      <p>${p.error ? `<span class="ground bad">The query could not be tested against the database: ${esc(p.error)}</span>`
           : p.total_available !== null && p.total_available !== undefined
             ? `Tested against the database: this query would return <b>${esc(p.total_available)}</b> records.`
             : `<span class="muted">Not tested.</span>`}</p>
      ${probeComparison(a.agent_probes)}
      <div class="grid grid-2">
        <div><h4>Approved query</h4><pre class="json">${esc(a.previous_query || "(none)")}</pre></div>
        <div><h4>Proposed query</h4><pre class="json">${esc(a.proposed_query || "")}</pre></div>
      </div>
      <p class="muted">Approving changes the protocol's search for this database and re-runs it. Rejecting stops
      the agent proposing further changes for this database.</p>
      <p class="muted">Proposed by <code>${esc(a.model_version || "unknown model")}</code>.</p>`;
  }
  else if (a.kind === "selection") body = `<p>Report <code>${esc(a.target_id)}</code> — study design: <b>${esc(a.study_design || "unknown")}</b>. Choose the framework to apply.</p><div class="field"><label for="framework">Framework</label><select id="framework">${(a.frameworks || []).map((f) => `<option value="${esc(f.name)}">${esc(label(f.name))} — ${esc(f.designs.join(", "))}</option>`).join("")}</select></div>`;
  else if (a.kind === "adjudication") { const as = a.assessment || {}; body = `<p>Report <code>${esc(a.target_id)}</code> · ${esc(robByFramework(as).length > 1 ? "assessed under" : "framework")} <b>${esc(robByFramework(as).map(([name]) => label(name)).join(", ") || as.framework)}</b>. ${esc(a.reason || "")}</p>${as.not_assessable ? `<div class="notice warn">${esc(as.not_assessable)}</div>` : ""}${robTables(as, true)}`; }
  else if (a.gate === GATE.PLANNER_ESCALATION) body = `<p>The supervising model stopped before
      <code>${esc(a.deferred_action || "the next action")}</code> and asked for you.</p>
    <div class="notice warn">${esc(a.concern || "No concern was recorded.")}</div>
    ${a.rationale ? `<p class="muted">${esc(a.rationale)}</p>` : ""}
    <p class="muted">Raised by <code>${esc(a.model_version || "unknown model")}</code>. Approving lets the held
    action proceed; rejecting puts the review on hold so you can fix the problem first.</p>`;
  const warn = warningList(s.warnings);
  return `<div class="card attention"><div class="card-head"><h2>${esc(a.title)}</h2>${pill("awaiting_human", "your decision")}</div>${warn}${body}
    <form class="gateForm" data-gate="${esc(a.gate)}" data-gate-id="${esc(a.gate_id || "")}" data-kind="${esc(a.kind)}">
      <div class="field"><label>Note (required to reject)</label><textarea name="note"></textarea></div>
      <div class="row"><button class="btn-human" value="approve">${a.kind === "selection" ? "Use this framework" : a.kind === "adjudication" ? "Record adjudication" : "Approve"}</button><button class="btn-danger" value="reject" type="button">Reject</button></div></form></div>`;
}

function bindGateForms() {
  document.querySelectorAll(".gateForm").forEach((g) => {
    const submit = async (approved) => {
      const note = g.querySelector("[name=note]").value; const kind = g.dataset.kind;
      let decision = null; let payload = null;
      if (kind === "selection") decision = $("#framework").value;
      if (kind === "adjudication") {
        // One adjudication per instrument: its overall judgment and any domain
        // judgments changed. The first instrument's is also the decision itself.
        const byFramework = {};
        g.closest(".card").querySelectorAll(".overallJudgment").forEach((sel) => {
          const dj = {};
          g.closest(".card").querySelectorAll(`.domainJudgment[data-framework="${CSS.escape(sel.dataset.framework)}"]`)
            .forEach((d) => { if (d.value) dj[d.dataset.domain] = d.value; });
          byFramework[sel.dataset.framework] = { overall_judgment: sel.value || null, domain_judgments: dj };
        });
        const frameworks = Object.keys(byFramework);
        decision = frameworks.length ? byFramework[frameworks[0]].overall_judgment : null;
        payload = { by_framework: byFramework, domain_judgments: frameworks.length ? byFramework[frameworks[0]].domain_judgments : {} };
        if (approved && (!frameworks.length || frameworks.some((f) => !byFramework[f].overall_judgment))) {
          toast("Select an overall judgment for every framework", true); return;
        }
      }
      if (!approved && !note.trim()) { toast("A note is required to reject", true); return; }
      if (g.dataset.gate === GATE.COMPLETE_REVIEW && approved
          && !await askConfirm({ title: "Mark the review as complete?",
                                 message: "This is the final approval. A completed review is closed: its counts have been reported and changing a phase would change a stated result.",
                                 confirmText: "Complete review" })) return;
      try { await post("/api/gate", { approved, note, decision, gate_id: g.dataset.gateId, payload }); toast(approved ? "Approved" : "Rejected — the review is on hold until you resume it"); await refresh(true); }
      catch (err) { toast(err.message, true); }
    };
    g.onsubmit = (e) => { e.preventDefault(); submit(true); };
    const reject = g.querySelector(".btn-danger"); if (reject) reject.onclick = () => submit(false);
  });
  const resume = $("#resumeForm");
  if (resume) resume.onsubmit = async (e) => { e.preventDefault();
    try {
      const done = await post("/api/resume", { note: $("#resumeNote").value });
      const run = (done && done.run) || {};
      toast(run.started ? "Review resumed — the agents are running again"
        : `Review resumed; the agents did not start: ${run.reason || "nothing to run"}`, !run.started);
      await refresh(true);
    } catch (err) { toast(err.message, true); } };
}

const FOCUS_LABELS = { eligibility: "eligibility as written", methodology: "methodological rigour",
                       relevance: "evidence relevance" };

export { agentCard, setAside, adjudicationLine, robTable, robTables, robByFramework, extractionTable, gateCard, bindGateForms, FOCUS_LABELS, GATE };
