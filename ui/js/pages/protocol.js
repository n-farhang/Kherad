import { api, post } from "../api.js";
import { criterionSettings, criterionSettingsValue, displayCriterion, refreshCriterionSettings } from "../components/criterion_settings.js";
import { askText } from "../components/dialog.js";
import { extractionFormCard, bindExtractionForm } from "../components/extraction_form.js";
import { poolingSummary } from "../components/meta_analysis_settings.js";
import { modelPicker, modelValue, bindModelPickers, missingKeys, externalProviders, dataUseNotice, confirmDataLeavesMachine } from "../components/model_picker.js";
import { saveProtocolTemplate, loadProtocolTemplate } from "../components/protocol_template.js";
import { $, esc, label, toast, pill, badge } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* The protocol & criteria page.
 *
 * One long form had grown to hold the question, both criteria lists, a
 * setting per criterion, the databases, the risk-of-bias instruments, who runs
 * the review and a summary of how it is automated -- in one scroll, in one
 * colour, with every explanation at full length. It is the same content, laid
 * out the way it is used:
 *
 *   a header that is always visible -- the title, the question, whether the
 *   protocol is frozen, and the protocol at a glance;
 *   tabs, one per decision a reviewer makes, each a block with its own colour:
 *   inclusion green and exclusion red, the screening rules violet, the
 *   databases blue, risk of bias amber, the run settings neutral.
 *
 * The protocol tabs share one form, so a save still takes everything; the run
 * settings keep their own form, because approval does not freeze them. The
 * tab a reviewer was on is remembered per review, in this browser only. */

const TABS = [
  ["question", "Question"], ["criteria", "Eligibility criteria"], ["rules", "Screening rules"],
  ["prompts", "AI instructions"],
  ["sources", "Databases"], ["rob", "Risk of bias"], ["run", "Run settings"], ["automation", "Automation"]];
//: The tabs whose fields belong to the protocol form (and freeze on approval).
const PROTOCOL_TABS = new Set(["question", "criteria", "rules", "prompts", "sources", "rob"]);
const CHECKPOINTS = ["criteria", "search", "screening", "screening_approval", "eligibility", "extraction",
  "risk_bias", "synthesis", "reporting", "final"];

function storedTab(reviewId) {
  try { return localStorage.getItem(`kherad.protocolTab.${reviewId}`); } catch { return null; }
}
function storeTab(reviewId, tab) {
  try { localStorage.setItem(`kherad.protocolTab.${reviewId}`, tab); } catch { /* private window: not remembered */ }
}
function currentTab(o) {
  const tab = storedTab(o.review_id);
  return TABS.some(([key]) => key === tab) ? tab : "question";
}

const lines = (items) => (items || []).map((x) => String(x || "").trim()).filter(Boolean);

/* ------------------------------------------------------------------ header */

function executionMode(c) {
  const mode = (c.execution_policy || {}).mode || ((c.screening_policy || {}).human_required === false ? "automated" : "human_in_loop");
  return { automated: "Fully automated", human_in_loop: "Human in the loop", step_by_step: "Step by step" }[mode] || label(mode);
}

function header(o, c, locked) {
  const next = (o.workflow_version || 1) + 1;
  const rob = ((c.risk_of_bias_policy || {}).frameworks || []);
  const chip = (tone, value, text) => `<span class="proto-chip pc-${tone}"><b>${esc(value)}</b> ${esc(text)}</span>`;
  return `<div class="card proto-head">
    <div class="proto-head-top">
      <div class="proto-eyebrow">Protocol · version ${esc(o.workflow_version || 1)}</div>
      ${locked ? pill("completed", "approved · frozen") : pill("pending", "draft · editable until approved")}
    </div>
    <h2 class="proto-title">${esc(c.title || "Untitled review")}</h2>
    <blockquote class="proto-question">${esc(c.research_question || "No research question yet.")}</blockquote>
    <div class="proto-chips">
      ${chip("include", lines(c.inclusion_criteria).length, "inclusion criteria")}
      ${chip("exclude", lines(c.exclusion_criteria).length, "exclusion criteria")}
      ${chip("sources", (c.search_sources || []).length, (c.search_sources || []).length === 1 ? "database" : "databases")}
      ${chip("rob", rob.length || "any", rob.length === 1 ? "risk-of-bias instrument" : "risk-of-bias instruments")}
      ${chip("run", executionMode(c), "")}
    </div>
    ${locked ? `<details class="proto-frozen"><summary>Frozen for version ${esc(o.workflow_version)}. Saving declares
      version ${esc(next)} — nothing already decided is withdrawn.</summary>
      <p>Every record decision, extraction and assessment keeps the version it was taken under, and the review reopens
      at the new one${o.status === "completed" ? ", which is how a completed review is reopened" : ""}. Criteria approval
      is taken back only if you actually change a criterion, the question, the sources or the search.</p></details>` : ""}
  </div>`;
}

function tabsRow(active) {
  return `<div class="tabs-row proto-tabs" role="tablist">${TABS.map(([key, text]) => `<button type="button" role="tab"
    class="tab proto-tab pt-${key}${key === active ? " is-active" : ""}" data-proto-tab="${key}"
    aria-selected="${key === active}">${esc(text)}</button>`).join("")}</div>`;
}

/* ------------------------------------------------------------------ protocol tabs */

function questionPanel(c) {
  const pico = [["Population", c.population], ["Intervention / exposure", c.intervention], ["Comparator", c.comparator],
    ["Outcomes", (c.outcomes || []).join("; ")], ["Study designs", (c.study_designs || []).join("; ")]]
    .filter(([, v]) => v && String(v).trim());
  return `<div class="proto-block b-question">
      <div class="field"><label for="title">Title</label><input type="text" id="title" value="${esc(c.title || "")}"></div>
      <div class="field"><label for="question">Research question</label>
        <textarea id="question" rows="4">${esc(c.research_question || "")}</textarea>
        <small class="muted">The question every screener and assessor is shown alongside the criteria.</small></div>
    </div>
    ${pico.length ? `<div class="proto-block b-question"><h3 class="proto-block-title">PICO</h3>
      <dl class="pico">${pico.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl></div>` : ""}`;
}

function critCards(items, kind) {
  const list = lines(items);
  if (!list.length) return `<p class="muted crit-empty">None yet — add them below, one per line.</p>`;
  return `<ol class="crit-cards">${list.map((text, i) => `<li class="crit-card cc-${kind}">
    <span class="crit-id">${kind === "include" ? "I" : "E"}${i + 1}</span><span>${esc(displayCriterion(text))}</span></li>`).join("")}</ol>`;
}

function criteriaPanel(c) {
  const column = (kind, id, title, rule, items) => `<div class="proto-block b-${kind}">
    <div class="crit-head"><h3 class="proto-block-title">${esc(title)}</h3><span class="crit-rule">${esc(rule)}</span></div>
    <div id="${id}Preview">${critCards(items, kind)}</div>
    <details class="crit-edit"><summary>Edit ${esc(title.toLowerCase())}</summary>
      <textarea id="${id}" rows="10" aria-label="${esc(title)}, one per line">${esc((items || []).join("\n"))}</textarea>
      <small class="muted">One criterion per line.</small></details></div>`;
  return `<div class="grid grid-2 proto-criteria">
    ${column("include", "inclusion", "Inclusion criteria", "all must be met", c.inclusion_criteria)}
    ${column("exclude", "exclusion", "Exclusion criteria", "any one excludes", c.exclusion_criteria)}</div>
    <div class="proto-block b-glossary"><h3 class="proto-block-title">Glossary</h3>
      <p class="muted">How this review uses its terms: definitions, synonyms, borderline cases. Every screener and
        full-text assessor reads the criteria with these meanings. Part of the protocol: it freezes with the criteria.</p>
      <textarea id="glossary" rows="5" aria-label="Glossary, one term per line"
        placeholder="Actigraphy: wrist- or hip-worn accelerometry recorded for at least 24 hours; not step counters">${esc((c.glossary || []).join("\n"))}</textarea>
      <small class="muted">One term and its meaning per line, up to 40.</small></div>`;
}

function rulesPanel(c) {
  return `<div class="proto-explain">
      <div class="explain-card"><b>Full text only</b><p>For a criterion a title and abstract cannot settle — peer-review
        status, a separately reported result, the recording setting. Screening does not ask it; the full-text assessors
        judge every criterion.</p></div>
      <div class="explain-card"><b>Core terms</b><p>For an inclusion criterion the review cannot do without: the words a
        record about it would use. A record is excluded at screening only when a screener judges the criterion absent
        <i>and</i> none of these words is in its title or abstract — never on the title alone.
        <code>actigraph</code> also finds “actigraphy”.</p></div>
    </div>
    <div class="proto-block b-rules"><h3 class="proto-block-title">Each criterion</h3>
      <div id="criterionSettings">${criterionSettings(c.inclusion_criteria, c.exclusion_criteria, c.fulltext_only_criteria, c.core_criteria)}</div>
      <small class="muted">Both settings are part of the protocol and freeze with the criteria.</small></div>`;
}

// What the screeners and full-text assessors are told to look for, in the
// review's own words where it has them. Only these pieces: how the system works
// (the answer format, quoting, untrusted text, reading a paper in parts) is not
// a review's to change. Saved with the protocol, and frozen with it.
function promptsPanel(locked) {
  const pieces = (app.prompts && app.prompts.pieces) || [];
  if (!pieces.length) return `<p class="muted">The AI instructions could not be loaded.</p>`;
  return `<div class="proto-explain"><div class="explain-card"><b>What the agents look for</b><p>Each box is what one
      part of the screening prompt says. Leave it as it is to use the default, or write this review's own wording;
      clear a box to go back to the default. Every decision made with your wording records that it was used.
      These freeze with the criteria.</p></div></div>
    ${pieces.map((p) => `<div class="proto-block b-prompt"><h3 class="proto-block-title">${esc(p.label)}
        ${p.current ? `<span class="badge">this review's wording</span>` : `<span class="muted">default</span>`}</h3>
      <textarea data-prompt-key="${esc(p.key)}" data-default="${esc(p.default)}" rows="5" ${locked ? "disabled" : ""}
        aria-label="${esc(p.label)}">${esc(p.current || p.default)}</textarea></div>`).join("")}`;
}

// The review's own wording: every box that differs from its default. A box left
// as the default, or cleared, sends nothing for that piece, which restores it.
function promptOverridesValue() {
  const boxes = [...document.querySelectorAll("[data-prompt-key]")];
  if (!boxes.length) return undefined;
  const squash = (text) => String(text || "").split(/\s+/).filter(Boolean).join(" ");
  return Object.fromEntries(boxes
    .map((box) => [box.dataset.promptKey, squash(box.value)])
    .filter(([, text], i) => text && text !== squash(boxes[i].dataset.default)));
}

function sourcesPanel(c, o) {
  const known = (app.sources && app.sources.sources) || (o.capabilities.sources || []).map((name) => ({ name, label: name }));
  return `<div class="proto-block b-sources"><h3 class="proto-block-title">Databases searched</h3>
    <div class="src-tiles">${known.map((src) => `<label class="src-tile"><input type="checkbox" name="source" value="${esc(src.name)}"
      ${(c.search_sources || []).includes(src.name) ? "checked" : ""}><span>${esc(src.label || src.name)}</span></label>`).join("")}</div>
    <small class="muted">The exact query for each database, in its own syntax, is written on the
      <a href="#stage/search">Search</a> stage.</small></div>`;
}

// Chosen here rather than at a checkpoint halfway through: the instrument
// decides which domains a report is judged on, so it is a methodological
// commitment that belongs with the criteria, stated once and cited in the
// write-up. Each one carries what it judges and the published tool its domains
// follow, because choosing between them on the name alone is not a choice.
function riskOfBiasField(c, o, locked) {
  const catalogue = o.risk_frameworks || [];
  if (!catalogue.length) return `<p class="muted">No risk-of-bias instruments are available.</p>`;
  const policy = c.risk_of_bias_policy || {};
  const chosen = policy.frameworks || (c.risk_of_bias_framework ? [c.risk_of_bias_framework] : []);
  const human = policy.human_adjudication;
  return `<div class="proto-block b-rob"><h3 class="proto-block-title">Instruments</h3>
    <p class="muted" style="margin:.1rem 0 .6rem">Each report is assessed under every instrument you select that
      its study design fits, each separately; a report no selected instrument fits goes to the default below, or to you.
      Leaving all unchecked lets each report's design choose from every instrument.</p>
    <div class="rob-choices">${catalogue.map((f) => `<label class="rob-choice">
      <span class="rob-choice-head"><input type="checkbox" name="robFramework" value="${esc(f.name)}"
        ${chosen.includes(f.name) ? "checked" : ""} ${locked ? "disabled" : ""}>
        <b>${esc(f.label || label(f.name))}</b>
        <span class="muted">${esc((f.designs || []).join(", "))}</span></span>
      <span class="rob-choice-body">${esc(f.summary)}</span>
      ${f.adapted ? `<span class="rob-choice-cite">Adapted from ${esc(f.instrument)}, not the published tool: ${esc(f.adaptation)}.</span>` : ""}
      <span class="rob-choice-cite">${esc(f.citation)}</span>
      <span class="rob-choice-cite">Domains: ${esc((f.domains || []).map(label).join(", "))}</span>
    </label>`).join("")}</div></div>
    <div class="proto-block b-rob"><h3 class="proto-block-title">When the instruments do not settle it</h3>
      <div class="grid grid-2">
        <div class="field"><label for="robDefault">With none selected, when a report's design does not decide</label>
          <select id="robDefault" ${locked ? "disabled" : ""}>
            <option value="">Ask me about that report</option>
            ${catalogue.map((f) => `<option value="${esc(f.name)}"${policy.default === f.name ? " selected" : ""}>Use ${esc(f.label || label(f.name))}</option>`).join("")}
          </select></div>
        <div class="field"><label for="robHuman">Uncertain domains</label>
          <select id="robHuman" ${locked ? "disabled" : ""}>
            <option value=""${human === undefined || human === null ? " selected" : ""}>Follow the review's run mode</option>
            <option value="true"${human === true ? " selected" : ""}>Bring every uncertain domain to me</option>
            <option value="false"${human === false ? " selected" : ""}>Run fully automated, recording the uncertainty</option>
          </select></div></div></div>
    <div class="proto-block b-rob"><h3 class="proto-block-title">This review's own checklist</h3>
      <p class="muted" style="margin:.1rem 0 .6rem">Where no published instrument asks what matters for the studies this
        review includes, write the questions yourself, as short domain names. Every included report is then judged
        on each, low, some concerns, high or unclear, with the passage it rests on, and you adjudicate as for any
        instrument. It is reported as this review's own checklist, never as a published tool. Once saved it appears
        among the instruments above, selected.</p>
      <div class="grid grid-2">
        <div class="field"><label for="robChecklistName">Name</label>
          <input type="text" id="robChecklistName" value="${esc((policy.checklist || {}).name || "")}" ${locked ? "disabled" : ""}
            placeholder="Prototype evaluation checklist"></div>
        <div class="field"><label for="robChecklistDomains">Domains, one per line (2 to 12; empty: no checklist)</label>
          <textarea id="robChecklistDomains" rows="4" ${locked ? "disabled" : ""}
            placeholder="measurement set-up described&#10;baseline compared&#10;operating conditions reported&#10;data and design available">${esc(((policy.checklist || {}).domains || []).join("\n"))}</textarea></div></div></div>
    <div class="proto-block b-rob"><h3 class="proto-block-title">Or: not assessed in this review</h3>
      <p class="muted" style="margin:.1rem 0 .6rem">These instruments were built for health studies. Where none fits the
        studies this review includes, such as hardware prototypes or benchmark evaluations, say why risk of bias is
        not assessed. No report is then appraised, the phase goes straight to its sign-off, and the report states
        the reason. Clear the instruments above to use this.</p>
      <div class="field"><label for="robNotAssessed">Why risk of bias is not assessed (empty: it is assessed)</label>
        <input type="text" id="robNotAssessed" value="${esc(policy.not_assessed || "")}" ${locked ? "disabled" : ""}
          placeholder="No instrument exists for the designs included"></div></div>`;
}

function saveBar(o, locked) {
  const next = (o.workflow_version || 1) + 1;
  return `<div class="proto-savebar">
    <button class="btn-primary" data-new-version="${locked ? "1" : "0"}">${locked ? `Save as version ${esc(next)}` : "Save protocol"}</button>
    <button type="button" class="btn" id="saveTemplate" title="The question, criteria and search, to start another review from">Save as template</button>
    ${locked ? "" : `<button type="button" class="btn btn-ghost" id="loadTemplate" title="Fill this protocol from a saved template">Load a saved protocol</button>`}
    <span class="muted proto-savebar-note">${locked ? `Frozen in version ${esc(o.workflow_version)}: saving declares version ${esc(next)}.`
      : "Saves every protocol tab at once."}</span></div>`;
}

/* ------------------------------------------------------------------ run settings */

function runSettings(c, o) {
  const pol = c.screening_policy || {};
  const cat = app.models || null;
  const models = pol.models && pol.models.length === 3 ? pol.models : ["", "", ""];
  const elig = pol.eligibility_models && pol.eligibility_models.length === 3 ? pol.eligibility_models : ["", "", ""];
  const deployment = cat && cat.local_model ? `this workspace's model (${cat.local_model})` : "this workspace's model";
  const pick = (id, key, text, inherit) => `<div class="field"><label for="${id}">${esc(text)}</label>
    ${modelPicker(cat, { id, value: pol[key] || "", inherit })}</div>`;
  const mode = pol.review_mode || "after_screening";
  const xmode = (app.phases && app.phases.execution_mode) || (pol.human_required === true ? "human_in_loop" : "automated");
  const xcps = (app.phases && app.phases.human_checkpoints) || (xmode === "automated" ? [] : ["screening", "eligibility", "risk_bias", "final"]);
  // Unlike the protocol, these stay editable after approval: they say who
  // screens and when you are asked, not what is being asked.
  return `<form id="runSettingsForm" class="proto-run">
    <p class="proto-run-note">${pill("pending", "editable while the review runs")} These change how the protocol is
      executed, not what it asks, so approval does not freeze them.</p>
    <div class="proto-block b-run"><h3 class="proto-block-title">Who decides, and when</h3>
      <div class="choices">
        <label class="choice c-exclude"><input type="radio" name="mode" value="automated" ${xmode === "automated" ? "checked" : ""}>
          <span><b>Fully automated</b><br><small>the agents decide everything, recorded as automated</small></span></label>
        <label class="choice c-include"><input type="radio" name="mode" value="human_in_loop" ${xmode === "human_in_loop" ? "checked" : ""}>
          <span><b>Human in the loop</b><br><small>runs on its own, stops at the approval points you tick</small></span></label>
        <label class="choice"><input type="radio" name="mode" value="step_by_step" ${xmode === "step_by_step" ? "checked" : ""}>
          <span><b>Step by step</b><br><small>you run one phase at a time</small></span></label>
      </div>
      <div class="field" id="checkpointBoxes" ${xmode === "automated" ? "hidden" : ""}><label>Approval points where a person decides</label>
        <div class="checks checks-inline">${CHECKPOINTS.map((cp) => `<label class="cp-chip"><input type="checkbox" name="checkpoint" value="${cp}" ${xcps.includes(cp) ? "checked" : ""}> ${esc(label(cp))}</label>`).join("")}</div>
        <small class="muted">Everything else is the agents', recorded as the automated decision and kept separate from
          any reviewer's decision, so a machine's call is never read as yours.</small></div>
      <div class="grid grid-2">
        <div class="field"><label for="reviewMode">When are you asked?</label>
          <select id="reviewMode">
            <option value="after_screening" ${mode === "after_screening" ? "selected" : ""}>After screening — the agents screen every record first</option>
            <option value="per_record" ${mode === "per_record" ? "selected" : ""}>Per record — stop and ask after each one</option>
          </select></div>
        <div class="field"><label for="reviewers">Human reviewers (one per line, up to two: Reviewer 1, then Reviewer 2)</label>
          <textarea id="reviewers" rows="3" placeholder="${esc(o.reviewer || "")}">${esc((c.reviewers || []).join("\n"))}</textarea>
          <small class="muted">Two or three names make every decision independent; a disagreement waits under
            <b>Reviewer conflicts</b>.</small></div></div></div>
    <div class="proto-block b-run"><h3 class="proto-block-title">What extraction collects into</h3>
      <div class="field"><label for="extractionFormShape">Shape of the extraction</label>
        <select id="extractionFormShape">
          <option value="relational"${(pol.extraction_form || "relational") === "relational" ? " selected" : ""}>Comparison structure and fields: arms, outcomes and results with their intervals</option>
          <option value="fields"${pol.extraction_form === "fields" ? " selected" : ""}>Fields only: the extraction form's fields and rows</option>
          <option value="targeted"${pol.extraction_form === "targeted" ? " selected" : ""}>One analysis group at a time: each declared outcome under each comparison, asked of every report</option>
        </select>
        <small class="muted">The comparison structure is built for studies that compare groups of participants, such as
          trials and cohorts, and is what a meta-analysis of them needs. A review of studies with no arms, such as
          hardware prototypes or benchmark evaluations, is better served by fields only, with the results as rows
          of the extraction form. Applies to reports extracted from now on.</small></div></div>
    <div class="proto-block b-run"><h3 class="proto-block-title">Models</h3>
      <p class="muted">Every role can run on its own model, from any provider this workspace has a key for.
        Reasoning models are marked; prefer them for screening and eligibility.</p>
      ${pick("defaultModel", "default_model", "Review default model", deployment)}
      <div class="field"><label>AI screeners</label>
        <div class="grid grid-3">${models.map((m, i) => modelPicker(cat, { cls: "model-slot", slot: i, value: m, inherit: "review default" })).join("")}</div>
        <small class="muted">Three AI screeners screen independently; three model families make their agreement real evidence.</small></div>
      <div class="field"><label>Full-text AI assessors</label>
        <div class="grid grid-3">${elig.map((m, i) => modelPicker(cat, { cls: "elig-slot", slot: i, value: m, inherit: "same as screening" })).join("")}</div></div>
      <div class="grid grid-2">
        ${pick("extractionModel", "extraction_model", "Extraction", "review default")}
        ${pick("riskBiasModel", "risk_bias_model", "Risk of bias", "review default")}
        ${pick("riskBiasSecondModel", "risk_bias_second_model", "Second risk-of-bias assessor", "a screening model other than the first assessor's")}
        ${pick("synthesisModel", "synthesis_model", "Synthesis (harmonising outcomes)", "review default")}
        ${pick("searchModel", "search_model", "Search strategy model", "review default")}
        ${pick("plannerModel", "planner_model", "Supervising model", "the deployment's supervising model, if it has one")}</div>
      <div class="field"><label for="fallbackModels">Fallback models <small class="muted">(optional, comma-separated)</small></label>
        <input type="text" id="fallbackModels" value="${esc((pol.fallback_models || []).join(", "))}" placeholder="muse-glimmer:latest">
        <small class="muted">When an AI assessor's model keeps failing, the coordinating agent decides how to recover: it can move that
          assessor to another of this review's models (the ones above, these, or this workspace's own model), or leave the item
          to you. Every substitution is recorded.</small></div>
      <small class="muted">Which model decided is recorded on every assessment. API keys stay in <code>.env</code>, never in the review.</small>
      ${missingKeys(cat)}
      ${dataUseNotice()}</div>
    <div class="proto-block b-run"><h3 class="proto-block-title">How the AI assessors work</h3>
      <div class="checks">
        <label><input type="checkbox" id="deliberation" ${pol.deliberation === false ? "" : "checked"}> Disagreeing AI assessors discuss the record before you see it
          <small class="muted">— each reads the others' reasoning and may change position; the independent round is kept and the discussion never decides the record</small></label>
        <label><input type="checkbox" id="titleOnly" ${pol.title_only_when_no_abstract === false ? "" : "checked"}> A record with no abstract is assessed on its title
          <small class="muted">— marked as decided on the title alone, and counted in the report; unticked, it is left uncertain for you</small></label>
        <label><input type="checkbox" id="narrativeAgents" ${pol.narrative_agents ? "checked" : ""}> AI agents write the results narrative
          <small class="muted">— one model writes each paragraph from the review's facts, a second reads it for anything the records do not say, and the first revises; every number and citation is still put in by the software, and a paragraph that fails a check stays as the software wrote it</small></label>
      </div></div>
    <div class="proto-savebar"><button class="btn-primary">Save run settings</button>
      <span class="muted proto-savebar-note">Applies from the next step of a running review.</span></div></form>`;
}

function automationPanel(c, o) {
  const cap = o.capabilities || {};
  const pol = c.screening_policy || {};
  const synth = c.synthesis_strategy || {};
  const rob = ((c.risk_of_bias_policy || {}).frameworks || []).map(label).join(", ") || c.risk_of_bias_framework || "any, chosen from the study design";
  return `<div class="grid grid-2">
    <div class="proto-block b-auto"><h3 class="proto-block-title">Models and prompts</h3>
      <dl class="kv"><dt>AI assessors</dt><dd><code>${esc(cap.model_version || "—")}</code></dd>
        <dt>Prompt version</dt><dd><code>${esc(cap.prompt_version || "—")}</code></dd>
        <dt>Extraction form</dt><dd>${esc(label(pol.extraction_form || "relational"))}</dd>
        <dt>Run mode</dt><dd>${esc(executionMode(c))}</dd>
        <dt>Risk-of-bias instruments</dt><dd>${esc(rob)}</dd></dl></div>
    <div class="proto-block b-auto"><h3 class="proto-block-title">Synthesis strategy</h3>
      <dl class="kv">${poolingSummary(synth)}</dl>
      <p class="muted"><a href="#stage/synthesis">Change on the synthesis page</a></p></div>
    ${extractionFormCard(c)}</div>`;
}

/* ------------------------------------------------------------------ page */

function stageProtocol() {
  const o = app.overview; const c = o.config; const locked = o.criteria_approved;
  const active = currentTab(o);
  const panel = (key, body) => `<section class="proto-panel" data-proto-panel="${key}" role="tabpanel" ${key === active ? "" : "hidden"}>${body}</section>`;
  return `<div class="proto" data-active-tab="${esc(active)}">
    ${header(o, c, locked)}
    <div class="card proto-body">${tabsRow(active)}
      <form id="configForm" class="proto-form" ${PROTOCOL_TABS.has(active) ? "" : "hidden"}>
        ${panel("question", questionPanel(c))}
        ${panel("criteria", criteriaPanel(c))}
        ${panel("rules", rulesPanel(c))}
        ${panel("prompts", promptsPanel(locked))}
        ${panel("sources", sourcesPanel(c, o))}
        ${panel("rob", riskOfBiasField(c, o, false))}
        ${saveBar(o, locked)}
      </form>
      ${panel("run", runSettings(c, o))}
      ${panel("automation", automationPanel(c, o))}
    </div></div>`;
}

function showTab(tab) {
  const root = document.querySelector(".proto"); if (!root) return;
  root.dataset.activeTab = tab;
  root.querySelectorAll("[data-proto-tab]").forEach((b) => {
    const on = b.dataset.protoTab === tab; b.classList.toggle("is-active", on); b.setAttribute("aria-selected", String(on));
  });
  root.querySelectorAll("[data-proto-panel]").forEach((p) => { p.hidden = p.dataset.protoPanel !== tab; });
  const form = $("#configForm"); if (form) form.hidden = !PROTOCOL_TABS.has(tab);
  storeTab(app.overview.review_id, tab);
}

function bindRunSettings() {
  const rf = $("#runSettingsForm"); if (!rf) return;
  bindModelPickers(rf);
  rf.querySelectorAll("[name=mode]").forEach((r) => (r.onchange = () => {
    const boxes = $("#checkpointBoxes"); if (boxes) boxes.hidden = r.value === "automated" && r.checked;
  }));
  rf.onsubmit = async (e) => {
    e.preventDefault();
    const mode = (document.querySelector("[name=mode]:checked") || {}).value || "automated";
    const eligSlots = [...document.querySelectorAll(".elig-slot")].map(modelValue);
    const defaultModel = modelValue($("#defaultModel"));
    // A screening slot left on "review default" runs on the review's default,
    // or the workspace's model; all three left there stores nothing.
    const fallback = defaultModel || ((app.models && app.models.local_model) || "");
    const screenSlots = [...document.querySelectorAll(".model-slot")].map(modelValue);
    const body = {
      default_model: defaultModel || null,
      models: screenSlots.some(Boolean) ? screenSlots.map((m) => m || fallback) : null,
      // Blank means "the screening models"; a partial set is sent as is so the
      // server's "exactly three" refusal says so rather than a silent fallback.
      eligibility_models: eligSlots.some(Boolean) ? eligSlots : null,
      extraction_model: modelValue($("#extractionModel")) || null,
      ...($("#extractionFormShape") ? { extraction_form: $("#extractionFormShape").value } : {}),
      risk_bias_model: modelValue($("#riskBiasModel")) || null,
      risk_bias_second_model: modelValue($("#riskBiasSecondModel")) || null,
      synthesis_model: modelValue($("#synthesisModel")) || null,
      search_model: modelValue($("#searchModel")) || null,
      planner_model: modelValue($("#plannerModel")) || null,
      fallback_models: $("#fallbackModels") ? ($("#fallbackModels").value.split(",").map((x) => x.trim()).filter(Boolean)) : undefined,
      review_mode: $("#reviewMode").value,
      deliberation: $("#deliberation").checked,
      narrative_agents: $("#narrativeAgents").checked,
      title_only_when_no_abstract: $("#titleOnly").checked,
      reviewers: $("#reviewers").value.split("\n").map((x) => x.trim()).filter(Boolean),
      execution_policy: { mode, human_checkpoints: mode === "automated" ? []
        : [...document.querySelectorAll("[name=checkpoint]:checked")].map((x) => x.value) } };
    const refs = [body.default_model, ...(body.models || []), ...(body.eligibility_models || []), body.extraction_model,
      body.risk_bias_model, body.risk_bias_second_model, body.synthesis_model, body.search_model, body.planner_model, ...(body.fallback_models || [])];
    if (!(await confirmDataLeavesMachine(externalProviders(refs, app.models), app.models))) return;
    try {
      const saved = await post("/api/config", body);
      // The agents are composed from these settings, so a save that did not
      // recompose them has not taken effect no matter what the form now shows.
      toast(saved.restart_required
        ? "Run settings saved — restart the workspace for the agents to use them"
        : "Run settings saved", saved.restart_required);
      await refresh(true);
    } catch (err) { toast(err.message, true); }
  };
}

function bindProtocol() {
  document.querySelectorAll("[data-proto-tab]").forEach((b) => (b.onclick = () => showTab(b.dataset.protoTab)));
  bindRunSettings();
  bindExtractionForm();
  const save = $("#saveTemplate");
  if (save) save.onclick = () => saveProtocolTemplate().catch((err) => toast(err.message, true));
  const load = $("#loadTemplate");
  if (load) load.onclick = () => loadProtocolTemplate();
  const cf = $("#configForm"); if (!cf) return;
  [["#inclusion", "include"], ["#exclusion", "exclude"]].forEach(([id, kind]) => {
    const area = $(id); if (!area) return;
    area.oninput = () => {
      const preview = $(`${id}Preview`);
      if (preview) preview.innerHTML = critCards(area.value.split("\n"), kind);
      refreshCriterionSettings();
    };
  });
  cf.onsubmit = async (e) => {
    e.preventDefault();
    const body = { title: $("#title").value, research_question: $("#question").value,
      inclusion_criteria: $("#inclusion").value.split("\n").map((x) => x.trim()).filter(Boolean),
      exclusion_criteria: $("#exclusion").value.split("\n").map((x) => x.trim()).filter(Boolean),
      fulltext_only_criteria: criterionSettingsValue().tagged,
      core_criteria: criterionSettingsValue().core,
      glossary: $("#glossary") ? $("#glossary").value.split("\n").map((x) => x.trim()).filter(Boolean) : undefined,
      prompt_overrides: promptOverridesValue(),
      search_sources: [...document.querySelectorAll("[name=source]:checked")].map((x) => x.value) };
    const robHuman = $("#robHuman");
    if (robHuman) {
      body.risk_of_bias_policy = {
        frameworks: [...document.querySelectorAll("[name=robFramework]:checked")].map((x) => x.value),
        default: $("#robDefault").value || null,
        human_adjudication: robHuman.value === "" ? null : robHuman.value === "true",
        not_assessed: ($("#robNotAssessed") ? $("#robNotAssessed").value.trim() : "") || null,
      };
      const domains = ($("#robChecklistDomains") ? $("#robChecklistDomains").value : "").split("\n").map((d) => d.trim()).filter(Boolean);
      if (domains.length) body.risk_of_bias_policy.checklist = { name: ($("#robChecklistName").value || "").trim() || "Review checklist", domains };
    }
    const newVersion = cf.querySelector("[data-new-version]").dataset.newVersion === "1";
    if (newVersion) {
      // A version is what a decision is attributable to, so declaring one is
      // itself a decision and the ledger wants its reason.
      const note = await askText({
        title: `Declare configuration version ${(app.overview.workflow_version || 1) + 1}?`,
        message: "Nothing already decided is withdrawn. The review reopens at the new version, and its final "
          + "approval is given up, because that sign-off belonged to the version being superseded.",
        label: "Why a new version? (recorded in the audit trail)", confirmText: "Declare version" });
      if (note === null) return;
      try {
        const made = await post("/api/config/version", { payload: body, note });
        toast(made.criteria_reapproval_required
          ? `Version ${made.version} — a protocol field changed, so the criteria need approving again`
          : `Version ${made.version} — the review is open again; restart the workspace for the agents to use it`,
        true);
        await refresh(true);
      } catch (err) { toast(err.message, true); }
      return;
    }
    try {
      const saved = await post("/api/config", body);
      // Saying only "saved" would be a half-truth when the running agents are
      // still composed from the protocol as it stood when the workspace started.
      toast(saved.restart_required
        ? "Protocol saved — restart the workspace for the agents to use it"
        : "Protocol saved", saved.restart_required);
      await refresh(true);
    } catch (err) { toast(err.message, true); }
  };
}

export { stageProtocol, bindProtocol };
