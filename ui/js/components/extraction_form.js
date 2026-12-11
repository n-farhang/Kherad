import { api, post } from "../api.js";
import { $, esc, label, toast } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* The extraction form: what is collected from each included report.
 *
 * A form is more than its field names. A field may have a definition, saying what it
 * means where the name does not; a list of options, so its value is chosen and not
 * worded freely; and a group, naming the fields that repeat together, so a paper with
 * six parameters gives six rows. A group may say what one row of it is. All of this
 * could be written only in a protocol file, so a review made on this page extracted
 * one free-text value per field whatever the review needed.
 *
 * A model can propose the form from the review's question and criteria, in the review's
 * own field of study. The proposal fills the editor and is marked as one; nothing is
 * saved until the reviewer saves it, since what a review collects is theirs to decide.
 *
 * The form is a run setting (extraction_schema): editable after the criteria are
 * approved, and applied to reports extracted from then on. The draft is held here, not
 * in the DOM: the page is rebuilt by background polls, and a definition half typed must
 * not vanish with it. */

const draft = { rows: null, groups: null, proposal: null, asking: false };
const BLANK = { name: "", group: "", options: "", definition: "" };

/** The saved form as the editor's rows, and what one row of each group is. */
function rowsOfForm(schema) {
  const form = schema && !Array.isArray(schema) ? schema : { fields: schema || [] };
  const groupOf = {};
  Object.entries(form.groups || {}).forEach(([group, members]) => members.forEach((name) => { groupOf[name] = group; }));
  const definitions = form.definitions || {};
  return { rows: (form.fields || []).map((name) => ({ name, group: groupOf[name] || "",
                                                       options: ((form.choices || {})[name] || []).join("\n"),
                                                       definition: definitions[name] || "" })),
           groups: Object.fromEntries(Object.keys(form.groups || {}).map((group) => [group, definitions[group] || ""])) };
}

/** The editor's rows as the form the server takes; whatever else the saved form holds is kept. */
function formOf(rows, groupDefinitions, saved) {
  const base = saved && !Array.isArray(saved) ? saved : {};
  const fields = [], groups = {}, choices = {}, definitions = {};
  rows.forEach((row) => {
    const name = row.name.trim(); if (!name || fields.includes(name)) return;
    fields.push(name);
    const group = row.group.trim(); if (group) (groups[group] = groups[group] || []).push(name);
    const options = row.options.split("\n").map((o) => o.trim()).filter(Boolean);
    if (options.length) choices[name] = options;
    if (row.definition.trim()) definitions[name] = row.definition.trim();
  });
  Object.keys(groups).forEach((group) => {
    const text = ((groupDefinitions || {})[group] || "").trim(); if (text) definitions[group] = text;
  });
  return { ...base, fields, groups, choices, definitions };
}

function editorRow(row, i) {
  return `<div class="form-row" data-form-row="${i}">
    <div class="field"><label for="formName${i}">Field</label>
      <input type="text" id="formName${i}" data-form-field="name" value="${esc(row.name)}" placeholder="Parameter value">
      <label for="formGroup${i}">Repeats in group</label>
      <input type="text" id="formGroup${i}" data-form-field="group" list="formGroups" value="${esc(row.group)}" placeholder="Parameters"></div>
    <div class="field"><label for="formDef${i}">What it means</label>
      <textarea id="formDef${i}" data-form-field="definition" rows="4" placeholder="The central estimate as the report prints it.">${esc(row.definition)}</textarea></div>
    <div class="field"><label for="formOptions${i}">Options, one per line</label>
      <textarea id="formOptions${i}" data-form-field="options" rows="4" placeholder="Mean&#10;Median&#10;Unspecified">${esc(row.options)}</textarea></div>
    <button type="button" class="btn-sm" data-form-remove="${i}" aria-label="Remove this field">Remove</button></div>`;
}

function groupRows(rows, groups) {
  const named = [...new Set(rows.map((row) => row.group.trim()).filter(Boolean))];
  return `<datalist id="formGroups">${named.map((g) => `<option value="${esc(g)}"></option>`).join("")}</datalist>
    ${named.map((group, i) => `<div class="field"><label for="formGroupDef${i}">What one row of “${esc(group)}” is</label>
      <textarea id="formGroupDef${i}" data-form-group="${esc(group)}" rows="3"
        placeholder="One row for each estimate the report makes from its own data.">${esc((groups || {})[group] || "")}</textarea></div>`).join("")}`;
}

/** What the model proposed and why, above the editor it filled, until the form is saved. */
function proposalNote(proposal) {
  if (!proposal) return "";
  return `<div class="notice"><span><b>Proposed by a model</b> (<code>${esc(proposal.model_version || "")}</code>), not saved.
    ${proposal.rationale ? esc(proposal.rationale) : ""} Change what does not fit your review, then save the form.</span></div>`;
}

function editorBody(rows, groups) {
  return `${proposalNote(draft.proposal)}<div id="formRows">${(rows.length ? rows : [BLANK]).map(editorRow).join("")}</div>
    <button type="button" class="btn-sm" id="formAdd">Add a field</button>
    <div id="formGroupRows">${groupRows(rows, groups)}</div>`;
}

/** The card on the protocol page: the fields as they stand, and the editor folded under them. */
function extractionFormCard(c) {
  const saved = rowsOfForm(c.extraction_schema);
  const rows = draft.rows || saved.rows, groups = draft.groups || saved.groups;
  const repeating = Object.keys((c.extraction_schema || {}).groups || {});
  return `<div class="proto-block b-auto proto-span" id="extractionForm"><h3 class="proto-block-title">Extraction form <span class="muted">(${esc(saved.rows.length)} field${saved.rows.length === 1 ? "" : "s"})</span></h3>
    ${saved.rows.length ? `<div class="field-chips">${saved.rows.map((f) => `<span class="field-chip">${esc(label(f.name))}</span>`).join("")}</div>`
      : `<p class="muted">No extraction form yet: nothing is asked of an included report.</p>`}
    ${repeating.length ? `<p class="muted">Extracted row by row: ${esc(repeating.join(", "))}.</p>` : ""}
    <details ${draft.rows || draft.asking ? "open" : ""}><summary>Edit the form</summary>
      <p class="muted">A field with options is chosen from them, after the report's rows are found, and is not
        quoted. Fields that repeat together share a group's name: a report then gives one row of them for each
        instance, and the group can say what one row is. A group needs at least one field without options.
        The form applies to reports extracted from now on; re-run extraction to apply it to the others.</p>
      <div id="formEditor">${editorBody(rows, groups)}</div>
      <div class="actions"><button type="button" class="btn btn-sm btn-primary" id="formSave">Save the form</button>
        ${canPropose() ? `<button type="button" class="btn btn-sm" id="formPropose" ${draft.asking ? "disabled" : ""}>${draft.asking
          ? "Asking the model…" : saved.rows.length ? "Ask a model to revise it" : "Ask a model to propose it"}</button>` : ""}</div>
    </details></div>`;
}

/** Whether the review has a model to ask: the placeholders that stand in without one propose nothing. */
function canPropose() {
  const cap = (app.overview || {}).capabilities || {};
  return Boolean(cap.orchestrator) && !/^heuristic/.test(cap.model_version || "");
}

/** Ask for a proposal and put it in the editor as a draft. A local model can take minutes. */
async function propose() {
  if (draft.asking) return;
  draft.asking = true;
  const button = $("#formPropose"); if (button) { button.disabled = true; button.textContent = "Asking the model…"; }
  toast("Asking the model for a form; this can take a few minutes");
  try {
    const proposal = await post("/api/extraction-form/propose", {});
    const { rows, groups } = rowsOfForm(proposal.form);
    Object.assign(draft, { rows, groups, proposal });
    toast("A form is proposed below. Nothing is saved until you save it.");
  } catch (err) { toast(err.message, true); }
  draft.asking = false;
  await refresh(true);
}

function readRows() {
  return [...document.querySelectorAll("[data-form-row]")].map((row) => {
    const value = (field) => (row.querySelector(`[data-form-field="${field}"]`) || {}).value || "";
    return { name: value("name"), group: value("group"), options: value("options"), definition: value("definition") };
  });
}

function readGroups() {
  return Object.fromEntries([...document.querySelectorAll("[data-form-group]")].map((area) => [area.dataset.formGroup, area.value]));
}

function redraw() {
  $("#formEditor").innerHTML = editorBody(draft.rows, draft.groups);
  bindExtractionForm();
}

async function save() {
  const form = formOf(readRows(), readGroups(), ((app.overview || {}).config || {}).extraction_schema);
  if (!form.fields.length) return toast("Name at least one field", true);
  try {
    await post("/api/config", { extraction_schema: form });
    Object.assign(draft, { rows: null, groups: null, proposal: null });
    toast("Extraction form saved");
    await refresh(true);
  } catch (err) { toast(err.message, true); }
}

function bindExtractionForm() {
  const card = $("#extractionForm"); if (!card) return;
  const keep = () => { draft.rows = readRows(); draft.groups = { ...(draft.groups || {}), ...readGroups() }; };
  card.querySelectorAll("[data-form-field], [data-form-group]").forEach((input) => (input.oninput = keep));
  // A group named or renamed gets its own "what one row is" box.
  card.querySelectorAll('[data-form-field="group"]').forEach((input) => (input.onchange = () => {
    keep(); $("#formGroupRows").innerHTML = groupRows(draft.rows, draft.groups); bindExtractionForm();
  }));
  const add = $("#formAdd");
  if (add) add.onclick = () => { keep(); draft.rows = [...draft.rows, { ...BLANK }]; redraw(); };
  card.querySelectorAll("[data-form-remove]").forEach((b) => (b.onclick = () => {
    keep(); draft.rows = draft.rows.filter((_, i) => i !== Number(b.dataset.formRemove)); redraw();
  }));
  const saveBtn = $("#formSave"); if (saveBtn) saveBtn.onclick = save;
  const proposeBtn = $("#formPropose"); if (proposeBtn) proposeBtn.onclick = propose;
}

export { extractionFormCard, bindExtractionForm, rowsOfForm, formOf };
