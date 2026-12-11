import { api, post } from "../api.js";
import { askText } from "../components/dialog.js";
import { fold } from "../components/tabs.js";
import { $, esc, n, label, toast } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* What the synthesis is about: which outcomes it covers, who chose them and
 * why, how much evidence each found, and every result set apart with the reason.
 *
 * By default an agent chooses, critically, from the review's question and
 * what the included studies reported; its choice and reasons are shown here
 * and approved at the synthesis gate. The reviewer may declare the outcomes
 * instead, or ask for every outcome reported. The choice is a run setting
 * (synthesis_strategy.outcome_selection and .outcomes), editable after the
 * criteria are approved, and takes effect when the synthesis runs again. The
 * draft is held here, not in the DOM: the page is rebuilt by background polls,
 * and an outcome half typed must not vanish with it. */

const draft = { rows: null, mode: null };

// Which way an outcome's scale runs; left unset, it is read from the outcome's own words ("0 is no pain").
const DIRECTIONS = [["", "as its name says"], ["higher_is_better", "better"], ["higher_is_worse", "worse"]];

const MODES = [["agent", "The agent chooses", "a model reads the question and what the studies reported, and keeps what answers it"],
  ["reviewer", "I declare them", "only the outcomes you list form groups"],
  ["all", "Every reported outcome", "each outcome any included study reported forms its own groups"]];

function rowsOf(list) {
  return (list || []).map((o) => ({ name: o.name || "", definition: o.definition || "",
                                   aliases: (o.aliases || []).join("; "), when: (o.time_window || {}).label || "",
                                   direction: o.direction || "", instruments: (o.instruments || []).join(", ") }));
}

function editorRow(row, i) {
  return `<div class="grid grid-4 syn-outcome-row" data-outcome-row="${i}">
    <div class="field"><label for="outName${i}">Outcome</label>
      <input type="text" id="outName${i}" data-outcome-field="name" value="${esc(row.name)}" placeholder="depression"></div>
    <div class="field"><label for="outDef${i}">What counts as it</label>
      <input type="text" id="outDef${i}" data-outcome-field="definition" value="${esc(row.definition)}"
        placeholder="detection or diagnosis of depression"></div>
    <div class="field"><label for="outAka${i}">Other names, separated by ;</label>
      <input type="text" id="outAka${i}" data-outcome-field="aliases" value="${esc(row.aliases)}" placeholder="MDD; depressive">
      <label for="outIns${i}">Instruments, preferred first, separated by ,</label>
      <input type="text" id="outIns${i}" data-outcome-field="instruments" value="${esc(row.instruments || "")}" placeholder="VAS, NRS, WOMAC"></div>
    <div class="field"><label for="outWhen${i}">When: a range, or longest</label>
      <input type="text" id="outWhen${i}" data-outcome-field="when" value="${esc(row.when || "")}" placeholder="3 to <5 years">
      <label for="outDir${i}">Higher is</label>
      <select id="outDir${i}" data-outcome-field="direction">${DIRECTIONS.map(([key, text]) =>
        `<option value="${key}" ${(row.direction || "") === key ? "selected" : ""}>${esc(text)}</option>`).join("")}</select>
      <button type="button" class="btn-sm" data-outcome-remove="${i}">Remove</button></div></div>`;
}

function coverageList(declared, selection) {
  const why = Object.fromEntries(((selection || {}).outcomes || []).map((o) => [o.name, o.rationale]));
  return `<ul class="plain syn-coverage">${declared.map((d) => `<li><b>${esc(d.name)}</b>
    ${d.studies ? `<span class="muted">— ${esc(n(d.studies))} stud${d.studies === 1 ? "y" : "ies"}, ${esc(n(d.groups))} result group${d.groups === 1 ? "" : "s"}</span>`
      : `<span class="ground warn">no included study reported it</span>`}
    ${d.definition ? `<br><small class="muted">${esc(d.definition)}</small>` : ""}
    ${d.time_window ? `<br><small class="muted">Pooled within: ${esc(d.time_window)}</small>` : ""}
    ${(d.instruments || []).length ? `<br><small class="muted">Instruments, preferred first: ${esc(d.instruments.join(", "))}</small>` : ""}
    ${why[d.name] ? `<br><small>Why: ${esc(why[d.name])}</small>` : ""}</li>`).join("")}</ul>`;
}

function whoChose(selection) {
  if (!selection || !selection.by) return "";
  if (selection.by === "agent") {
    const aside = selection.set_aside || [];
    return `<p class="muted">Chosen by the agent (<code>${esc(selection.model_version || "")}</code>). Approving the synthesis approves this choice.</p>
      ${aside.length ? `<details><summary>What the agent set aside (${esc(aside.length)})</summary><ul class="plain">${aside.map((x) =>
        `<li>“${esc(x.label)}” <span class="muted">— ${esc(x.reason)}</span></li>`).join("")}</ul></details>` : ""}
      ${(selection.notes || []).map((x) => `<p class="muted">${esc(x)}</p>`).join("")}`;
  }
  if (selection.by === "reviewer") return `<p class="muted">Declared by the reviewer.</p>`;
  return `<div class="notice warn"><span>Nothing chose the outcomes${selection.reason ? `: ${esc(selection.reason)}` : ""}.
    Every outcome the included studies reported forms its own groups, including results the review did not ask about.</span></div>`;
}

/** The card at the top of the synthesis: what it is about, who chose, and the choice of who chooses. */
function outcomesCard(m) {
  const strategy = ((app.overview || {}).config || {}).synthesis_strategy || {};
  const declared = m.declared_outcomes || [];
  const selection = m.outcome_selection || null;
  const savedMode = strategy.outcome_selection || ((strategy.outcomes || []).length ? "reviewer" : "agent");
  const mode = draft.mode || savedMode;
  // Declaring starts from what is saved, else from the agent's choice, so overriding is editing, not retyping.
  const start = (strategy.outcomes || []).length ? rowsOf(strategy.outcomes)
    : selection && selection.by === "agent" ? rowsOf(selection.outcomes) : [];
  const rows = draft.rows || (start.length ? start : [{ name: "", definition: "", aliases: "", when: "", direction: "", instruments: "" }]);
  const ranWith = selection ? (selection.by === "none" ? "all" : selection.by) : null;
  const stale = ranWith && ranWith !== savedMode;
  return `<div class="card" id="synOutcomes"><div class="card-head"><h2>What this synthesis is about</h2></div>
    ${declared.length ? fold("synthesis.coverage", `${declared.length} outcome${declared.length === 1 ? "" : "s"}`,
      coverageList(declared, selection), { note: esc(names(declared)) }) : ""}
    ${whoChose(selection)}
    ${stale ? `<div class="notice"><span>Who chooses the outcomes has changed since this synthesis ran. Re-run the synthesis to apply it.</span></div>` : ""}
    <details ${draft.rows || draft.mode ? "open" : ""}><summary>Who chooses the outcomes</summary>
      <div class="choices">${MODES.map(([key, title, hint]) => `<label class="choice"><input type="radio" name="outcomeMode" value="${key}" ${mode === key ? "checked" : ""}>
        <span><b>${esc(title)}</b>${key === "agent" ? " <small class=\"muted\">(default)</small>" : ""}<br><small>${esc(hint)}</small></span></label>`).join("")}</div>
      <div id="outcomeEditor" ${mode === "reviewer" ? "" : "hidden"}>
        <p class="muted">Only these outcomes form synthesis groups. A result on any other outcome is listed under
          Additional findings with the reason, and nothing is removed from the extraction. The definition tells the
          grouping what counts: a model's result on a covariate, or an association estimate, is not a diagnostic
          outcome because it names the same disease. When says which time points pool: a range such as
          "3 to &lt;5 years" pools every time point inside it, "longest" takes each study's longest follow-up, and
          left empty, only results at the same time point pool. Higher is says which way the scale runs, so a study
          whose scale runs the other way is turned round before pooling; as its name says reads "0 is no pain" and
          the like.</p>
        <div id="outcomeRows">${rows.map(editorRow).join("")}</div>
        <button type="button" class="btn-sm" id="outcomeAdd">Add an outcome</button></div>
      <div class="actions"><button type="button" class="btn btn-sm btn-primary" id="outcomeSave">Save</button>
        ${rerunAllowed() ? `<button type="button" class="btn btn-sm" id="outcomeSaveRerun">Save and re-run the synthesis</button>` : ""}</div>
    </details></div>`;
}

// The outcomes' names in one line, for the fold's title: what is chosen, before opening it.
function names(declared) {
  const all = declared.map((o) => o.name || o.outcome || "").filter(Boolean).join(", ");
  return all.length > 140 ? all.slice(0, 137) + "…" : all;
}

function rerunAllowed() {
  const row = (((app.phases || {}).phases) || []).find((p) => p.key === "synthesis");
  return Boolean(row && (row.actions || []).includes("RERUN"));
}

/** Results the synthesis set apart, each with why. */
function additionalFindings(rows) {
  if (!(rows || []).length) return `<p class="empty">Nothing was set apart: every result is in a synthesis group.</p>`;
  return `<p class="muted">Reported by the included studies but not synthesised, each with the reason. Nothing here
      is lost: it stays in the extraction and in the download.</p>
    <div class="table-wrap comparison-wrap"><table class="comparison-table"><thead><tr><th scope="col" class="c-first">Study</th>
      <th scope="col">Outcome as reported</th><th scope="col">Metric</th><th scope="col">Value</th><th scope="col">Why it is apart</th></tr></thead><tbody>
    ${rows.map((f) => `<tr><th scope="row" class="c-study">${f.url ? `<a href="${esc(f.url)}" target="_blank" rel="noopener noreferrer">${esc(f.label || f.study_id || f.report_id)}</a>`
        : esc(f.label || f.study_id || f.report_id || "")}</th>
      <td>${esc(f.outcome || f.read_as || "")}</td><td>${esc(f.metric_label || f.metric || "—")}</td>
      <td class="c-num">${esc(typeof f.value === "number" ? +f.value.toFixed(4) : (f.value ?? "—"))}</td>
      <td><small>${esc(f.reason || "")}</small></td></tr>`).join("")}</tbody></table></div>`;
}

function readRows() {
  return [...document.querySelectorAll("[data-outcome-row]")].map((row) => {
    const value = (field) => ((row.querySelector(`[data-outcome-field="${field}"]`) || {}).value || "").trim();
    return { name: value("name"), definition: value("definition"), aliases: value("aliases"), when: value("when"),
             direction: value("direction"), instruments: value("instruments") };
  });
}

async function save(rerun) {
  const mode = (document.querySelector('[name="outcomeMode"]:checked') || {}).value || "agent";
  const strategy = ((app.overview || {}).config || {}).synthesis_strategy || {};
  // The declared outcomes are kept when another mode is chosen, so switching back loses nothing.
  const outcomes = mode === "reviewer" ? readRows().filter((r) => r.name).map((r) => ({ name: r.name, definition: r.definition,
    aliases: r.aliases.split(";").map((a) => a.trim()).filter(Boolean),
    ...(r.when ? { time_window: r.when } : {}), ...(r.direction ? { direction: r.direction } : {}),
    ...(r.instruments ? { instruments: r.instruments.split(",").map((a) => a.trim()).filter(Boolean) } : {}) }))
    : (strategy.outcomes || []);
  if (mode === "reviewer" && !outcomes.length) return toast("Name at least one outcome, or let the agent choose", true);
  try {
    await post("/api/config", { synthesis_strategy: { ...strategy, outcome_selection: mode, outcomes } });
    draft.rows = null; draft.mode = null;
    if (rerun) {
      const note = await askText({ title: "Re-run the synthesis?", label: "Why? (recorded in the audit trail)",
        message: `The synthesis is withdrawn and made again, ${mode === "agent" ? "with the agent choosing its outcomes"
          : mode === "reviewer" ? "on the outcomes you declared" : "on every outcome reported"}; its approval, and the report `
          + "built on it, are withdrawn with it. Nothing is deleted from the audit trail.", confirmText: "Re-run",
        value: mode === "agent" ? "let the agent choose the synthesis outcomes"
          : mode === "reviewer" ? "declared the synthesis outcomes" : "synthesise every reported outcome" });
      if (note !== null) {
        await post("/api/phase/rerun", { phase: "synthesis", note });
        toast("Saved; the synthesis is running again");
      } else toast("Saved; re-run the synthesis to apply it");
    } else toast("Saved; re-run the synthesis to apply it");
    await refresh(true);
  } catch (err) { toast(err.message, true); }
}

function bindOutcomes() {
  const card = $("#synOutcomes"); if (!card) return;
  card.querySelectorAll("[data-outcome-field]").forEach((input) => (input.oninput = () => { draft.rows = readRows(); }));
  card.querySelectorAll('[name="outcomeMode"]').forEach((radio) => (radio.onchange = () => {
    draft.mode = radio.value;
    const editor = $("#outcomeEditor"); if (editor) editor.hidden = radio.value !== "reviewer";
  }));
  const add = $("#outcomeAdd");
  if (add) add.onclick = () => {
    draft.rows = [...readRows(), { name: "", definition: "", aliases: "", when: "", direction: "", instruments: "" }];
    $("#outcomeRows").innerHTML = draft.rows.map(editorRow).join("");
    bindOutcomes();
  };
  card.querySelectorAll("[data-outcome-remove]").forEach((b) => (b.onclick = () => {
    draft.rows = readRows().filter((_, i) => i !== Number(b.dataset.outcomeRemove));
    $("#outcomeRows").innerHTML = (draft.rows.length ? draft.rows : [{ name: "", definition: "", aliases: "", when: "", direction: "", instruments: "" }]).map(editorRow).join("");
    bindOutcomes();
  }));
  const saveBtn = $("#outcomeSave"); if (saveBtn) saveBtn.onclick = () => save(false);
  const rerunBtn = $("#outcomeSaveRerun"); if (rerunBtn) rerunBtn.onclick = () => save(true);
}

export { outcomesCard, additionalFindings, bindOutcomes };
