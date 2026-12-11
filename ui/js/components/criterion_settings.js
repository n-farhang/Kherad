import { $, esc, label } from "../dom.js";
import { app } from "../state.js";

/* The protocol form's per-criterion settings. */

// One row per criterion line: whether screening leaves it to the full text and,
// for an inclusion criterion, its core terms. Kept by the criterion's text, so a
// setting follows a criterion that moves and drops off one that is reworded --
// which is what the server requires too: each must name a criterion of the protocol.
const squash = (text) => String(text || "").split(/\s+/).filter(Boolean).join(" ");
// A criterion as a reader sees it: the "1." or "-" a protocol file numbered it
// with is presentation, and the page numbers criteria itself (I1, E2).
const displayCriterion = (text) => squash(text).replace(/^(?:\d+[.)]|[-*•])\s+/, "");
function criterionSettings(inclusion, exclusion, tagged, core) {
  const ticked = new Set((tagged || []).map(squash));
  const cores = new Map((core || []).map((item) => [squash(item.criterion), item]));
  const reasons = (app.overview && app.overview.exclusion_reasons) || [];
  const rows = [["inclusion", inclusion], ["exclusion", exclusion]].flatMap(([kind, items]) =>
    (items || []).map(squash).filter(Boolean).map((text, index) => [kind, text, index + 1]));
  return rows.map(([kind, text, index]) => {
    const item = cores.get(text) || {};
    const coreInputs = kind !== "inclusion" ? "" : `<div class="crit-core">
      <input type="text" class="core-terms" data-criterion="${esc(text)}" value="${esc((item.terms || []).join(", "))}"
        placeholder="core terms, e.g. actigraph, accelerometer, wearable" aria-label="Core terms">
      <select class="core-reason" aria-label="Exclusion reason when never mentioned">
        <option value="">reason when never mentioned: other</option>${reasons.map((r) => `<option value="${esc(r)}" ${item.reason === r ? "selected" : ""}>${esc(label(r))}</option>`).join("")}</select></div>`;
    return `<div class="criterion-setting cs-${kind}">
      <div class="cs-head"><span class="crit-id">${kind === "inclusion" ? "I" : "E"}${index}</span>
        <span class="cs-text">${esc(displayCriterion(text))}</span>
        <label class="cs-toggle"><input type="checkbox" name="fulltextOnly" value="${esc(text)}" ${ticked.has(text) ? "checked" : ""}> full text only</label></div>
      ${coreInputs}</div>`;
  }).join("") || '<span class="muted">No criteria yet.</span>';
}
// What the rows say now, in the protocol's shape.
function criterionSettingsValue() {
  const box = $("#criterionSettings");
  const tagged = box ? [...box.querySelectorAll("[name=fulltextOnly]:checked")].map((x) => x.value) : [];
  const core = box ? [...box.querySelectorAll(".core-terms")].map((input) => ({
    criterion: input.dataset.criterion,
    terms: input.value.split(",").map((t) => t.trim()).filter(Boolean),
    reason: (input.parentElement.querySelector(".core-reason") || {}).value || null,
  })).filter((item) => item.terms.length) : [];
  return { tagged, core };
}
function refreshCriterionSettings() {
  const box = $("#criterionSettings"); if (!box) return;
  const { tagged, core } = criterionSettingsValue();
  box.innerHTML = criterionSettings($("#inclusion").value.split("\n"), $("#exclusion").value.split("\n"), tagged, core);
}

export { criterionSettings, criterionSettingsValue, displayCriterion, refreshCriterionSettings };
