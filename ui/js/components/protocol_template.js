import { api, post } from "../api.js";
import { askConfirm } from "../components/dialog.js";
import { $, toast } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* Saving a review's question, criteria and search to a file, and starting
 * another review from one. The file is read in the browser and sent to the
 * server, which validates it; nothing here decides whether it is usable. */

function slug(text) {
  return String(text || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60);
}

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a"); a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

async function saveProtocolTemplate() {
  const template = await api("/api/protocol/export");
  const name = `${slug(template.protocol.title) || app.reviewId || "review"}-protocol.json`;
  saveBlob(new Blob([JSON.stringify(template, null, 2)], { type: "application/json" }), name);
  toast(`Protocol saved as ${name}`);
}

// Resolves with the parsed file, or null if nothing was chosen or it is not JSON.
function pickTemplateFile() {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file"; input.accept = ".json,application/json";
    input.onchange = async () => {
      const file = input.files && input.files[0];
      if (!file) { resolve(null); return; }
      try { resolve(JSON.parse(await file.text())); }
      catch (err) { toast(`${file.name} is not a JSON file`, true); resolve(null); }
    };
    input.click();
  });
}

// One line naming what a template is and where it came from, for a dialog message.
function describeTemplate(template) {
  const p = (template && template.protocol) || {};
  const s = (template && template.source) || {};
  const origin = s.review_id ? ` from review ${s.review_id}${s.exported_at ? `, saved ${s.exported_at}` : ""}` : "";
  return `“${p.title || p.research_question || "untitled"}”${origin}: `
    + `${(p.inclusion_criteria || []).length} inclusion and ${(p.exclusion_criteria || []).length} exclusion criteria, `
    + `${(p.search_sources || []).length} database(s).`;
}

async function loadProtocolTemplate() {
  const template = await pickTemplateFile();
  if (!template) return;
  const ok = await askConfirm({ title: "Load this protocol?", confirmText: "Load protocol",
    message: `${describeTemplate(template)} It replaces this review's title, question, criteria and search. `
      + "You can still edit them before approving the criteria." });
  if (!ok) return;
  try {
    const saved = await post("/api/protocol/import", { template });
    toast(saved.restart_required ? "Protocol loaded — restart the workspace for the agents to use it"
      : "Protocol loaded", saved.restart_required);
    await refresh(true);
  } catch (err) { toast(err.message, true); }
}

export { saveProtocolTemplate, pickTemplateFile, describeTemplate, loadProtocolTemplate };
