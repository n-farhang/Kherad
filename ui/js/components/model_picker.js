import { askConfirm } from "../components/dialog.js";
import { $, esc, label } from "../dom.js";

/* A drop-down of the models a review role can run on.
 *
 * The menu is the server's (/api/models): every provider, whether this
 * workspace has its key, and the models offered for it. A provider with no
 * key is listed with its models disabled, and says which variable to set, so
 * the reason a model cannot be picked is on the page rather than in a refusal.
 * A server this workspace runs itself (Ollama, 9router) is asked each time the
 * menu loads; while it does not answer its models are off, and it says so.
 * "Other model…" opens a text box for any model a provider serves that the
 * menu does not list, written provider:model (a bare name is this workspace's
 * own endpoint). A value saved earlier that the menu no longer carries stays
 * selected and visible, never silently replaced. */

const CUSTOM = "__custom__";

function option(m, value, available) {
  // A local model the endpoint does not serve fails every call with a 404: it
  // is listed, marked, and not offered -- unless it is the one already saved,
  // which stays visible so the reviewer can see what to change.
  const missing = m.installed === false;
  const tag = (m.reasoning ? " · reasoning" : "") + (missing ? (m.provider === "local" ? " · not installed" : " · not served") : "");
  const off = (!available || missing) && m.ref !== value;
  const title = !missing ? (m.note || "")
    : m.provider === "local" ? `Not installed on this workspace's local model server: run \`ollama pull ${m.model}\` to use it. ${m.note || ""}`
    : `Not among the models this server lists. ${m.note || ""}`;
  return `<option value="${esc(m.ref)}" ${m.ref === value ? "selected" : ""} ${off ? "disabled" : ""}
    title="${esc(title)}">${esc(m.label)}${tag}</option>`;
}

export function modelPicker(catalogue, { id = "", cls = "", slot = "", value = "", inherit = "" } = {}) {
  const attrs = `${id ? `id="${esc(id)}"` : ""} class="${esc(cls)}" ${slot !== "" ? `data-slot="${esc(slot)}"` : ""}`;
  if (!catalogue) {
    return `<input type="text" ${attrs} value="${esc(value)}" placeholder="${esc(inherit || "provider:model")}">`;
  }
  const known = new Set(catalogue.models.map((m) => m.ref));
  const groups = catalogue.providers.map((p) => {
    const models = catalogue.models.filter((m) => m.provider === p.name);
    if (!models.length) return "";
    const note = p.available ? "" : !p.configured ? ` — no key${p.key_env ? `, set ${p.key_env}` : ", local model server not set up"}`
      : ` — not running at ${p.endpoint || "its address"}`;
    return `<optgroup label="${esc(p.label + note)}">${models.map((m) => option(m, value, p.available)).join("")}</optgroup>`;
  }).join("");
  const saved = value && !known.has(value) ? `<option value="${esc(value)}" selected>${esc(value)}</option>` : "";
  return `<span class="model-picker"><select ${attrs}>
      ${inherit ? `<option value="" ${value ? "" : "selected"}>${esc(inherit)}</option>` : ""}
      ${saved}${groups}<option value="${CUSTOM}">Other model…</option></select>
    <input type="text" class="model-custom" hidden placeholder="provider:model, e.g. openai:gpt-5.5"></span>`;
}

/** The model a picker names, "" for its inherit option. */
export function modelValue(el) {
  if (!el) return "";
  if (el.tagName !== "SELECT") return el.value.trim();
  if (el.value !== CUSTOM) return el.value;
  const box = el.parentElement && el.parentElement.querySelector(".model-custom");
  return box ? box.value.trim() : "";
}

export function bindModelPickers(root) {
  root.querySelectorAll(".model-picker select").forEach((sel) => {
    sel.addEventListener("change", () => {
      const box = sel.parentElement.querySelector(".model-custom");
      if (box) { box.hidden = sel.value !== CUSTOM; if (!box.hidden) box.focus(); }
    });
  });
}

/** One line naming each provider this workspace has no key for, and one for each server that is not running. */
export function missingKeys(catalogue) {
  if (!catalogue) return "";
  const missing = catalogue.providers.filter((p) => !p.configured && p.key_env);
  const down = catalogue.providers.filter((p) => p.configured && p.status === "down");
  const lines = [];
  if (missing.length) {
    lines.push(`<small class="muted">Not configured here: ${missing.map((p) => `${esc(p.label)} (<code>${esc(p.key_env)}</code>)`).join(", ")}.
    Add the key to <code>.env</code> and restart the workspace to choose their models.</small>`);
  }
  if (down.length) {
    lines.push(`<small class="muted">Not running: ${down.map((p) => `${esc(p.label)} at <code>${esc(p.endpoint || "")}</code>`).join(", ")}.
    Its models are off until it is started; reload this page after starting it.</small>`);
  }
  return lines.join("<br>");
}

/* Where a model runs decides where the review's documents go.
 *
 * A model on this workspace's own endpoint keeps them on the machine. Any other
 * provider -- the hosted ones, and 9router, which forwards to services
 * elsewhere -- is sent the protocol, the titles and abstracts it screens and the
 * full texts it reads, and what it does with them is its terms', not ours. The
 * person choosing it is told so on the page, and asked once per provider before
 * a choice of one is saved. The answer is remembered in this browser only: it
 * is an acknowledgement, not a fact about the review, and the ledger already
 * records which model assessed what. See docs/DISCLAIMER.md. */

const LOCAL_PROVIDER = "local";
const EXTERNAL_PROVIDERS = ["9router", "openai", "anthropic", "google", "openrouter"];
const ACKNOWLEDGED = "kherad.externalModelsAcknowledged";

/** The third-party providers among model references, sorted; a bare name is this workspace's endpoint. */
export function externalProviders(refs, catalogue) {
  const names = new Set(catalogue && catalogue.providers ? catalogue.providers.map((p) => p.name) : EXTERNAL_PROVIDERS);
  names.delete(LOCAL_PROVIDER);
  const found = new Set();
  for (const ref of refs || []) {
    const cut = typeof ref === "string" ? ref.indexOf(":") : -1;
    if (cut > 0 && names.has(ref.slice(0, cut))) found.add(ref.slice(0, cut));
  }
  return [...found].sort();
}

/** The standing notice beside the model choices. */
export function dataUseNotice() {
  return `<div class="notice warn data-use-notice"><span><b>Your data, your responsibility.</b> A hosted model or a
    9router model is sent this review's protocol, the titles and abstracts it screens and the full texts it reads.
    The provider may keep them, and free models in particular may use them for training. Whether that is allowed --
    by the provider's terms, the publishers' licences, data-protection law and your ethics approval -- is for you to
    check. A model on this workspace's own local model server sends nothing. See <code>docs/DISCLAIMER.md</code>.</span></div>`;
}

function acknowledged() {
  try { return JSON.parse(localStorage.getItem(ACKNOWLEDGED) || "[]"); } catch { return []; }
}

function remember(providers) {
  try { localStorage.setItem(ACKNOWLEDGED, JSON.stringify(providers)); } catch { /* asked again next time */ }
}

/** Resolves true when every third-party provider named has been acknowledged in this browser, asking for the rest. */
export async function confirmDataLeavesMachine(providers, catalogue) {
  const seen = acknowledged();
  const fresh = providers.filter((p) => !seen.includes(p));
  if (!fresh.length) return true;
  const names = fresh.map((p) => ((catalogue && catalogue.providers) || []).find((x) => x.name === p)?.label || p);
  const ok = await askConfirm({
    title: `Send this review's documents to ${names.join(", ")}?`,
    message: `These settings run part of the review on ${names.join(", ")}, a third party. It will be sent the `
      + "protocol, the titles and abstracts it screens and the full texts it reads. The provider may keep them, and "
      + "free models in particular may use them for training. Using it is your decision and your responsibility: "
      + "check its terms, the publishers' licences, data-protection law and your ethics approval first. A model on "
      + "this workspace's own local model server keeps everything on this machine. See docs/DISCLAIMER.md.",
    confirmText: "I understand, save" });
  if (ok) remember([...seen, ...fresh]);
  return ok;
}
