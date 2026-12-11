import { STAGE_STATUS_LABEL, displayValue } from "./state.js";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const $ = (sel, root = document) => root.querySelector(sel);
const n = (v) => (v === null || v === undefined ? "—" : v);
const fmtTs = (ts) => (ts ? ts.replace("T", " ").replace("+00:00", "Z") : "");
const label = (s) => (s || "").replace(/_/g, " ");
const toast = (msg, isError) => {
  const el = $("#toast"); el.textContent = msg; el.classList.toggle("error", !!isError); el.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => { el.hidden = true; }, isError ? 7000 : 3500);
};
// A project-scoped path is addressed to the open review. Anything under
// /api/reviews belongs to no review and is left alone.
const pill = (status, text) => `<span class="pill s-${esc(status)}"><span class="pill-dot"></span>${esc(text || STAGE_STATUS_LABEL[status] || label(status))}</span>`;
const badge = (d) => { const k = (d || "none").replace(/\s+/g, "_"); return `<span class="badge d-${esc(k)}">${esc(d ? displayValue(d) : "no decision")}</span>`; };
const jbadge = (j) => `<span class="badge j-${esc(j || "unclear")}">${esc(label(j || "unclear"))}</span>`;
// Who acted, as a symbol and a word together; styles.css draws the symbol and
// gives each kind its colour. A kind with no symbol gets none, not a blank box.
const ACTOR_KINDS = new Set(["human", "agent", "system", "checkpoint", "failure"]);
const actorSymbol = (kind) => (ACTOR_KINDS.has(kind) ? `<i class="ico ico-${kind}" aria-hidden="true"></i>` : "");
const actorTag = (kind, text) => `<span class="actor actor-${esc(kind)}">${actorSymbol(kind)}${esc(text)}</span>`;
// What a review is doing right now, as the server derived it (run_state). Not
// its stored status: that reads "running" for any review that is under way,
// whether or not anything is running.
const runStatePill = (review) => {
  const state = (review && review.run_state) || {};
  // A server started before run_state existed sends none; "running" is still not the word for it.
  const status = (review && review.status) || "unknown";
  return pill(state.key || "idle", state.label || (status === "running" ? "in progress" : label(status)));
};

export { $, esc, n, fmtTs, label, toast, pill, badge, jbadge, actorSymbol, actorTag, runStatePill };
