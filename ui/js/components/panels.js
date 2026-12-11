import { timeCard } from "../components/timing.js";
import { $, esc, n, label, pill } from "../dom.js";
import { app } from "../state.js";

/* Progress and phase-header panels shared by the overview and the stage pages. */

function progressBar(total, included, excluded) {
  const t = Math.max(Number(total) || 0, 1);
  const pc = (v) => `${((Number(v) || 0) / t) * 100}%`;
  const left = Math.max((Number(total) || 0) - (Number(included) || 0) - (Number(excluded) || 0), 0);
  return `<div class="bar" role="img" aria-label="${esc(`${included} included, ${excluded} excluded, ${left} left`)}">
      <i class="b-done" style="width:${pc(included)}"></i><i class="b-excl" style="width:${pc(excluded)}"></i><i class="b-todo" style="width:${pc(left)}"></i></div>
    <div class="bar-legend"><span><b>${esc(n(included))}</b> included</span><span><b>${esc(n(excluded))}</b> excluded</span><span><b>${esc(left)}</b> left to screen</span></div>`;
}

// The agentic band: what the agents are doing, and what they produced that
// needs a second look. This has no Covidence equivalent and is the reason the
// summary is not just a list of counts.

// The header card of an agent phase on its own page: status, what is
// running, progress, configuration, and the controls valid right now.
function phaseHeaderCards(stageKey) {
  const t = app.phases; if (!t) return "";
  const rows = t.phases.filter((r) => r.stage === stageKey && (r.controls || []).length);
  return rows.map((r) => `<div class="card phase-card">
    <div class="card-head"><h2>${esc(r.label)} <span class="glyph g-${esc(r.status)}">${PHASE_GLYPH_EXTRA[r.status] || PHASE_GLYPH[r.status] || ""}</span></h2>
      <span class="pill s-${esc(r.status === "COMPLETED" ? "completed" : r.status === "RUNNING" ? "active" : r.status === "AWAITING_HUMAN" ? "awaiting_human" : r.status === "PAUSED" || r.status === "STOPPED" ? "pending" : r.status === "BLOCKED" || r.status === "FAILED" ? "blocked" : "pending")}"><span class="pill-dot"></span>${esc(label(r.status))}</span></div>
    <div class="phase-status">${phaseStatusLine(r)}</div>
    ${timeCard(r)}
    ${r.note ? `<div class="notice ${r.status === "BLOCKED" || r.status === "FAILED" ? "fail" : "warn"}"><span>${esc(r.note)}</span></div>` : ""}
    ${lastRunNote(t.last_run, r.key)}
    ${r.details && r.details.evaluators ? `<small class="muted">Controls act on the phase, between items: ${esc(r.details.evaluators.why)}.</small>` : ""}
    <div class="phase-actions">${phaseControls(r, { compact: false })}</div></div>`).join("");
}

// A run that did more than its own phase says so: running full-text retrieval
// retrieves every report, then assesses and extracts each, in one pass.
function lastRunNote(last, key) {
  if (!last || !(last.also_advanced || []).length) return "";
  if (last.phase === key) {
    return `<div class="notice ok"><span>The last run of ${esc(last.label)} also completed ${esc(last.also_advanced.join(", "))}:
      every report is retrieved, then each is assessed and extracted, in one pass.</span></div>`;
  }
  return "";
}

// One table, derived server-side from the state: what each phase took in, put
// out, failed on and still waits for, and the one action that applies to it.
// Nothing here is a second workflow: RUN calls the same orchestrator through
// the phase boundary, and the backend refuses a phase that is not next.
const PHASE_GLYPH = { COMPLETED: "\u2713", RUNNING: "\u25cf", AWAITING_HUMAN: "\u25cf", READY: "\u25cb",
  NOT_STARTED: "\u25cb", SKIPPED: "\u2014", FAILED: "\u2717", BLOCKED: "\u2717" };

const PHASE_GLYPH_EXTRA = { PAUSED: "\u23f8", STOPPING: "\u25cf", STOPPED: "\u25a0" };

function phaseControls(r, opts) {
  const o = app.overview; const busy = o && o.agent_running;
  const compact = opts && opts.compact;
  const href = "#stage/" + esc(r.stage);
  return (r.actions || []).map((a) => {
    if (a === "VIEW") return compact ? `<a class="btn btn-sm btn-ghost" href="${href}">View</a>` : "";
    if (a === "OPEN_REVIEW") return `<a class="btn btn-sm btn-human" href="${href}">Open review</a>`;
    if (a === "RESUME" && (r.status === "BLOCKED" || r.status === "FAILED")) return `<a class="btn btn-sm btn-danger" href="#overview" title="A review on hold is resumed with a note">Resume review</a>`;
    const cls = a === "RUN" || a === "RESUME" ? "btn-primary" : a === "STOP" || a === "RESET" ? "btn-danger" : "";
    const disabled = (a === "RUN" || a === "RESUME" || a === "RERUN" || a === "RESET") && busy ? "disabled" : "";
    return `<button class="btn btn-sm ${cls}" data-phase-control="${a}" data-phase="${esc(r.key)}" ${disabled} title="${esc(CONTROL_TITLE[a] || "")}">${CONTROL_LABEL[a] || a}</button>`;
  }).filter(Boolean).join(" ");
}

function phaseStatusLine(r) {
  const c = r.counts || {}; const d = r.details || {};
  const bits = [];
  if (c.input !== undefined && c.input !== null) bits.push(`Progress: ${esc(n(c.output || 0))} / ${esc(n(c.input || 0))}`);
  if (c.output !== undefined && c.output !== null) bits.push(`Completed: ${esc(n(c.output))}`);
  if (c.pending !== undefined && c.pending !== null) bits.push(`Pending: ${esc(n(c.pending))}`);
  if (c.failed) bits.push(`Failed: ${esc(n(c.failed))}`);
  if (d.model) bits.push(`Model: <code>${esc(d.model)}</code>`);
  if (d.evaluators) bits.push(`${d.evaluators.evaluators_per_item} AI assessors per item`);
  if (d.started_at) bits.push(`Running since ${esc(String(d.started_at).slice(11, 19))}Z`);
  if (d.last_activity) bits.push(`Last activity ${esc(String(d.last_activity).replace("T", " ").slice(0, 19))}Z`);
  return bits.join(" \u00b7 ");
}

// The buttons a phase may take, from the list the backend enforces. One
// renderer for the control panel and every phase page, so a phase never
// offers something the server would refuse.
const CONTROL_LABEL = { RUN: "Run", PAUSE: "Pause", STOP: "Stop", RESUME: "Resume", RERUN: "Re-run", RESET: "Reset",
  VIEW: "View", OPEN_REVIEW: "Open review" };

const CONTROL_TITLE = {
  PAUSE: "Stop launching new items after the current one; completed work is kept; Resume continues where it stopped",
  STOP: "End this run after the current item; completed work is kept; the phase stays recoverable",
  RESUME: "Continue from where it stopped; nothing already done is redone",
  RERUN: "Start the phase again from its beginning: its outputs and what stood on them are withdrawn (kept in the audit trail), then it runs",
  RESET: "Withdraw this phase's outputs and what stood on them (kept in the audit trail) and leave it ready; nothing runs",
  RUN: "Start this phase. In step-by-step mode it runs exactly this phase; otherwise the review carries on until an approval point that is yours" };

export { lastRunNote, progressBar, phaseHeaderCards, PHASE_GLYPH, PHASE_GLYPH_EXTRA, phaseControls, phaseStatusLine, CONTROL_LABEL, CONTROL_TITLE };
