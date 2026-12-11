import { api, post } from "../api.js";
import { bindGateForms } from "../components/cards.js";
import { askText } from "../components/dialog.js";
import { eventRows, bindEventRows } from "../components/events.js";
import { PHASE_GLYPH, PHASE_GLYPH_EXTRA, phaseControls } from "../components/panels.js";
import { fold } from "../components/tabs.js";
import { timeInline, reviewLeft } from "../components/timing.js";
import { $, esc, n, fmtTs, label, toast, pill, actorSymbol, actorTag, runStatePill } from "../dom.js";
import { refresh } from "../runtime.js";
import { runAgents } from "../shell.js";
import { ACTION_LABEL, app } from "../state.js";

function attentionPanel() {
  const o = app.overview; const parts = [];
  if (o.status === "blocked") {
    parts.push(`<div class="card blocked"><div class="card-head"><h2>Review on hold</h2>${pill("blocked")}</div>
      <p>${esc(o.last_error || "An approval was rejected or a step failed permanently.")}</p>
      <form id="resumeForm"><div class="field"><label for="resumeNote">Why is it safe to resume? (recorded in the audit trail)</label><textarea id="resumeNote" required></textarea></div>
      <button class="btn-primary">Resume review</button></form></div>`);
  }
  if (o.agent_run_error) parts.push(`<div class="notice fail">Last agent run stopped with an error: ${esc(o.agent_run_error)}</div>`);
  if (o.pending_actions.length) {
    const first = o.pending_actions[0];
    parts.push(`<div class="card attention">
      <div class="card-head"><h2>${actorSymbol("human")} Your turn</h2>${pill("awaiting_human", `${o.pending_actions.length} pending`)}</div>
      <p class="muted" style="margin-bottom:.8rem">Agents are paused. AI recommendations are advisory; nothing advances until you decide.</p>
      <ul class="plain">${o.pending_actions.map((a) => `<li><a href="#stage/${esc(a.stage)}"><b>${esc(a.title)}</b></a>${a.record_title ? ` — <span class="muted">${esc(a.record_title)}</span>` : ""}
        ${a.reason ? `<br><small class="muted">${esc(a.reason)}</small>` : ""}</li>`).join("")}</ul>
      <div class="form-foot" style="margin-top:.9rem"><a class="btn btn-human btn-lg" href="#stage/${esc(first.stage || "screening")}">${esc(first.kind === "evidence_decision" ? "Continue screening" : "Open the decision")} &rarr;</a>
        <small class="muted">Every decision is written to the audit trail.</small></div></div>`);
  } else if (o.status === "running" && o.supervisor) {
    parts.push(`<div class="card"><div class="card-head"><h2>Nothing is waiting for you</h2>${pill(o.supervisor.working ? "active" : "idle", o.supervisor.working ? "kherad live working" : "kherad live attached")}</div>
      <p class="muted">${esc(o.activity)}</p>
      <p class="muted"><code>kherad live</code> is advancing this review by itself, as <b>${esc(o.supervisor.reviewer || "")}</b>, and stops at each decision that is yours. Stop it in its terminal (Ctrl-C) to run phases from this page.</p></div>`);
  } else if (o.status === "running" && !o.agent_running && o.capabilities.orchestrator) {
    parts.push(`<div class="card"><div class="card-head"><h2>Nothing is waiting for you</h2>${pill("idle", "ready to run")}</div>
      <p class="muted">${esc(o.activity)}</p>
      <button id="runBtn2" class="btn-primary btn-lg">Run agents &rarr;</button>
      <button id="stopRunBtn2" class="btn btn-danger btn-lg" ${o.agent_running || (app.phases && app.phases.busy) ? "" : "disabled"}
        title="Stop after the current item; everything done so far is kept">Stop</button></div>`);
  } else if (!o.capabilities.orchestrator) {
    parts.push(`<div class="card"><div class="card-head"><h2>Automatic running is not set up</h2>${pill("pending", "manual mode")}</div>
      <div class="notice warn">You can edit the protocol and import records, but the agents cannot run. To let them run, start <code>serve</code> again with its default setup or with <code>--factory</code>.</div></div>`);
  }
  return parts.join("");
}
// A stage's warnings are things to know -- a source that failed, a search not
// confirmed, evidence not found in its document -- not a queue of items to
// verify; what waits on the reviewer is counted separately, as "waiting on you".
function warningCount(count) {
  return `${count} warning${count === 1 ? "" : "s"}`;
}
function warningsPanel() {
  const o = app.overview;
  if (!o.warnings.length) return "";
  // The first few in view; a long list folds, so the warnings cannot push the rest of the page away.
  const item = (w) => `<li><b>${esc(w.label)}:</b> ${esc(w.message)}</li>`;
  const first = o.warnings.slice(0, 3); const rest = o.warnings.slice(3);
  return `<div class="card"><div class="card-head"><h2>Warnings</h2>${pill("completed_with_warnings", warningCount(o.warnings.length))}</div>
    <ul class="plain">${first.map(item).join("")}</ul>
    ${rest.length ? fold("overview.warnings", `${rest.length} more warning${rest.length === 1 ? "" : "s"}`, `<ul class="plain">${rest.map(item).join("")}</ul>`) : ""}</div>`;
}

// Covidence-style pipeline: one row per stage, its state, its count, and a
// way in.  The same eleven stages as the sidebar rail, with room to read.
// Covidence's review summary is a stack of stage rows, each showing what is
// settled and what is still outstanding, with a way in. The outstanding count
// is the call to action, so it is the one that gets emphasis. Every number
// here comes from the stage metrics the backend derives from persisted state.
function stageLine(stage) {
  const m = stage.metrics || {};
  const num = (v) => (v === null || v === undefined ? 0 : Number(v) || 0);
  switch (stage.key) {
    case "planning": return { settled: `${num(m.inclusion_criteria)} inclusion · ${num(m.exclusion_criteria)} exclusion criteria`,
                              todo: app.overview.criteria_approved ? null : "not approved" };
    case "search": return { settled: `${num(m.unique_records)} unique records`,
                            todo: m.sufficiency_basis ? null : "search not confirmed" };
    case "deduplication": return { settled: `${num(m.duplicates_removed)} duplicates removed`,
                                   todo: num(m.ambiguous_candidates) ? `${num(m.ambiguous_candidates)} to check` : null };
    case "screening": return { settled: `${num(m.excluded)} excluded · ${num(m.included)} included`,
                               todo: num(m.awaiting_human) ? `${num(m.awaiting_human)} to screen` : null };
    case "retrieval": return { settled: `${num(m.obtained)} obtained`,
                               todo: num(m.missing) ? `${num(m.missing)} missing` : null };
    case "eligibility": return { settled: `${num(m.excluded)} excluded · ${num(m.included)} included`,
                                 todo: num(m.awaiting_human) ? `${num(m.awaiting_human)} to review` : null };
    case "extraction": return { settled: `${num(m.extracted)} extracted`,
                                todo: num(m.eligible_reports) - num(m.extracted) > 0 ? `${num(m.eligible_reports) - num(m.extracted)} to extract` : null };
    case "risk_of_bias": return { settled: `${num(m.assessed)} assessed · ${num(m.human_adjudicated)} adjudicated`,
                                  todo: num(m.eligible_reports) - num(m.assessed) > 0 ? `${num(m.eligible_reports) - num(m.assessed)} to assess` : null };
    case "synthesis": return { settled: m.method ? label(m.method) : "not started", todo: null };
    case "reporting": return { settled: m.generated ? (num(m.reconciliation_errors) ? `${num(m.reconciliation_errors)} inconsistencies` : "counts reconcile") : "not generated", todo: null };
    case "completion": return { settled: m.final_approval ? "approved" : "not approved", todo: null };
    default: return { settled: "", todo: null };
  }
}
function summaryStack() {
  const o = app.overview;
  const waiting = {};
  o.pending_actions.forEach((a) => { waiting[a.stage] = (waiting[a.stage] || 0) + 1; });
  return `<div class="summary">${o.stages.map((stage, i) => {
    const line = stageLine(stage);
    const needsYou = waiting[stage.key] || 0;
    const current = o.active_stage === stage.key;
    return `<a class="summary-row k-${esc(stage.status)} ${current ? "is-current" : ""}" href="#stage/${esc(stage.key)}">
      <span class="summary-n">${stage.status === "completed" ? "&#10003;" : i + 1}</span>
      <span class="summary-name">${esc(stage.label)}
        ${(stage.warnings || []).length ? `<span class="summary-warn" title="${esc(stage.warnings.join("\n"))}">&#9888; ${warningCount(stage.warnings.length)}</span>` : ""}</span>
      <span class="summary-settled">${esc(line.settled)}</span>
      <span class="summary-todo">${needsYou ? `<b class="hot">${needsYou} waiting on you</b>`
                                   : line.todo ? `<b>${esc(line.todo)}</b>` : ""}</span>
      <span class="summary-go">Open &rarr;</span></a>`;
  }).join("")}</div>`;
}

function agentBand() {
  const o = app.overview;
  const st = Object.fromEntries(o.stages.map((x) => [x.key, x]));
  const scr = st.screening.metrics || {}; const agree = scr.agreement || {};
  const assessed = scr.assessed || 0;
  return `<div class="card agent-band">
    <div class="card-head"><h2>${actorSymbol("agent")} Agents</h2>
      ${runStatePill(o)}</div>
    <p>${esc(o.activity)}</p>
    ${o.last_agent_event ? `<p class="muted">Last step: ${esc(ACTION_LABEL[o.last_agent_event.action] || label(o.last_agent_event.action))}${o.last_agent_event.target_id ? ` on <code>${esc(o.last_agent_event.target_id)}</code>` : ""} at ${esc(fmtTs(o.last_agent_event.timestamp))}</p>` : ""}
    ${assessed ? `<div class="agent-stats">
      <div class="agent-stat"><div class="v">${agree.unanimous || 0}</div><div class="l">Agreed 3&#8202;/&#8202;3</div></div>
      <div class="agent-stat"><div class="v">${agree.majority || 0}</div><div class="l">Split 2&#8202;/&#8202;3</div></div>
      <div class="agent-stat ${agree.disagreement ? "is-warn" : ""}"><div class="v">${agree.disagreement || 0}</div><div class="l">No agreement</div></div>
      <div class="agent-stat"><div class="v">${scr.human_overrides || 0}</div><div class="l">You overrode them</div></div>
      <div class="agent-stat ${scr.ungrounded_evidence ? "is-warn" : ""}"><div class="v">${scr.ungrounded_evidence || 0}</div><div class="l">Unverified quotes</div></div>
    </div>
    <p class="muted agent-foot">Across ${assessed} record${assessed === 1 ? "" : "s"} the agents assessed at title and abstract. A recommendation is advisory; only your decision moves a record.</p>` : ""}
    ${Object.keys(o.retry_counts || {}).length ? `<div class="notice warn"><span>Retries: ${esc(Object.entries(o.retry_counts).map(([k, v]) => `${label(k)} ×${v}`).join(", "))}</span></div>` : ""}
    ${(o.capabilities.local_models_on_cpu || []).length ? `<div class="notice warn"><span><b>The local model is not on the GPU</b>: ${esc(o.capabilities.local_models_on_cpu.map((m) => `${m.model} (${m.gpu_percent}% on GPU)`).join(", "))}. It still answers, many times slower, so a run looks stuck. This usually follows a reboot in which the model server started before the GPU driver: run <code>sudo systemctl restart ollama</code>, then check that <code>ollama ps</code> says <code>100% GPU</code>.</span></div>` : ""}
    ${o.capabilities.model_version && /heuristic/i.test(o.capabilities.model_version) ? `<div class="notice warn"><span>Screening and assessment currently use <b>rule-based stand-ins (no AI model set up)</b>, not a language model. To use a model, set <code>KHERAD_LLM_MODEL</code> and <code>KHERAD_LLM_BASE_URL</code> for a server on this machine (Ollama, vLLM, LM Studio), or a hosted provider's key such as <code>OPENAI_API_KEY</code>, in <code>.env</code> (see <code>.env.example</code>), then restart the workspace. Outputs are labelled accordingly in the audit trail.</span></div>` : ""}
  </div>`;
}

// A review advanced by the unattended runner is a different object from one a
// person walked through. Saying so on the summary is the honest place for it.
function automationBanner() {
  const auto = app.overview.automated_approvals || [];
  if (!auto.length) return "";
  const stages = [...new Set(auto.map((a) => a.title || label(a.gate)))];
  return `<div class="notice verify" style="margin-bottom:1rem"><span>
    <b>${auto.length} approval point${auto.length === 1 ? "" : "s"} in this review ${auto.length === 1 ? "was" : "were"} resolved
    automatically by the automatic run, not by a reviewer:</b> ${esc(stages.join("; "))}.
    Include / exclude decisions and the final approval are never resolved this way.
    The PRISMA automation disclosure records them.</span></div>`;
}

const MODE_LABEL = { automated: "Fully automated", human_in_loop: "Human in the loop", step_by_step: "Step by step" };
function resetScopeText(r) {
  const s = r.reset_scope || {};
  const parts = [];
  if (s.withdraws_downstream && s.withdraws_downstream.length) parts.push(`Also withdrawn (out of date): ${s.withdraws_downstream.join(", ")}.`);
  else parts.push("Later steps are not affected.");
  if (s.keeps_human_decisions) parts.push("Your own decisions on records are kept; only the agents' assessments are redone.");
  if (s.keeps_records) parts.push("Records are never removed.");
  parts.push("Nothing is deleted from the audit trail.");
  return parts.join(" ");
}
async function phaseControl(action, key) {
  const t = app.phases || { phases: [] }; const r = t.phases.find((x) => x.key === key) || { key, label: label(key) };
  try {
    if (action === "RUN") { await post("/api/phase/run", { phase: key }); toast(`${r.label} started \u2014 the agents are working in the background`); }
    else if (action === "PAUSE") { await post("/api/phase/pause", { phase: key }); toast(`${r.label} pauses after the current item`); }
    else if (action === "STOP") { await post("/api/phase/stop", { phase: key }); toast(`${r.label} stops after the current item`); }
    else if (action === "RESUME") { await post("/api/phase/resume", { phase: key }); toast(`${r.label} resumed`); }
    else if (action === "RERUN" || action === "RESET") {
      const verb = action === "RERUN" ? "Re-run" : "Reset";
      const note = await askText({ title: `${verb} ${r.label}?`, message: resetScopeText(r),
                                   label: "Why? (recorded in the audit trail)", confirmText: verb, danger: true });
      if (note === null) return;
      await post(action === "RERUN" ? "/api/phase/rerun" : "/api/phase/reset", { phase: key, note });
      toast(action === "RERUN" ? `${r.label} reset and running` : `${r.label} reset \u2014 run it when ready`);
    }
    await refresh(true);
  } catch (err) { toast(err.message, true); }
}
document.addEventListener("click", async (e) => {
  const resume = e.target.closest && e.target.closest("[data-run-resume]");
  if (resume) {
    e.preventDefault();
    try { await post("/api/run/resume", {}); toast("Run resumed"); await refresh(true); }
    catch (err) { toast(err.message, true); }
    return;
  }
  const b = e.target.closest && e.target.closest("[data-phase-control]");
  if (b && !b.disabled) { e.preventDefault(); phaseControl(b.dataset.phaseControl, b.dataset.phase); }
});
function controlPanel() {
  const t = app.phases; const o = app.overview;
  if (!t) return "";
  // A note every phase carries ("the review is complete; ...") is said once, above the table.
  const notes = t.phases.map((r) => r.note).filter(Boolean);
  const shared = notes.length >= 3 && notes.every((note) => note === notes[0]) ? notes[0] : "";
  const rows = t.phases.map((r) => {
    const c = r.counts || {};
    const glyph = `<span class="glyph g-${esc(r.status)}" aria-hidden="true">${PHASE_GLYPH_EXTRA[r.status] || PHASE_GLYPH[r.status] || "?"}</span>`;
    const human = r.human ? `<span title="A person decides at this phase">${actorTag("human", "human")}</span>` : "";
    const openHref = r.gate && r.status === "AWAITING_HUMAN" ? "#stage/" + esc(r.stage) : "#stage/" + esc(r.stage);
    let act = phaseControls(r, { compact: true });
    if (r.status === "RUNNING") act = `<span class="spinner"></span> ` + act;
    if (r.status === "STOPPING") act = `<span class="spinner"></span> stopping`;
    const num = (v) => `<td class="num">${v === undefined || v === null ? "" : esc(n(v))}</td>`;
    return `<tr class="${t.current_phase === r.key ? "is-current" : ""}">
      <td>${glyph}</td>
      <td><b>${esc(r.label)}</b>${human}<span class="phase-note">${esc(r.note && r.note !== shared ? r.note : "")}</span>${timeInline(r)}</td>
      <td class="phase-stage opt">${esc(label(r.status))}</td>
      ${num(c.input)}${num(c.output)}${num(c.failed)}${num(c.pending)}
      <td class="act">${act}</td></tr>`;
  }).join("");
  const cps = (t.human_checkpoints || []);
  const NEXT_VERB = { RUN: "Run", OPEN_REVIEW: "Decide what is waiting in", RESUME: "Resume the blocked" };
  const nx = t.next_action;
  const nextText = t.busy && t.busy.kind === "search" ? `<span class="spinner"></span> ${esc(t.busy.label)}`
    : o.agent_running ? `<span class="spinner"></span> agents working on ${esc(label(t.current_phase || ""))}${reviewLeft(t.timing)}`
    : (o.supervisor && o.supervisor.working) ? `<span class="spinner"></span> kherad live is working on ${esc(label(t.current_phase || ""))}${reviewLeft(t.timing)}`
    : nx ? `${esc(NEXT_VERB[nx.action] || nx.action)} <b>${esc(label(nx.phase))}</b>`
    : o.status === "completed" ? "the review is complete" : "nothing to do";
  return `<div class="card">
    <div class="card-head"><h2>Run controls</h2>${runStatePill(o)}</div>
    <div class="control-head">
      <span>Review <b>${esc(o.title || o.review_id)}</b></span>
      <span class="mode">Run mode: ${esc(MODE_LABEL[t.execution_mode] || t.execution_mode)}</span>
      <span class="muted">${cps.length ? "approval points: " + cps.map(label).join(", ") : "no approval points"}</span>
      <a class="btn btn-sm btn-ghost" href="#stage/planning">Change</a></div>
    ${t.review_complete ? `<div class="notice ok"><span>${esc(t.closed_reason)}</span></div>` : ""}
    ${t.run_control ? `<div class="notice warn"><span>
      The run is <b>${esc(t.run_control.label)}</b>${t.run_control.phase ? ` in ${esc(label(t.run_control.phase))}` : ""}${t.run_control.by ? `, at ${esc(t.run_control.by)}'s request` : ""}.
      Work already done is kept; resuming continues without redoing it.
      ${t.run_control.settling ? "" : `<button class="btn btn-sm btn-primary" data-run-resume="1">Resume run</button>`}</span></div>` : ""}
    <div class="control-next"><b>Next:</b> ${nextText}
      ${t.current_phase ? `<span class="muted">(current phase: ${esc(label(t.current_phase))})</span>` : ""}</div>
    ${shared && shared !== t.closed_reason ? `<p class="muted">Every phase: ${esc(shared)}</p>` : ""}
    ${fold(`overview.phases.${t.review_complete ? "done" : "live"}`, "Phases", `<div class="table-wrap"><table class="phase-table">
      <thead><tr><th></th><th>Phase</th><th class="opt">Status</th><th class="num">In</th><th class="num">Out</th><th class="num">Failed</th><th class="num">Pending</th><th></th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <small class="muted">\u2713 completed \u00b7 \u25cf running or waiting for you \u00b7 \u23f8 paused \u00b7 \u25a0 stopped \u00b7 \u25cb ready or not started \u00b7 \u2014 does not run in this mode \u00b7 \u2717 failed or blocked.
      Pause and Stop act between items and keep completed work; Resume continues without redoing it. Re-run and Reset withdraw the phase's outputs (kept in the audit trail) and what stood on them, with your reason recorded. The server refuses any action the phase's state does not allow.</small>`,
      // Open while the review is being worked on; a finished review's table is history.
      { open: !t.review_complete, note: `${t.phases.filter((r) => r.status === "COMPLETED").length} of ${t.phases.length} completed` })}
  </div>`;
}
async function runPhase(key) {
  try { await post("/api/phase/run", { phase: key }); toast(`${label(key)} started \u2014 the agents are working in the background`); await refresh(true); }
  catch (err) { toast(err.message, true); }
}
async function resetPhase(key) {
  const note = await askText({
    title: `Re-run ${label(key)}?`,
    message: `Re-running ${label(key)} withdraws its outputs and every later phase's. Nothing is deleted from the audit trail.`,
    label: "Why? (recorded in the audit trail)", confirmText: "Re-run", danger: true });
  if (note === null) return;
  try { await post("/api/phase/reset", { phase: key, note }); toast(`${label(key)} reset \u2014 run it when ready`); await refresh(true); }
  catch (err) { toast(err.message, true); }
}
document.addEventListener("click", (e) => {
  const run = e.target.closest && e.target.closest("[data-phase-run]");
  if (run) { e.preventDefault(); phaseControl("RUN", run.dataset.phaseRun); return; }
  const reset = e.target.closest && e.target.closest("[data-phase-reset]");
  if (reset) { e.preventDefault(); phaseControl("RESET", reset.dataset.phaseReset); }
});

function viewOverview() {
  return controlPanel() + viewOverviewBody();
}
function viewOverviewBody() {
  const o = app.overview;
  return `
    ${automationBanner()}
    ${attentionPanel()}
    <div class="grid grid-attention" style="margin-top:1rem">
      <div class="stack">
        <div class="card card-flush"><div class="card-head" style="padding:0 .2rem"><h2>Review pipeline</h2>
          <span class="muted">${o.stages.filter((x) => x.status === "completed" || x.status === "completed_with_warnings").length} of ${o.stages.length} stages complete</span></div>
          ${summaryStack()}
          <div class="legend"><span class="l-completed">completed</span><span class="l-active">active</span><span class="l-awaiting_human">awaiting you</span><span class="l-needs_verification">needs verification</span><span class="l-completed_with_warnings">warnings</span><span class="l-failed">failed / blocked</span></div>
        </div>
      </div>
      <div class="stack">
        ${agentBand()}
        ${warningsPanel()}
      </div>
    </div>
    <div class="card" style="margin-top:1rem"><div class="card-head"><h2>Recent activity</h2><a href="#activity">Full audit trail &rarr;</a></div>
      ${fold("overview.activity", "The latest steps", `<div class="events">${eventRows(o.recent_events)}</div>`,
             { note: `${(o.recent_events || []).length} most recent` })}</div>`;
}
function bindOverview() {
  if ($("#stopRunBtn2")) $("#stopRunBtn2").onclick = async () => {
    try { await post("/api/run/stop", {}); toast("Stopping after the current item"); await refresh(true); }
    catch (err) { toast(err.message, true); }
  };
  bindGateForms();
  const b = $("#runBtn2"); if (b) b.onclick = runAgents;
  bindEventRows();
}

export { attentionPanel, warningsPanel, stageLine, summaryStack, agentBand, automationBanner, MODE_LABEL, resetScopeText, phaseControl, controlPanel, runPhase, resetPhase, viewOverview, viewOverviewBody, bindOverview };
