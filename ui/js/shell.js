import { api, signedOut, post } from "./api.js";
import { askChoice, askConfirm } from "./components/dialog.js";
import { $, esc, n, label, toast, pill, badge, runStatePill } from "./dom.js";
import { refresh } from "./runtime.js";
import { STAGE_STATUS_LABEL, app } from "./state.js";

function initials(name) {
  const parts = String(name || "?").trim().split(/[\s._-]+/).filter(Boolean);
  return ((parts[0] || "?")[0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}
function renderChrome() {
  const back = $("#backToProjects");
  if (back) back.hidden = !app.reviewId;
  if (!app.reviewId) {
    $("#reviewTitle").textContent = "Your reviews";
    $("#reviewTitle").title = "";
    $("#reviewMeta").innerHTML = `<span>${(app.reviews || []).filter((r) => !r.archived).length} current</span>`;
    const nav = $("#stageNav"); if (nav) nav.innerHTML = "";
    const account = app.session && app.session.account;
    if (account) {
      $("#sidebarFoot").innerHTML = `<div class="who"><span class="avatar">${esc(initials(account.display_name))}</span>
        <span><b>${esc(account.display_name)}</b><span>${esc(account.username)}
          · <a href="/password">password</a></span></span>
        <button id="signOut" class="sign-out" title="Log out of this browser; running agents keep running">Log out</button></div>`;
      $("#signOut").onclick = signOut;
    }
    return;
  }
  const o = app.overview;
  const title = o.title || o.review_id;
  $("#reviewTitle").textContent = title;
  $("#reviewTitle").title = title;
  $("#reviewMeta").innerHTML = [
    `<span title="Review identifier"><code>${esc(o.review_id)}</code></span>`,
    `<span>Protocol v${esc(o.workflow_version)}</span>`,
    `<span>${esc(n(o.counts.unique_records))} unique records</span>`,
    o.counts.studies_included !== undefined ? `<span>${esc(n(o.counts.studies_included))} included</span>` : "",
  ].filter(Boolean).join("");

  const pending = o.pending_actions.length;
  // `kherad live` beside this server advances the review from its own process:
  // the page says so, and does not offer to run what is already being run.
  const live = o.supervisor;
  const runLabel = o.agent_running ? `<span class="spinner"></span> Agents working…`
    : live ? (live.working ? `<span class="spinner"></span> kherad live working…` : "kherad live attached")
    : o.status === "blocked" ? "On hold — resume below"
    : o.status === "completed" ? "Review complete"
    : (app.phases && app.phases.execution_mode === "step_by_step") ? "Run next phase"
    : "Run agents";
  const busy = o.agent_running || Boolean(app.phases && app.phases.busy);
  const canRun = !busy && !live && o.status === "running" && o.capabilities.orchestrator && !pending;
  const runTitle = live ? "kherad live is advancing this review by itself and takes the next phase as soon as one is ready. To run phases from here, stop it in its terminal (Ctrl-C)."
    : o.capabilities.orchestrator ? "Continue the review from where it stopped"
    : "Automatic running is not set up on this server (start serve with --factory, or with its default setup)";
  $("#topbarRight").innerHTML = `
    ${app.deferred ? `<span class="pill s-pending" title="Your unsaved text is being protected, so this panel is not auto-refreshing. It updates when you save or change view."><span class="pill-dot"></span>edits held</span>` : ""}
    ${runStatePill(o)}
    <a class="btn btn-sm" href="#stage/reporting" title="PRISMA 2020 flow and the automation disclosure">PRISMA</a>
    ${pending ? `<a class="btn btn-human" href="#stage/${esc((o.pending_actions[0] || {}).stage || "screening")}">Review ${pending} decision${pending === 1 ? "" : "s"} &rarr;</a>` : ""}
    <button id="pauseRunBtn" class="btn btn-sm" ${busy ? "" : "disabled"}
      title="${busy ? "Stop launching new work; the item in flight is finished and kept" : "Nothing is running"}">Pause</button>
    <button id="stopRunBtn" class="btn btn-sm btn-danger" ${busy ? "" : "disabled"}
      title="${busy ? "Stop after the current item; everything done so far is kept" : "Nothing is running"}">Stop</button>
    ${(app.phases && app.phases.run_control && !busy)
      ? `<button id="resumeRunBtn" class="btn btn-sm btn-primary" title="Continue from where it stopped; nothing already done is redone">Resume run</button>` : ""}
    <button id="runBtn" class="btn-primary" ${canRun ? "" : "disabled"} title="${esc(runTitle)}">${runLabel}</button>`;
  $("#runBtn").onclick = runAgents;
  const runControl = async (path, message) => {
    try { await post(path, {}); toast(message); await refresh(true); }
    catch (err) { toast(err.message, true); }
  };
  if ($("#pauseRunBtn")) $("#pauseRunBtn").onclick = () => runControl("/api/run/pause", "Pausing after the current item");
  if ($("#stopRunBtn")) $("#stopRunBtn").onclick = () => runControl("/api/run/stop", "Stopping after the current item");
  if ($("#resumeRunBtn")) $("#resumeRunBtn").onclick = () => runControl("/api/run/resume", "Run resumed");

  document.querySelectorAll("#tabs a").forEach((a) => {
    const on = a.dataset.view === app.view;
    a.classList.toggle("is-active", on); a.setAttribute("aria-selected", String(on));
  });

  const panel = o.reviewers || [];
  const account = app.session && app.session.account;
  // With accounts the login is the answer to "who are you"; the chooser is for
  // a workspace without them, where the protocol names several people.
  const several = panel.length > 1 && !account;
  const name = account ? account.display_name : (several && !o.reviewer_chosen ? "Who are you?" : o.reviewer);
  $("#sidebarFoot").innerHTML = `
    <div class="who"><span class="avatar">${esc(initials(name))}</span>
      <span><b>${esc(name)}</b><span>${account ? esc(accountRole(account, o.named_reviewers || [])) + ` · <a href="/password">password</a>`
        : several ? `one of ${panel.length} reviewers${o.reviewer_chosen ? ` · <a href="#" id="switchReviewer">switch</a>` : ""}` : "Reviewer of record"}</span></span>
      <button id="signOut" class="sign-out" title="Log out of this browser; running agents keep running">${account ? "Log out" : "Sign out"}</button></div>
    <div class="env">AI assessors <code>${esc(o.capabilities.model_version || "none attached")}</code></div>`;
  $("#signOut").onclick = signOut;
  if ($("#switchReviewer")) $("#switchReviewer").onclick = (e) => { e.preventDefault(); chooseReviewer(true); };
  if (several && !o.reviewer_chosen) chooseReviewer(false);
  renderWorkflow();
}

// What this account is on the open review: Reviewer 1 or 2, any reviewer
// where the protocol names nobody, or a reader where it names others.
function accountRole(account, named) {
  const at = named.indexOf(account.username);
  if (at >= 0) return named.length > 1 ? `Reviewer ${at + 1} of ${named.length}` : "Reviewer";
  return named.length ? "Can read; not a reviewer here" : "Reviewer of record";
}

// The protocol names several reviewers and this session has not said which
// one it is. Nothing can be decided until it does: every vote is attributed
// to a person, and the server refuses one from a name it does not know.
let choosing = false;
async function chooseReviewer(again) {
  if (choosing) return; choosing = true;
  try {
    const o = app.overview; const names = o.reviewers || [];
    const answer = await askChoice({ title: again ? "Switch reviewer" : "Who are you?",
      message: "This review is screened independently by the reviewers named in the protocol. Your votes are recorded under your name, and you will not see the others' votes on a record until you have voted on it.",
      label: "Reviewer", options: names.map((n) => ({ value: n, label: n })), value: o.reviewer_chosen ? o.reviewer : "", note: false, confirmText: "Continue" });
    if (answer === null) return;
    const name = answer.choice;
    await post("/api/session/reviewer", { name }); toast(`Signed in as ${name}`); await refresh(true);
  } catch (err) { toast(err.message, true); }
  finally { choosing = false; }
}

// The metric line under a stage name; the same string is used by the sidebar
// rail and by the pipeline panel on the overview.
function stageMetric(s) {
  const m = s.metrics || {};
  switch (s.key) {
    case "planning": return `${m.inclusion_criteria} incl · ${m.exclusion_criteria} excl`;
    case "search": return `${n(m.unique_records)} unique · ${m.sources_searched} source${m.sources_searched === 1 ? "" : "s"}`;
    case "deduplication": return `${n(m.duplicates_removed)} removed${m.ambiguous_candidates ? ` · ${m.ambiguous_candidates} to check` : ""}`;
    case "screening": return `${(m.human_decided || 0) + (m.automated_decided || 0)}/${m.records} decided${m.awaiting_human ? ` · ${m.awaiting_human} waiting` : ""}`;
    case "retrieval": return `${m.obtained} obtained · ${m.missing} missing`;
    case "eligibility": return `${(m.human_decided || 0) + (m.automated_decided || 0)}/${m.assessed} decided`;
    case "extraction": return `${m.extracted}/${m.eligible_reports} reports${m.with_conflicts ? ` · ${m.with_conflicts} conflicts` : ""}`;
    case "risk_of_bias": return `${m.assessed}/${m.eligible_reports} assessed · ${m.human_adjudicated} adjudicated`;
    case "synthesis": return m.method ? label(m.method) : "not started";
    case "reporting": return m.generated ? (m.reconciliation_errors ? `${m.reconciliation_errors} inconsistencies` : "counts reconcile") : "not generated";
    case "completion": return m.final_approval ? "approved" : "not approved";
    default: return "";
  }
}
function renderWorkflow() {
  const o = app.overview;
  const done = o.stages.filter((s) => s.status === "completed" || s.status === "completed_with_warnings").length;
  $("#railProgress").textContent = `${done}/${o.stages.length}`;
  const waiting = {};
  o.pending_actions.forEach((a) => { waiting[a.stage] = (waiting[a.stage] || 0) + 1; });
  const open = app.view === "stage" ? app.stageKey : null;
  $("#workflow").innerHTML = o.stages.map((s) => {
    const tip = [`${s.label} — ${STAGE_STATUS_LABEL[s.status] || label(s.status)}`].concat(s.warnings || []).join("\n");
    return `<li><button class="rail-item k-${esc(s.status)} ${o.active_stage === s.key ? "is-current" : ""} ${open === s.key ? "is-open" : ""}"
        data-stage="${esc(s.key)}" title="${esc(tip)}" ${o.active_stage === s.key ? 'aria-current="step"' : ""}>
      <span class="sr-only">${esc(STAGE_STATUS_LABEL[s.status] || label(s.status))}: </span>
      <span class="rail-dot" aria-hidden="true"></span>
      <span class="rail-label">${esc(s.label)}${waiting[s.key] ? `<span class="rail-badge">${waiting[s.key]}</span>` : ""}</span>
      <span class="rail-metric">${esc(stageMetric(s))}</span></button></li>`;
  }).join("");
  document.querySelectorAll(".rail-item").forEach((b) => (b.onclick = () => gotoStage(b.dataset.stage)));
}
function stageHref(key) { return `#stage/${key}`; }
function gotoStage(key) { location.hash = stageHref(key); closeNav(); }

async function signOut() {
  const logins = app.session && app.session.logins;
  if (!await askConfirm({ title: logins ? "Log out of this workspace?" : "Sign out of this workspace?",
                          message: (logins ? "You will need your username and password to get back in."
                            : "You will need the link the server printed to get back in.")
                            + " Agents that are running keep running.",
                          confirmText: logins ? "Log out" : "Sign out", danger: true })) return;
  try { await post("/api/logout", {}); } catch (err) { /* the session is gone either way */ }
  signedOut();
}

async function runAgents() {
  const btn = $("#runBtn"); btn.disabled = true;
  try { const r = await post("/api/run", {}); toast(r.started ? "Agents started" : r.reason || "Not started"); }
  catch (err) { toast(err.message, true); }
  await refresh(true);
}

function closeNav() { document.body.classList.remove("nav-open"); $("#scrim").hidden = true; $("#navToggle").setAttribute("aria-expanded", "false"); }
function openNav() { document.body.classList.add("nav-open"); $("#scrim").hidden = false; $("#navToggle").setAttribute("aria-expanded", "true"); }

export { initials, renderChrome, stageMetric, renderWorkflow, stageHref, gotoStage, signOut, runAgents, closeNav, openNav };
