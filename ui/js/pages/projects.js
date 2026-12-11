import { api, post } from "../api.js";
import { askText } from "../components/dialog.js";
import { pickTemplateFile, describeTemplate } from "../components/protocol_template.js";
import { $, esc, n, fmtTs, label, toast, pill, runStatePill } from "../dom.js";
import { refresh, rerender } from "../runtime.js";
import { renderChrome } from "../shell.js";
import { app } from "../state.js";

// The first screen. Reviews are independent projects — separate database,
// provenance, agents, files and PRISMA — so the dashboard lists them rather
// than presenting one review as though it were the whole application.
function viewProjects() {
  const rows = (app.reviews || []).filter((r) => app.reviewsTab === "archived" ? r.archived : !r.archived);
  return `<div class="card"><div class="card-head"><h2>Your reviews</h2>
      <div><button class="btn" id="newFromTemplate" title="Start from a protocol saved from another review">Start from a saved protocol</button>
      <button class="btn-primary" id="newReview">Start a new review</button></div></div>
    <div class="tabs-row" role="tablist">${[["current", "Current reviews"], ["archived", "Archived reviews"]].map(([key, text]) =>
      `<button type="button" role="tab" class="tab ${app.reviewsTab === key ? "is-active" : ""}" aria-selected="${app.reviewsTab === key}" data-rtab="${key}">${text}</button>`).join("")}
    </div>
    ${rows.length ? `<div class="projects">${rows.map(projectRow).join("")}</div>`
      : `<p class="empty">${app.reviewsTab === "archived" ? "No archived reviews." : "No reviews yet. Start one above."}</p>`}
    </div>`;
}
function projectRow(r) {
  // What a reviewer needs to choose between projects: how far it has got and
  // whether it is waiting for them. Anything more would make the dashboard
  // slower with every review they have ever made.
  const waiting = r.awaiting_you
    ? `<span class="pill s-awaiting_human"><span class="pill-dot"></span>${r.awaiting_you} waiting for you</span>`
    : runStatePill(r);
  return `<div class="project-row">
    <div class="project-main">
      <a href="#" class="project-open" data-id="${esc(r.review_id)}">${esc(r.title)}</a>
      <div class="muted">${esc(r.research_question || "")}</div>
      <div class="project-meta">
        <code>${esc(r.review_id)}</code>
        <span>${esc(n(r.records))} records</span>
        <span>${esc(n(r.decided))}/${esc(n(r.screened))} screened decided</span>
        ${r.unattended ? `<span title="The agents decide; recorded as automated">runs automatically</span>` : `<span>you decide</span>`}
        <span>updated ${esc(fmtTs(r.updated_at))}</span>
      </div>
    </div>
    <div class="project-side">${waiting}
      <button class="btn-sm project-archive" data-id="${esc(r.review_id)}" data-archived="${r.archived ? "1" : "0"}">
        ${r.archived ? "Restore" : "Archive"}</button>
      <button class="btn-sm btn-danger project-delete" data-id="${esc(r.review_id)}"
        title="Permanently remove this review and everything in it">Delete</button></div>
    ${app.deleting === r.review_id ? deleteConfirm(r) : ""}
  </div>`;
}
// Deletion is irreversible, so it is deliberately awkward: the consequences are
// spelled out in the numbers this review actually holds, the id has to be typed
// exactly, and a reason is required because it is the only thing that outlives
// the review. Archiving stays one click away for the cases this is not.
function deleteConfirm(r) {
  return `<form class="delete-confirm" data-id="${esc(r.review_id)}">
    <h4>Delete this review permanently?</h4>
    <p class="muted">This removes <b>${esc(n(r.records))} records</b>, <b>${esc(n(r.decided))} recorded decisions</b>,
      every full text, the whole audit trail and the PRISMA counts derived from it.
      It cannot be undone. Only a line naming the review, when it was deleted and why is kept.
      If you may want it back, <b>archive</b> it instead.</p>
    <label>Type <code>${esc(r.review_id)}</code> to confirm</label>
    <input type="text" class="del-id" autocomplete="off" placeholder="${esc(r.review_id)}">
    <label>Why is it being deleted?</label>
    <input type="text" class="del-note" autocomplete="off" placeholder="a test review; the protocol was never registered">
    <div class="form-foot">
      <button class="btn-sm btn-danger del-go" disabled>Delete permanently</button>
      <button type="button" class="btn-sm del-cancel">Cancel</button>
    </div></form>`;
}

const GATES = ["criteria", "search", "screening", "eligibility", "final"];

function bindProjects() {
  document.querySelectorAll(".project-delete").forEach((b) => (b.onclick = () => {
    app.deleting = app.deleting === b.dataset.id ? null : b.dataset.id;
    rerender();
  }));
  document.querySelectorAll(".delete-confirm").forEach((form) => {
    const id = form.dataset.id;
    const field = form.querySelector(".del-id");
    const note = form.querySelector(".del-note");
    const go = form.querySelector(".del-go");
    const check = () => { go.disabled = field.value.trim() !== id || !note.value.trim(); };
    field.oninput = check; note.oninput = check;
    form.querySelector(".del-cancel").onclick = () => { app.deleting = null; rerender(); };
    form.onsubmit = async (e) => {
      e.preventDefault();
      go.disabled = true;
      try {
        const result = await post("/api/reviews/delete",
                                  { review_id: id, confirmation: field.value.trim(), note: note.value.trim() });
        app.deleting = null;
        if (app.reviewId === id) { app.reviewId = null; app.view = "projects"; location.hash = "#projects"; }
        toast(`${id} deleted — ${result.tombstone.records} records and ${result.tombstone.events} audit trail entries are gone`);
        await loadProjects();
      } catch (err) { toast(err.message, true); check(); }
    };
    field.focus();
  });
  document.querySelectorAll("[data-rtab]").forEach((b) => (b.onclick = () => {
    app.reviewsTab = b.dataset.rtab; rerender();
  }));
  document.querySelectorAll(".project-open").forEach((a) => (a.onclick = (e) => {
    e.preventDefault(); openReview(a.dataset.id);
  }));
  document.querySelectorAll(".project-archive").forEach((b) => (b.onclick = async () => {
    const archiving = b.dataset.archived !== "1";
    const reviewId = b.dataset.id;
    const note = archiving
      ? await askText({ title: "Archive this review?", label: "Why are you archiving it?",
                        message: "Nothing is deleted. It moves to the Archived tab and can be restored from there.",
                        confirmText: "Archive" })
      : "";
    if (archiving && note === null) return;
    try {
      await post("/api/reviews/archive", { review_id: reviewId, archived: archiving, note: note || "" });
      toast(archiving ? "Review archived — nothing was deleted" : "Review restored");
      await loadProjects();
    } catch (err) { toast(err.message, true); }
  }));
  const fromTemplate = $("#newFromTemplate");
  if (fromTemplate) fromTemplate.onclick = async () => {
    const template = await pickTemplateFile();
    if (!template) return;
    const title = await askText({ title: "New review from a saved protocol", label: "Title", rows: 1,
      value: (template.protocol && template.protocol.title) || "", confirmText: "Create review",
      message: `${describeTemplate(template)} The new review gets its question, criteria and search; `
        + "it runs its own search and you approve its criteria yourself." });
    if (title === null || !title.trim()) return;
    try {
      // OpenAlex to begin with: it covers every field, where PubMed, the default until now, covers
      // health. The reviewer chooses the review's databases on its protocol page.
      const made = await post("/api/reviews", { protocol: { title, version: 1, human_approval_gates: GATES },
                                                template });
      toast(`Created ${made.title} from the saved protocol`);
      await openReview(made.review_id);
    } catch (err) { toast(err.message, true); }
  };
  const create = $("#newReview");
  if (create) create.onclick = async () => {
    const title = await askText({ title: "New review", label: "Title", rows: 1, confirmText: "Next" });
    if (title === null || !title.trim()) return;
    const question = await askText({ title: "New review", label: "Research question",
                                     message: `Starting “${title}”.`, confirmText: "Create review" });
    if (question === null) return;
    try {
      const made = await post("/api/reviews", { protocol: {
        title, research_question: question, version: 1,
        inclusion_criteria: [], exclusion_criteria: [], search_sources: ["openalex"],
        human_approval_gates: GATES } });
      toast(`Created ${made.title}`);
      await openReview(made.review_id);
    } catch (err) { toast(err.message, true); }
  };
}
async function loadProjects() {
  // The first page after logging in is this one, reached by the router without
  // a refresh: ask who is logged in here too, or the sidebar has no name and no
  // Log out until a review is opened.
  if (app.session === undefined) app.session = await api("/api/session").catch(() => null);
  app.reviews = (await api("/api/reviews?archived=true")).reviews;
  renderChrome();
  await rerender();
}
async function openReview(id, view = "overview") {
  app.reviewId = id;
  // A link to another review's ledger is a link to that ledger. Dropping the
  // page and landing on the summary made every cross-review link a guess.
  app.view = view.startsWith("stage/") ? "stage" : view.startsWith("record/") ? "record" : view;
  if (view.startsWith("stage/")) { const [key, tab] = view.slice(6).split("/"); app.stageKey = key; if (tab) app.tab = tab; }
  if (view.startsWith("record/")) app.recordId = decodeURIComponent(view.slice(7));
  app.overview = app.queue = app.prisma = app.sources = app.records = app.events = null;
  const want = `#r/${encodeURIComponent(id)}/${view}`;
  if (location.hash !== want) { location.hash = want; }
  await refresh(true);
}
function closeReview() {
  app.reviewId = null;
  app.view = "projects";
  location.hash = "#projects";
}

export { viewProjects, projectRow, deleteConfirm, bindProjects, loadProjects, openReview, closeReview };
