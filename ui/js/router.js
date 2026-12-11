import { captureDisclosures, restoreDisclosures } from "./disclosure.js";
import { $, esc, toast } from "./dom.js";
import { viewActivity, bindActivity } from "./pages/activity.js";
import { viewOverview, bindOverview } from "./pages/overview.js";
import { viewProjects, bindProjects, loadProjects, openReview } from "./pages/projects.js";
import { viewRecord, bindRecord } from "./pages/record.js";
import { viewRecords, bindRecords } from "./pages/records.js";
import { viewStage, bindStage } from "./pages/stage.js";
import { renderChrome } from "./shell.js";
import { app } from "./state.js";

// Which page is showing: a disclosure is carried across a rebuild of the same
// one, never onto another.
const viewKey = () => [app.reviewId, app.view, app.stageKey, app.recordId, app.tab].join("|");

async function renderView() {
  const main = $("#main");
  const opened = captureDisclosures(main, viewKey());
  switch (app.view) {
    case "stage": main.innerHTML = await viewStage(app.stageKey); bindStage(app.stageKey); break;
    case "records": main.innerHTML = await viewRecords(); bindRecords(); break;
    case "record": main.innerHTML = await viewRecord(app.recordId); bindRecord(); break;
    case "activity": main.innerHTML = await viewActivity(); bindActivity(); break;
    case "projects": main.innerHTML = viewProjects(); bindProjects(); break;
    default: main.innerHTML = viewOverview(); bindOverview();
  }
  restoreDisclosures(main, opened, viewKey());
  app.dirty = false;
}

// Older links (and the tests) still use the flat hashes; keep them working by
// sending them to the stage that now owns that content.
const LEGACY_HASH = { setup: "stage/planning", prisma: "stage/reporting", queue: null };
function route() {
  let hash = location.hash.replace(/^#/, "") || "projects";
  // The open project lives in the URL: #r/<review-id>/<where-in-it>. That makes a
  // link to a stage a link to that stage *of that review*, which matters as soon
  // as there is more than one — and it means a reload cannot land on one
  // project's page holding another's data.
  if (hash === "projects" || hash === "") {
    if (app.reviewId) { app.reviewId = null; app.overview = null; }
    app.view = "projects";
    loadProjects();
    return;
  }
  if (hash.startsWith("r/")) {
    const rest = hash.slice(2);
    const slash = rest.indexOf("/");
    const id = decodeURIComponent(slash < 0 ? rest : rest.slice(0, slash));
    hash = slash < 0 ? "overview" : rest.slice(slash + 1) || "overview";
    if (id !== app.reviewId) { openReview(id, hash); return; }
  } else if (app.reviewId) {
    // A within-project link written without the prefix — every existing one is.
    // Normalised here rather than at seventeen call sites.
    location.replace(`#r/${encodeURIComponent(app.reviewId)}/${hash}`);
    return;
  } else {
    app.view = "projects";
    loadProjects();
    return;
  }
  if (hash in LEGACY_HASH) {
    const target = LEGACY_HASH[hash] || `stage/${(app.overview && app.overview.active_stage) || "screening"}`;
    location.replace(`#${target}`);
    return;
  }
  if (hash.startsWith("record/")) { app.view = "record"; app.recordId = decodeURIComponent(hash.slice(7)); }
  else if (hash.startsWith("stage/")) {
    // stage/<key>[/<tab>] — keeping the tab in the URL makes it shareable and
    // survives the reload the workspace does when a decision is recorded.
    const [key, tab] = hash.slice(6).split("/");
    app.view = "stage"; app.stageKey = key;
    if (tab) app.tab = tab;
  }
  else app.view = hash;
  if (app.overview) {
    renderChrome();
    renderView().catch((err) => {
      toast(err.message, true);
      $("#main").innerHTML = `<div class="card blocked"><h2>This view could not be loaded</h2><p>${esc(err.message)}</p>
        <p class="muted">If you changed the code, stop the server and run <code>serve</code> again: the page reloads by itself but the server does not.</p></div>`;
    });
  }
}

export { renderView, LEGACY_HASH, route };
