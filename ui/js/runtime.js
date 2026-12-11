import { api } from "./api.js";
import { $, esc, toast } from "./dom.js";
import { holdRender, pollDelay } from "./polling.js";
import { app } from "./state.js";

// What the runtime needs from above it, registered by main.js. The runtime
// decides *when* to render; the router and the shell decide *what*. Holding
// the functions here rather than importing them is what keeps a page from
// importing the router that imports the page.
export const hooks = { loadProjects: null, renderChrome: null, renderView: null, route: null };
export const rerender = () => hooks.renderView();
export const navigate = () => hooks.route();

// The panel is rebuilt from server state on every render, so a background poll
// would discard anything typed into a form. Hold the rebuild while the reviewer
// is editing; the header and workflow strip carry no inputs and keep updating.
function isEditing() {
  return holdRender({
    activeElement: document.activeElement,
    main: $("#main"),
    fileInputs: [...document.querySelectorAll("#main input[type=file]")],
    dirty: app.dirty,
  });
}
async function refresh(full, background) {
  // Who is logged in does not change while the page is open; asked once.
  if (app.session === undefined) app.session = await api("/api/session").catch(() => null);
  if (!app.reviewId) { app.view = "projects"; return hooks.loadProjects(); }
  try {
    app.overview = await api("/api/overview");
    // The overview acts as whoever this browser is logged in as now. If that
    // is no longer the account this page loaded with, say so and follow it.
    const account = app.session && app.session.account;
    if (account && app.overview.reviewer !== account.username) {
      app.session = await api("/api/session").catch(() => null);
      const now = app.session && app.session.account;
      toast(`This browser is now logged in as ${now ? now.display_name : "nobody"}`, true);
    }
    // The control panel is derived from the same state as the overview, one
    // request further: which phase is next, and what each one is waiting on.
    app.phases = await api("/api/phases").catch(() => null);
    const hold = Boolean(background) && isEditing();
    if (!hold && (app.view === "queue" || full)) app.queue = await api("/api/queue");
    app.deferred = hold;
    hooks.renderChrome();
    if (!hold) await hooks.renderView();
    schedule();
  } catch (err) { $("#main").innerHTML = `<div class="card blocked"><h2>Cannot load review</h2><p>${esc(err.message)}</p></div>`; }
}
function schedule() {
  clearTimeout(app.timer);
  app.timer = setTimeout(() => refresh(false, true), pollDelay(app.overview));
}

export { isEditing, refresh, schedule };
