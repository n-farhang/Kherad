/* A logged-in account on the page.
 *
 * The login is the answer to "who are you", so the reviewer chooser must not
 * open for an account; the footer says which reviewer the account is on this
 * review; and logging out reaches the server, which it did not while a review
 * was open: the path was prefixed with the review and matched nothing.
 */
import assert from "node:assert/strict";
import test from "node:test";

const elements = {};
function stub() {
  return {
    textContent: "", title: "", innerHTML: "", hidden: false, value: "", dataset: {}, onclick: null,
    classList: { toggle() {} }, focus() {}, addEventListener() {}, setAttribute() {},
    querySelector: () => stub(), querySelectorAll: () => [],
  };
}
let dialogs = 0;
globalThis.document = {
  body: { appendChild() {}, classList: { add() {}, remove() {} } }, activeElement: null,
  createElement: (tag) => { if (tag === "dialog") dialogs += 1; return stub(); },
  querySelector: (sel) => (elements[sel] ||= stub()), querySelectorAll: () => [],
};
const requests = [];
globalThis.fetch = async (path, options) => {
  requests.push({ path, options });
  return { status: 200, statusText: "OK", json: async () => ({}) };
};

const { renderChrome } = await import("../../ui/js/shell.js");
const { scoped, post } = await import("../../ui/js/api.js");
const { app } = await import("../../ui/js/state.js");

function overview(named) {
  return {
    review_id: "r", title: "A review", workflow_version: 1, counts: { unique_records: 0 },
    pending_actions: [], status: "running", status_label: "Running", capabilities: { orchestrator: true },
    reviewers: named.length ? named : ["local-reviewer"], named_reviewers: named,
    reviewer: "grace", reviewer_chosen: true,
  };
}
function render() {
  try { renderChrome(); } catch { /* the workflow strip needs more page than this stub has */ }
  return elements["#sidebarFoot"].innerHTML;
}

test("an account is never asked who it is, and is told which reviewer it is", () => {
  app.reviewId = "r";
  app.session = { logins: true, account: { username: "grace", display_name: "Grace Hopper" } };
  app.overview = overview(["ada", "grace"]);
  const foot = render();
  assert.equal(dialogs, 0, "no chooser for a logged-in account");
  assert.match(foot, /Grace Hopper/);
  assert.match(foot, /Reviewer 2 of 2/);
  assert.match(foot, />Log out</);
  // The page's own rule, not only the server's: even an overview that says no
  // name was chosen must not put the chooser in front of a logged-in account.
  app.overview = { ...overview(["ada", "grace"]), reviewer_chosen: false };
  render();
  assert.equal(dialogs, 0, "no chooser for an account, whatever the overview says");
  assert.doesNotMatch(elements["#sidebarFoot"].innerHTML, /switchReviewer/);
});

test("an account the protocol does not name is told it can only read", () => {
  app.session = { logins: true, account: { username: "grace", display_name: "Grace Hopper" } };
  app.overview = overview(["ada"]);
  assert.match(render(), /Can read; not a reviewer here/);
  assert.match(render(), /href="\/password"/, "a logged-in reviewer can change their password");
  app.overview = overview([]);
  assert.match(render(), /Reviewer of record/, "a protocol that names nobody lets any account decide");
});

test("logging out and asking who is logged in are never scoped to a review", () => {
  app.reviewId = "r";
  assert.equal(scoped("/api/logout"), "/api/logout");
  assert.equal(scoped("/api/session"), "/api/session");
  assert.equal(scoped("/api/overview"), "/api/r/r/overview");
});

test("every write says which account the page is acting as", async () => {
  app.reviewId = "r";
  app.session = { logins: true, account: { username: "grace", display_name: "Grace Hopper" } };
  await post("/api/decisions", { record_id: "x" });
  const sent = requests.at(-1);
  assert.equal(sent.path, "/api/r/r/decisions");
  assert.equal(sent.options.headers["X-Kherad-Account"], "grace",
    "a tab open as grace is refused, not recorded as whoever logged in on this browser since");
});
