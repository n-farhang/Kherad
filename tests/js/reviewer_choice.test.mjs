/* Saying who you are, on a review the protocol gives several reviewers.
 *
 * The picker once posted the dialog's whole answer, {choice, note}, as the
 * name, so the server knew no reviewer by it and nobody could sign in; it also
 * demanded a ledger note for what is not a judgment. Run under a stand-in DOM
 * just large enough for the shell and the dialog.
 */
import assert from "node:assert/strict";
import test from "node:test";

function stub() {
  return {
    textContent: "", title: "", innerHTML: "", hidden: false, value: "", dataset: {}, onclick: null,
    classList: { toggle() {} }, focus() {}, addEventListener() {},
    querySelector: () => stub(), querySelectorAll: () => [],
  };
}

const dialogs = [];
function fakeDialog() {
  const listeners = {};
  const form = { handlers: [], addEventListener(type, fn) { if (type === "submit") this.handlers.push(fn); } };
  const choice = { value: "", focus() {} };
  const input = { value: "", focus() {} };
  const dialog = {
    className: "", innerHTML: "", returnValue: "", opened: false,
    querySelector(sel) {
      if (sel === "form") return form;
      if (sel === "#modalChoice") return choice;
      if (sel === "#modalInput") return this.innerHTML.includes('id="modalInput"') ? input : null;
      return stub();
    },
    addEventListener(type, fn) { listeners[type] = fn; },
    showModal() { this.opened = true; },
    remove() {},
    // What a click on the confirm button does: submit, then close unless prevented.
    confirm(value) {
      choice.value = value;
      let prevented = false;
      for (const fn of form.handlers) fn({ submitter: { value: "ok" }, preventDefault: () => { prevented = true; } });
      if (prevented) return false;
      this.returnValue = "ok";
      listeners.close();
      return true;
    },
  };
  dialogs.push(dialog);
  return dialog;
}

globalThis.document = {
  body: { appendChild() {} }, activeElement: null,
  createElement: (tag) => (tag === "dialog" ? fakeDialog() : stub()),
  querySelector: () => stub(), querySelectorAll: () => [],
};
const posted = [];
globalThis.fetch = async (path, options) => {
  if (options && options.method === "POST") posted.push({ path, body: JSON.parse(options.body) });
  return { status: 200, statusText: "OK", json: async () => ({}) };
};

const { renderChrome } = await import("../../ui/js/shell.js");
const { app } = await import("../../ui/js/state.js");

test("the chosen reviewer's name is what is posted, with no note asked for", async () => {
  app.reviewId = "r";
  app.overview = {
    review_id: "r", title: "A review", workflow_version: 1, counts: { unique_records: 0 },
    pending_actions: [], status: "running", status_label: "Running", capabilities: { orchestrator: true },
    reviewers: ["Ada", "Grace"], reviewer: "local-reviewer", reviewer_chosen: false,
  };
  try { renderChrome(); } catch { /* the workflow strip needs more page than this; the picker is already open */ }
  const dialog = dialogs.at(-1);
  assert.ok(dialog && dialog.opened, "a session with no reviewer chosen is asked who it is");
  assert.doesNotMatch(dialog.innerHTML, /modalInput/, "saying who you are is not a judgment to justify");
  assert.ok(dialog.confirm("Grace"), "an empty note does not hold the dialog open");
  await new Promise((resolve) => setImmediate(resolve));
  const choice = posted.find((p) => p.path.endsWith("/session/reviewer"));
  assert.ok(choice, "the choice is sent to the server");
  assert.deepEqual(choice.body, { name: "Grace" });
});

test("a choice that is a judgment still requires its reason", async () => {
  const { askChoice } = await import("../../ui/js/components/dialog.js");
  const answer = askChoice({ title: "Change the framework", options: ["RoB 2", "ROBINS-I"] });
  const dialog = dialogs.at(-1);
  assert.match(dialog.innerHTML, /modalInput/);
  assert.equal(dialog.confirm("ROBINS-I"), false, "an empty reason is refused");
  dialog.querySelector("#modalInput").value = "non-randomised";
  assert.ok(dialog.confirm("ROBINS-I"));
  assert.deepEqual(await answer, { choice: "ROBINS-I", note: "non-randomised" });
});
