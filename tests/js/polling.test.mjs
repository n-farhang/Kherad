/* The two rules a background poll can break, stated.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

import { apiFailure, holdRender, pollDelay } from "../../ui/js/polling.js";

const element = (tagName) => ({ tagName });
const main = { contains: () => true };

test("typing in the panel holds the rebuild", () => {
  for (const tag of ["INPUT", "TEXTAREA", "SELECT"]) {
    assert.equal(holdRender({ activeElement: element(tag), main }), true, tag);
  }
});

test("focus outside the panel does not hold it", () => {
  const elsewhere = { contains: () => false };
  assert.equal(holdRender({ activeElement: element("INPUT"), main: elsewhere }), false);
  assert.equal(holdRender({ activeElement: element("BUTTON"), main }), false);
});

test("a chosen file holds the rebuild even with nothing focused", () => {
  // Focus returns from the file dialog to wherever the browser feels like, so
  // the file itself is the signal. Re-rendering would throw it away.
  const withFile = [{ files: { length: 1 } }];
  assert.equal(holdRender({ activeElement: null, main, fileInputs: withFile }), true);
  assert.equal(holdRender({ activeElement: null, main, fileInputs: [{ files: { length: 0 } }] }), false);
});

test("a form that says it is dirty holds the rebuild", () => {
  assert.equal(holdRender({ activeElement: null, main, dirty: true }), true);
});

test("nothing in progress does not hold it", () => {
  assert.equal(holdRender({ activeElement: null, main: null }), false);
  assert.equal(holdRender({}), false);
});

test("polling is fast while something is happening and slow while nothing is", () => {
  assert.equal(pollDelay({ agent_running: true }), 3000);
  assert.equal(pollDelay({ status: "running" }), 3000);
  assert.equal(pollDelay({ status: "awaiting_human" }), 15000);
  assert.equal(pollDelay(null), 15000);
  // A `kherad live` beside the server: fast while it works, slow while it too waits on the person.
  assert.equal(pollDelay({ status: "awaiting_human", supervisor: { working: true } }), 3000);
  assert.equal(pollDelay({ status: "awaiting_human", supervisor: { working: false } }), 15000);
});

test("a 401 is its own answer, not a failed panel", () => {
  const failure = apiFailure(401, null, "Unauthorized");
  assert.equal(failure.signedOut, true);
  assert.match(failure.message, /session has ended/);
});

test("an error carries the server's own message when there is one", () => {
  assert.equal(apiFailure(400, { error: "phase is not ready" }, "Bad Request").message, "phase is not ready");
  assert.equal(apiFailure(500, null, "Server Error").message, "500 Server Error");
  assert.equal(apiFailure(200, {}, "OK"), null);
});
