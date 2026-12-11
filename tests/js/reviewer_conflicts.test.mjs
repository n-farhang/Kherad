/* Two screening-page faults found by driving the page against a live review.
 *
 * "Resolve" on a reviewer conflict sent the page to the to-do tab, which
 * leaves conflicts out, so the form that opened was for the next unvoted
 * record, not the one picked. And a blind reference set, whose records no
 * agent assessed, listed every one of them as an agent conflict.
 */
import assert from "node:assert/strict";
import test from "node:test";

const links = [];
globalThis.document = {
  querySelector: () => null,
  querySelectorAll: (sel) => (sel === "[data-pick]" ? links : []),
};

const { bindScreening, isConflict } = await import("../../ui/js/pages/screening.js");
const { app } = await import("../../ui/js/state.js");
const { hooks } = await import("../../ui/js/runtime.js");

test("Resolve on a reviewer conflict stays on the conflicts tab, on that record", () => {
  hooks.renderView = () => {};
  const link = { dataset: { pick: "doi-1" }, onclick: null };
  links.splice(0, links.length, link);
  app.tab = "rconflict";
  bindScreening();
  link.onclick({ preventDefault() {} });
  assert.equal(app.pick, "doi-1");
  assert.equal(app.tab, "rconflict", "the to-do tab would open the next unvoted record instead");
  app.tab = "decided";
  bindScreening();
  link.onclick({ preventDefault() {} });
  assert.equal(app.tab, "todo", "a pick from anywhere else still goes to the to-do tab");
});

test("records no agent assessed are not agent conflicts", () => {
  const blind = { review: { automated_consensus: { recommendation: "no consensus", agreement: null } } };
  assert.equal(isConflict(blind), false);
  const split = { review: { agent_decision_a: { decision: "include" }, agent_decision_b: { decision: "exclude" },
                            automated_consensus: { recommendation: "no consensus", agreement: "2/3 include" } } };
  assert.equal(isConflict(split), true);
  const agreed = { review: { agent_decision_a: { decision: "include" },
                             automated_consensus: { recommendation: "include", agreement: "3/3 include" } } };
  assert.equal(isConflict(agreed), false);
});
