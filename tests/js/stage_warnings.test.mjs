/* A stage's warnings are counted as warnings, not as items "to verify".
 *
 * The review summary used to badge a stage "1 to verify" for a warning such as
 * a failed source or an unconfirmed search, which reads as a queue of records
 * to check. What waits on the reviewer is counted separately.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { querySelector: () => null, querySelectorAll: () => [], addEventListener: () => {} };

const { summaryStack, warningsPanel } = await import("../../ui/js/pages/overview.js");
const { app } = await import("../../ui/js/state.js");

function overview(searchWarnings, reviewWarnings = []) {
  return {
    review_id: "r1", active_stage: "search", criteria_approved: true, pending_actions: [],
    warnings: reviewWarnings,
    stages: [
      { key: "planning", label: "Planning", status: "completed", metrics: {}, warnings: [] },
      { key: "search", label: "Search", status: "completed_with_warnings", metrics: { unique_records: 12 }, warnings: searchWarnings },
    ],
  };
}

test("a stage with one warning says so, in the singular, and lists it on hover", () => {
  app.overview = overview(["Records were imported but the search strategy has not been confirmed as complete."]);
  const html = summaryStack();
  assert.doesNotMatch(html, /to verify/);
  assert.match(html, /1 warning</);
  assert.match(html, /title="Records were imported/);
});

test("several warnings are plural, and a stage without any has no badge", () => {
  app.overview = overview(["a", "b"]);
  const html = summaryStack();
  assert.match(html, /2 warnings</);
  assert.equal((html.match(/summary-warn/g) || []).length, 1, "only the stage that has warnings is badged");
});

test("the review's warning panel is headed Warnings and counts them", () => {
  app.overview = overview([], [{ label: "Search", message: "one source failed" }]);
  const html = warningsPanel();
  assert.match(html, /<h2>Warnings<\/h2>/);
  assert.doesNotMatch(html, /to verify/);
  assert.match(html, /1 warning/);
  assert.match(html, /one source failed/);
});
