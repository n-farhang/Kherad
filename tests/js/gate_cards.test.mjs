import assert from "node:assert/strict";
import test from "node:test";
import { GATE, gateCard } from "../../ui/js/components/cards.js";

/* Each checkpoint's card shows what that checkpoint is about. The page branches
   on the gate's name, the string the server stores; a misspelt name there is a
   card with no body and nothing to say why. */

const card = (gate, details = {}, extra = {}) =>
  gateCard({ gate, kind: "approval", title: "t", summary: { details }, ...extra });

test("each completion gate shows its own summary", () => {
  assert.match(card(GATE.APPROVE_CRITERIA, { research_question: "Does it work?" }), /Research question.*Does it work\?/s);
  assert.match(card(GATE.SEARCH_COMPLETE, { sources: ["pubmed"] }), /Sources searched.*pubmed/s);
  assert.match(card(GATE.SEARCH_SUFFICIENCY_ESCALATION, { sources: ["scopus"] }), /Sources searched.*scopus/s);
  assert.match(card(GATE.SCREENING_COMPLETE, { records: 12 }), /Records<\/dt><dd>12/);
  assert.match(card(GATE.FULLTEXT_EXTRACTION_COMPLETE, { eligible_reports: 4 }), /Eligible reports<\/dt><dd>4/);
  assert.match(card(GATE.RISK_OF_BIAS_COMPLETE, { assessed: 3, eligible_reports: 4 }), /Assessed<\/dt><dd>3 \/ 4/);
  assert.match(card(GATE.SYNTHESIS_COMPLETE, { groups: 2 }), /Groups<\/dt><dd>2/);
  assert.match(card(GATE.REPORT_COMPLETE, {}), /PRISMA counts/);
  assert.match(card(GATE.COMPLETE_REVIEW, {}), /All phases are approved/);
});

test("a planner escalation shows the model's concern", () => {
  const html = gateCard({ gate: GATE.PLANNER_ESCALATION, kind: "planner_escalation", title: "t", summary: {},
                          concern: "<b>too few</b>", deferred_action: "screen_title_abstract" });
  assert.match(html, /stopped before\s*<code>screen_title_abstract<\/code>/);
  assert.match(html, /&lt;b&gt;too few&lt;\/b&gt;/);
});

test("the form carries the gate it answers", () => {
  assert.match(card(GATE.COMPLETE_REVIEW), /data-gate="complete_review"/);
});

test("the names are the server's and cannot be reassigned", () => {
  assert.equal(GATE.COMPLETE_REVIEW, "complete_review");
  assert.ok(Object.isFrozen(GATE));
});
