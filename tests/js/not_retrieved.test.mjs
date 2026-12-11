import assert from "node:assert/strict";
import test from "node:test";
import { decisionChain, decisionForm, decisionOf, eligibilityDecisions } from "../../ui/js/pages/screening.js";
import { app } from "../../ui/js/state.js";

const unreadItem = (human) => ({
  record_id: "r1", record: { title: "A paper nobody read" },
  review: { full_text_available: false, human_final_decision: human || null, automated_consensus: {} },
  decision_of_record: human ? { ...human, decision: "not_retrieved", recorded_as: human.decision } : null,
  retrieval: { available: false },
});
const queue = { phase: "eligibility", actions: [{ kind: "evidence_decision", target_id: "r1" }], exclusion_reasons: ["other"], criteria: {} };

test("an unread report's form offers only 'not retrieved'", () => {
  const html = decisionForm("r1", true, ["other"], { unread: true });
  assert.match(html, /value="not_retrieved" checked/);
  assert.doesNotMatch(html, /value="include"|value="exclude"|value="uncertain"/);
});

test("the decision panel of an unread report renders and never offers include or exclude", () => {
  const previous = app.overview;
  app.overview = { status: "running", exclusion_reasons: [] };
  try {
    const pending = decisionChain(unreadItem(null), queue);
    assert.match(pending, /value="not_retrieved"/);
    assert.doesNotMatch(pending, /name="decision" value="(include|exclude)"/);
    const stored = decisionChain(unreadItem({ decision: "exclude", reviewer: "me", standardized_reason: "full_text_unavailable" }), queue);
    assert.match(stored, /not_retrieved/);
    assert.match(stored, /recorded as exclude/);
    assert.doesNotMatch(stored, /Revise this decision/);
  } finally {
    app.overview = previous;
  }
});

test("lists read the server's decision of record, not the raw field", () => {
  assert.equal(decisionOf(unreadItem({ decision: "exclude", reviewer: "me" })).decision, "not_retrieved");
  // No fallback: an item the server sent without a decision of record is undecided,
  // whatever the raw fields say.
  assert.equal(decisionOf({ review: { human_final_decision: { decision: "include" } } }), null);
  assert.equal(decisionOf({ review: { automated_final_decision: { decision: "exclude" } }, decision_of_record: null }), null);
});

test("the eligibility table shows the server's counts and counts nothing itself", () => {
  const items = [
    { record_id: "a", record: {}, review: {}, decision_of_record: { decision: "include" }, decided_by: "human" },
    { record_id: "b", record: {}, review: { automated_final_decision: { decision: "exclude" } }, decision_of_record: null },
  ];
  // Deliberately not what the items would count to: the page must print what it was sent.
  const html = eligibilityDecisions(items, { include: 7, exclude: 3, not_retrieved: 2, awaiting: 5 });
  assert.match(html, /7 included · 3 excluded · 2 not retrieved · 5 awaiting/);
  assert.match(html, /by you/);
  // Without counts it says it does not know rather than working them out.
  assert.match(eligibilityDecisions(items), /— included · — excluded · — awaiting/);
});
