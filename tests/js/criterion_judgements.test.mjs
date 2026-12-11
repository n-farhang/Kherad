/* An agent that judged the criteria one at a time shows its judgements under
 * its vote: which criterion decided, and which quotes were not found and so
 * were not counted.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

import { agentCard } from "../../ui/js/components/cards.js";

const vote = {
  decision: "exclude", deciding_criterion: "E1", evidence_span: "in mice", verification: { valid: true },
  criterion_judgements: [
    { id: "I1", judgement: "absent", quote: null },
    { id: "E1", judgement: "met", quote: "in mice", grounded: true },
    { id: "I2", judgement: "not_met", quote: "<img src=x>", grounded: false },
  ],
};

test("each judgement is listed and the deciding criterion is marked", () => {
  const html = agentCard(vote, 0);
  assert.match(html, /Judged per criterion \(3\)/);
  assert.match(html, /<b>E1<\/b> ✓ met <i>\(decides\)<\/i>/);
  assert.match(html, /<b>I1<\/b> – not mentioned/);
});

test("a quote not found in the source is struck through, and escaped", () => {
  const html = agentCard(vote, 0);
  assert.match(html, /<s>“&lt;img src=x&gt;”<\/s> not found/);
  assert.doesNotMatch(html, /<img/);
});

test("a holistic vote shows no per-criterion list", () => {
  assert.doesNotMatch(agentCard({ decision: "include", evidence_span: "adults" }, 0), /Judged per criterion/);
});

test("an exclusion on a core concept never mentioned says the search confirmed it, and a refuted claim says why", () => {
  const html = agentCard({
    decision: "exclude", deciding_criterion: "I2", absence_exclusion: true, verification: { valid: true },
    criterion_judgements: [
      { id: "I1", judgement: "absent", absence_confirmed: false, terms_found: ["adult"] },
      { id: "I2", judgement: "absent", absence_confirmed: true, terms_found: [] },
    ],
  }, 0);
  assert.match(html, /Nothing to quote: the abstract never mentions I2/);
  assert.match(html, /absence confirmed by searching the source/);
  assert.match(html, /the record uses “adult”: not counted/);
  assert.doesNotMatch(html, /No evidence quoted/);
});

test("the analysis written before each judgement is shown under it, escaped", () => {
  const html = agentCard({ decision: "include", verification: { valid: true }, evidence_span: "wrist accelerometer",
    criterion_judgements: [{ id: "I2", judgement: "met", quote: "wrist accelerometer", grounded: true,
      analysis: "<b>wrist accelerometer</b>: a wearable accelerometer, subtype of I2" }] }, 0);
  assert.match(html, /<small class="muted">&lt;b&gt;wrist accelerometer&lt;\/b&gt;: a wearable accelerometer, subtype of I2<\/small>/);
});
