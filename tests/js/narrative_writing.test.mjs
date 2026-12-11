/* Under a paragraph agents were asked to write, the page says whose words it is
 * and keeps every draft and what was found in it one click away.
 *
 * Who wrote it is a symbol and a word, never a colour alone; what a model wrote
 * and what a reviewing model said of it are third-party text and are escaped.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

globalThis.document = { querySelector: () => null, querySelectorAll: () => [], addEventListener: () => {} };
const { narrativeCard, writing } = await import("../../ui/js/components/narrative.js");

const accepted = {
  key: "syntheses.group-1", state: "agents", writer: "w/v3", reviewer: "r/v2", independent_review: true,
  drafts: [{ text: "The effect was <b>robust</b> at 0.76.", found: ["reviewing model, sentence 1: overstated: robust"] },
    { text: "The summary was 0.76.", found: [] }],
};

test("a paragraph the agents wrote says so with a symbol and a word, and shows its drafts", () => {
  const html = writing(accepted);
  assert.match(html, /class="actor actor-agent"><i class="ico ico-agent"[^>]*><\/i>Written by agents/);
  assert.match(html, /The 2 drafts and what was found/);
  assert.match(html, /reviewing model, sentence 1: overstated: robust/);
  assert.match(html, /Nothing found: every check passed/);
  assert.doesNotMatch(html, /<b>robust/, "a model's draft is text, not markup");
  assert.doesNotMatch(html, /not an independent reading/);
});

test("a paragraph left as the software's says why, and the same model reviewing itself is said", () => {
  const html = writing({ ...accepted, state: "code", independent_review: false,
    reason: "after 3 draft(s) the paragraph still failed: typed_number" });
  assert.match(html, /actor-system.*Software&#39;s wording/s);
  assert.match(html, /was not kept: after 3 draft\(s\) the paragraph still failed: typed_number/);
  assert.match(html, /the same model as the writer, so not an independent reading/);
});

test("a paragraph whose facts moved on is the software's, without stale drafts", () => {
  const html = writing({ key: "selection", state: "stale" });
  assert.match(html, /records changed after the agents wrote this paragraph/);
  assert.doesNotMatch(html, /<details/);
});

test("a paragraph agents were never asked to write carries nothing", () => {
  assert.equal(writing({ key: "selection", state: "unwritten" }), "");
  assert.equal(writing(null), "");
  const card = narrativeCard({ note: "n", sections: [{ key: "bias", heading: "Risk of bias", paragraphs: [[{ text: "t" }]] }] });
  assert.doesNotMatch(card, /narrative-writing/);
});

test("the card puts each record under its own paragraph", () => {
  const card = narrativeCard({ note: "n", sections: [{ key: "syntheses", heading: "Results of syntheses",
    paragraphs: [[{ text: "intro" }], [{ text: "agents' text" }]], writing: [null, accepted] }] });
  assert.match(card, /<p>intro<\/p><p>agents&#39; text<\/p><div class="narrative-writing">/);
});
