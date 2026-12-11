import assert from "node:assert/strict";
import test from "node:test";
import { citationCard, citationImported, citationPreview } from "../../ui/js/components/search.js";

const preview = {
  preview_id: "p1", retrieved: 12, new: 1, already_in_review: 1, failed_seeds: ["<img onerror=bad()>"],
  dropped: { "type: book": 3, "outside the date limits": 2 },
  per_seed: [{ seed: "s", direction: "backward", capped: false }],
  candidates: [
    { key: "10.9/a", title: "<script>x()</script>", date: "2020-01-01", journal: "J", type: "article",
      found_by: [{ seed: "s", direction: "backward" }], in_review: false, abstract: "An abstract" },
    { key: "10.9/b", title: "Known", found_by: [{ seed: "s", direction: "forward" }], in_review: true },
  ],
};

test("the card opens with reference lists only and the search's dates", () => {
  const html = citationCard({ from: "2019-01-01" });
  assert.match(html, /value="backward" checked/);
  assert.doesNotMatch(html, /value="forward" checked/);
  assert.match(html, /value="article" checked/);
  assert.match(html, /id="citeFrom" value="2019-01-01"/);
});

test("a preview names what was left out and why, and escapes what OpenAlex returned", () => {
  const html = citationPreview(preview);
  assert.match(html, /left out: 3 type: book, 2 outside the date limits/);
  assert.match(html, /1 new candidate/);
  assert.match(html, /&lt;script&gt;x\(\)&lt;\/script&gt;/);
  assert.match(html, /&lt;img onerror=bad\(\)&gt;/);
  assert.doesNotMatch(html, /<script>|<img onerror/);
  assert.match(html, /value="10.9\/b" checked disabled/);  // already in the review
  assert.match(html, /value="10.9\/a" >/);                  // new ones start unticked
});

test("the import result says what went to screening", () => {
  assert.match(citationImported({ new_records: 2, set_aside: 5, screening_reopened: true }),
    /2 new record\(s\)<\/b> sent to screening;\s+5 set aside/);
});
