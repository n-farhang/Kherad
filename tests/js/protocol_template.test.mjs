import assert from "node:assert/strict";
import test from "node:test";
import { describeTemplate } from "../../ui/js/components/protocol_template.js";

test("a template is described by what it holds and where it came from", () => {
  const text = describeTemplate({
    protocol: { title: "Sleep", inclusion_criteria: ["a", "b"], exclusion_criteria: ["c"], search_sources: ["pubmed"] },
    source: { review_id: "review-1", exported_at: "2026-09-26T10:00:00+00:00" },
  });
  assert.equal(text, "“Sleep” from review review-1, saved 2026-09-26T10:00:00+00:00: "
    + "2 inclusion and 1 exclusion criteria, 1 database(s).");
});

test("a file that is not a template is still described without throwing", () => {
  assert.match(describeTemplate({}), /untitled/);
  assert.match(describeTemplate(null), /0 inclusion/);
});
