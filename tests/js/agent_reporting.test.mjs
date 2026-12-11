import assert from "node:assert/strict";
import test from "node:test";
import { viewPrisma } from "../../ui/js/pages/prisma.js";
import { app } from "../../ui/js/state.js";

test("reporting notes are visible as provisional prose and escape model text and references", () => {
  const previous = app.prisma;
  app.prisma = {
    counts: {}, reconciliation_errors: [], search: { sources: [] },
    report: { automation: [], missing_fields: [],
      agent_draft: { text: "<script>bad()</script>", references: ["counts", "<img onerror=bad()>"] } },
  };
  try {
    const html = viewPrisma();
    assert.match(html, /Draft note for review/);
    assert.match(html, /&lt;script&gt;bad\(\)&lt;\/script&gt;/);
    assert.doesNotMatch(html, /<script>|<img onerror/);
    assert.match(html, /&lt;img onerror=bad\(\)&gt;/);
  } finally {
    app.prisma = previous;
  }
});
