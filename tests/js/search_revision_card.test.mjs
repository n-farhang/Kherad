import assert from "node:assert/strict";
import test from "node:test";
import { gateCard } from "../../ui/js/components/cards.js";

test("a search revision card shows the agent's probes, escaped", () => {
  const html = gateCard({
    kind: "search_revision", source: "pubmed", proposed_query: "a AND b", previous_query: "a AND c",
    probe: { total_available: 40 },
    agent_probes: [
      { query: "a AND c", total_available: 25, sample_titles: ["<img onerror=bad()>"], validation: [] },
      { query: "a", total_available: null, sample_titles: [], validation: ["fewer concept blocks"] },
    ],
  });
  assert.match(html, /tested 2 queries/);
  assert.match(html, /not sent: fewer concept blocks/);
  assert.match(html, /&lt;img onerror=bad\(\)&gt;/);
  assert.doesNotMatch(html, /<img onerror/);
});

test("a strategist's revision card has no comparison", () => {
  assert.doesNotMatch(gateCard({ kind: "search_revision", source: "pubmed", probe: {} }), /tested \d+ quer/);
});
