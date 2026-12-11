/* The protocol & criteria page: a header always in view, one tab per decision,
 * and every field the save handlers read still on the page, whichever tab is
 * open.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

let stored = null;
globalThis.localStorage = { getItem: () => stored, setItem: (_k, v) => { stored = v; } };
globalThis.document = { querySelector: () => null, querySelectorAll: () => [] };

const { stageProtocol } = await import("../../ui/js/pages/protocol.js");
const { app } = await import("../../ui/js/state.js");

function overview(locked = false) {
  return {
    review_id: "r1", criteria_approved: locked, workflow_version: 2, status: "running", reviewer: "Ada",
    capabilities: { model_version: "m", prompt_version: "p", sources: ["pubmed", "openalex"] },
    exclusion_reasons: ["wrong_population", "other"],
    risk_frameworks: [{ name: "observational", designs: ["cohort"], domains: ["confounding"], summary: "s", citation: "c" }],
    config: {
      title: "Wearables <b>and</b> depression", research_question: "Does actigraphy detect depression?",
      inclusion_criteria: ["1. Adults", "- Wearable accelerometer"], exclusion_criteria: ["Animal studies"],
      search_sources: ["pubmed"], population: "adults", outcomes: ["depression"],
      risk_of_bias_policy: { frameworks: ["observational"] },
      screening_policy: { models: ["a", "b", "c"] },
      extraction_schema: { fields: ["population", "metric"] },
    },
  };
}

test("every field the save handlers read is on the page, whichever tab is open", () => {
  app.overview = overview(); app.sources = null; app.phases = null; stored = "automation";
  const html = stageProtocol();
  for (const id of ["title", "question", "inclusion", "exclusion", "criterionSettings", "robDefault", "robHuman",
    "runSettingsForm", "configForm", "extractionModel", "riskBiasModel", "reviewMode", "reviewers", "deliberation", "titleOnly",
    "glossary", "extractionFormShape", "robNotAssessed", "robChecklistName", "robChecklistDomains"]) {
    assert.match(html, new RegExp(`id="${id}"`), id);
  }
  assert.equal((html.match(/class="model-slot"/g) || []).length, 3);
  assert.equal((html.match(/name="source"/g) || []).length, 2);
});

test("one tab per decision, and only the remembered one is shown", () => {
  app.overview = overview(); stored = "criteria";
  const html = stageProtocol();
  assert.deepEqual([...html.matchAll(/data-proto-tab="(\w+)"/g)].map((m) => m[1]),
    ["question", "criteria", "rules", "prompts", "sources", "rob", "run", "automation"]);
  assert.match(html, /data-proto-panel="criteria" role="tabpanel" >/);
  assert.match(html, /data-proto-panel="question" role="tabpanel" hidden>/);
  stored = "no-such-tab";
  assert.match(stageProtocol(), /data-proto-panel="question" role="tabpanel" >/, "an unknown tab falls back to the first");
});

test("the run settings tab takes the protocol form out of view, not off the page", () => {
  app.overview = overview(); stored = "run";
  const html = stageProtocol();
  assert.match(html, /<form id="configForm" class="proto-form" hidden>/);
  assert.match(html, /data-proto-panel="run" role="tabpanel" >/);
});

test("criteria are numbered I and E, without the numbering the protocol file carried", () => {
  app.overview = overview(); stored = "criteria";
  const html = stageProtocol();
  assert.match(html, /<span class="crit-id">I1<\/span><span>Adults<\/span>/);
  assert.match(html, /<span class="crit-id">I2<\/span><span>Wearable accelerometer<\/span>/);
  assert.match(html, /<span class="crit-id">E1<\/span><span>Animal studies<\/span>/);
});

test("the header summarises the protocol, and says when it is frozen", () => {
  app.overview = overview(true); stored = null;
  const html = stageProtocol();
  assert.match(html, /<b>2<\/b> inclusion criteria/);
  assert.match(html, /Frozen for version 2\. Saving declares\s+version 3/);
  assert.match(html, /Save as version 3/);
  assert.doesNotMatch(html, /Wearables <b>and<\/b>/, "the title is escaped");
  assert.match(html, /<dt>Population<\/dt><dd>adults<\/dd>/, "PICO fields are shown where the protocol has them");
});

test("the glossary is shown with the criteria, its markup escaped, and says it freezes with them", () => {
  app.overview = overview(); app.overview.config.glossary = ["PA: physical activity", "<script>x</script>: not code"];
  app.sources = null; app.phases = null; stored = "criteria";
  const html = stageProtocol();
  assert.match(html, /<textarea id="glossary"[^>]*>PA: physical activity\n&lt;script&gt;x&lt;\/script&gt;: not code<\/textarea>/);
  assert.match(html, /freezes with the criteria/);
});
