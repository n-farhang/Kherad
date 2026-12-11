/* The synthesis page: the summary in view, four tabs with their counts, and
 * each part of the synthesis in the tab a reader looks for it.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

let stored = null;
globalThis.localStorage = { getItem: () => stored, setItem: (_k, v) => { stored = v; } };
globalThis.document = { querySelector: () => null, querySelectorAll: () => [] };

const { stageSynthesis } = await import("../../ui/js/pages/synthesis.js");
const { partitionGroups } = await import("../../ui/js/components/synthesis_view.js");
const { app } = await import("../../ui/js/state.js");

const row = (label, value) => ({ study_id: label, label, value, interval: [value - 0.05, value + 0.05], weight: 50 });
const groups = [
  { group_id: "g1", status: "pooled", studies: 2, reports: 2, metric_label: "AUROC", dimensions: { outcome: "depression", metric: "auroc" },
    pooling_scale: "logit", null: 0.5, rows: [row("Rykov et al., 2021", 0.8), row("Price et al., 2024", 0.7)],
    pooled: { k: 2, estimate_natural: 0.75, ci_natural: [0.6, 0.85], i2_percent: 40, i2_reading: "moderate", method: "random_effects" } },
  { group_id: "g2", status: "described", studies: 1, reports: 1, metric_label: "Accuracy", dimensions: { outcome: "diabetes", metric: "accuracy" },
    rows: [row("Site et al.", 0.98)], descriptive: { median: 0.98, min: 0.98, max: 0.98 } },
  { group_id: "g3", status: "narrative", reports: 3, dimensions: { outcome: "cancer incidence", metric: null } },
];

const pair = (label, analysis, sensitivity, specificity) => ({ study_id: label, label, analysis, sensitivity, specificity });
const sections = [
  { outcome: "depression", definition: "detection of depression", studies: 2, plotted: [groups[0]], narrative: 0,
    pairs: [pair("Rykov et al., 2021", "LSTM", 0.84, 0.26), pair("Price et al., 2024", "RF", 0.39, 0.74)], pairs_total: 2,
    duplicate_pairs: 1, unpaired: { specificity: 1 },
    tabulated: [{ metric: "accuracy", metric_label: "Accuracy", studies: 2, descriptive: { median: 0.8, min: 0.7, max: 0.9 },
                  reason: "Accuracy depends on the prevalence in each sample" }] },
  { outcome: "diabetes", studies: 1, plotted: [], pairs: [], narrative: 0,
    tabulated: [{ metric: "accuracy", metric_label: "Accuracy", studies: 1, descriptive: { median: 0.98, min: 0.98, max: 0.98 } }] },
  { outcome: "cancer incidence", studies: 0, plotted: [], pairs: [], tabulated: [], narrative: 3 },
];

function page(tab) {
  stored = tab;
  app.overview = { review_id: "r1", warnings: [], stages: [{ key: "synthesis", status: "completed", warnings: [],
    metrics: { method: "meta-analysis", groups: 3, comparable_groups: 1, pooled: 4, validation_issues: 0, group_detail: groups,
      outcome_sections: sections,
      measures: [], measures_total: 0, decision_rationale: "the pooling rule", harmonisation: { method: "lexical", merged: {} } } }] };
  app.synthesisTables = { review_id: "r1", studies: 5, tables: [{ key: "studies", title: "Study characteristics", description: "",
    columns: [{ key: "study", label: "Study" }], rows: [] }] };
  return stageSynthesis();
}

test("the groups split into plotted, single-study and narrative", () => {
  const { plotted, single, narrative } = partitionGroups(groups);
  assert.deepEqual([plotted, single, narrative].map((x) => x.map((g) => g.group_id)), [["g1"], ["g2"], ["g3"]]);
});

test("six tabs, each with its count, and the summary outside them", () => {
  const html = page(null);
  assert.deepEqual([...html.matchAll(/data-syn-tab="(\w+)"/g)].map((m) => m[1]),
    ["results", "single", "additional", "narrative", "tables", "method"]);
  assert.match(html, /Results by outcome<span class="tab-n">3<\/span>/);
  assert.match(html, /Single-study &amp; narrative<span class="tab-n">2<\/span>/);
  assert.match(html, /Comparison tables<span class="tab-n">1<\/span>/);
  assert.ok(html.indexOf("Outcome × metric groups") < html.indexOf('role="tablist"'), "the tiles are above the tabs");
});

test("each part is in its own tab, and only the open one is shown", () => {
  const html = page("method");
  const panel = (key) => html.slice(html.indexOf(`data-syn-panel="${key}"`), html.indexOf("</section>", html.indexOf(`data-syn-panel="${key}"`)));
  assert.match(panel("results"), /class="forest"/);
  assert.match(panel("single"), /Site et al\./);
  assert.match(panel("single"), /cancer incidence/);
  assert.match(panel("tables"), /Study characteristics/);
  assert.match(panel("method"), /the pooling rule/);
  assert.match(html, /data-syn-panel="method" role="tabpanel" >/);
  assert.match(html, /data-syn-panel="results" role="tabpanel" hidden>/);
});

test("with nothing remembered it opens on the results, and an unknown tab is ignored", () => {
  assert.match(page(null), /data-syn-panel="results" role="tabpanel" >/);
  assert.match(page("gone"), /data-syn-panel="results" role="tabpanel" >/);
});

test("what the synthesis is about: declared outcomes with what was found, and a gap said as a gap", () => {
  stored = null;
  app.overview = { review_id: "r1", warnings: [], config: { synthesis_strategy: { outcomes: [
      { name: "depression", definition: "detection of depression", aliases: ["MDD"] }, { name: "schizophrenia" }] } },
    stages: [{ key: "synthesis", status: "completed", warnings: [], metrics: { groups: 1, group_detail: groups.slice(0, 1),
      measures: [], declared_outcomes: [{ name: "depression", definition: "detection of depression", studies: 5, groups: 3 },
        { name: "schizophrenia", definition: "", studies: 0, groups: 0 }],
      additional_findings: [{ report_id: "x", study_id: "x", label: "<b>Doe</b> et al.", outcome: "biological sex",
        metric_label: "AUROC", value: 0.91, reason: "its outcome (biological sex) is not one of the declared synthesis outcomes" }] } }] };
  const html = stageSynthesis();
  assert.match(html, /<b>depression<\/b>[\s\S]*5 studies, 3 result groups/);
  assert.match(html, /<b>schizophrenia<\/b>[\s\S]*no included study reported it/);
  assert.match(html, /value="MDD"/);                                   // the editor holds what is saved
  assert.match(html, /Additional findings<span class="tab-n">1<\/span>/);
  assert.match(html, /&lt;b&gt;Doe&lt;\/b&gt; et al\./);             // a paper's text is escaped
  assert.match(html, /not one of the declared synthesis outcomes/);
});

test("by default the agent chooses; with no synthesis yet the choice is offered and the editor stays folded", () => {
  stored = null;
  app.overview = { review_id: "r1", warnings: [], config: { synthesis_strategy: {} },
    stages: [{ key: "synthesis", status: "completed", warnings: [], metrics: { groups: 1, group_detail: groups.slice(0, 1), measures: [] } }] };
  const html = stageSynthesis();
  assert.match(html, /name="outcomeMode" value="agent" checked/);
  assert.match(html, /The agent chooses<\/b> <small class="muted">\(default\)<\/small>/);
  assert.match(html, /<div id="outcomeEditor" hidden>/);
});

test("the agent's choice is shown with its model, each outcome's reason, and what it set aside", () => {
  stored = null;
  app.overview = { review_id: "r1", warnings: [], config: { synthesis_strategy: {} },
    stages: [{ key: "synthesis", status: "completed", warnings: [], metrics: { groups: 1, group_detail: groups.slice(0, 1), measures: [],
      declared_outcomes: [{ name: "depression", definition: "detection of depression", studies: 5, groups: 3 }],
      outcome_selection: { by: "agent", model_version: "muse/v/outcome-selection-v1",
        outcomes: [{ name: "depression", definition: "detection of depression", aliases: ["MDD"], rationale: "the question asks about detection" }],
        set_aside: [{ label: "biological sex", reason: "a covariate the question does not ask about" }] } } }] };
  const html = stageSynthesis();
  assert.match(html, /Chosen by the agent \(<code>muse\/v\/outcome-selection-v1<\/code>\)/);
  assert.match(html, /Why: the question asks about detection/);
  assert.match(html, /What the agent set aside \(1\)[\s\S]*“biological sex” <span class="muted">— a covariate/);
  assert.match(html, /value="depression"/);          // declaring would start from the agent's choice
});

test("an outcome's sensitivity and specificity are drawn as pairs, and what would mislead is tabulated", () => {
  const html = page("results");
  const results = html.slice(html.indexOf('data-syn-panel="results"'), html.indexOf("</section>", html.indexOf('data-outcome="cancer incidence"')));
  assert.match(results, /data-figure="depression-sensitivity-specificity"/);
  assert.match(results, /data-figure="depression-roc-space"/);
  assert.match(results, /data-figure="depression-auroc"/);                 // the discrimination group, plotted
  assert.match(results, /Rykov et al\., 2021 · LSTM/);
  assert.match(results, /1 pair\(s\) reported twice/);
  assert.match(results, /Reported without their other half: 1 specificity/);
  assert.match(results, /Other results for depression[\s\S]*Accuracy[\s\S]*depends on the prevalence/);
  assert.match(results, /one study: nothing to compare it with/);            // diabetes' single accuracy
  assert.match(results, /3 studies reported this outcome without a number/);
  assert.doesNotMatch(results.slice(results.indexOf('data-outcome="diabetes"')), /<svg/);   // a table, not a figure
});

test("the results narrative is a tab of the synthesis, with its copy buttons", () => {
  app.synthesisNarrative = { note: "Written from the review's records.", markdown: "# Results", text: "Results",
    sections: [{ heading: "Study selection", paragraphs: [[{ text: "Searches found " }, { text: "Rykov et al.", href: "https://doi.org/10.1/x" }]] }],
    references: [{ n: 1, label: "Rykov et al., 2021", title: "Actigraphy and depression", url: "https://doi.org/10.1/x" }] };
  const html = page("narrative");
  const panel = html.slice(html.indexOf('data-syn-panel="narrative"'), html.indexOf("</section>", html.indexOf('data-syn-panel="narrative"')));
  assert.match(html, /data-syn-panel="narrative" role="tabpanel" >/);
  assert.match(panel, /Results — narrative draft/);
  assert.match(panel, /data-narrative-copy="markdown"/);
  assert.match(panel, /<h3>Study selection<\/h3>/);
  app.synthesisNarrative = null;
  assert.match(page("narrative"), /The narrative is written from the review's records once there are results to report/);
});

test("a pooled group lists its sensitivity analyses, the assumed standard errors among them", async () => {
  const { groupCards } = await import("../../ui/js/components/synthesis_view.js");
  const g = { ...groups[0], sensitivity: {
    leave_one_out: [{ omitted: "Rykov et al., 2021", estimate_natural: 0.7 }, { omitted: "Price et al., 2024", estimate_natural: 0.79 }],
    excluding_high_risk_of_bias: { probast: { k: 1, note: "fewer than two studies remain" } },
    excluding_assumed_standard_errors: { k: 2, estimate_natural: 0.74, ci_natural: [0.6, 0.84] } } };
  const html = groupCards([g]);
  assert.match(html, /<b>Sensitivity analyses<\/b>/);
  assert.match(html, /Leaving out each study in turn: 0\.7 to 0\.79; leaving out Rykov et al\., 2021 moves it most/);
  assert.match(html, /Excluding studies at high risk of bias under [^:]+: fewer than two studies remain/);
  assert.match(html, /Excluding estimates whose standard error rests on an assumption: 0\.74 \(95% CI/);
});
