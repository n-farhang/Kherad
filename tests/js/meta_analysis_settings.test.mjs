/* The meta-analysis settings on the synthesis page: off until the reviewer
 * turns pooling on, saved into the strategy without losing the rest of it, and
 * a notice when the synthesis ran with something else.
 *
 * Run with: node --test tests/js/*.test.mjs
 */
import assert from "node:assert/strict";
import test from "node:test";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { querySelector: () => null, querySelectorAll: () => [] };

const { metaAnalysisCard, poolingSummary, mergedStrategy, changedSinceRun } =
  await import("../../ui/js/components/meta_analysis_settings.js");
const { app } = await import("../../ui/js/state.js");

const withStrategy = (strategy) => { app.overview = { config: { synthesis_strategy: strategy } }; app.phases = null; };

test("with nothing saved, pooling is off and its options cannot be changed", () => {
  withStrategy({});
  const html = metaAnalysisCard({});
  assert.match(html, /not allowed: every group is described, not pooled/);
  assert.match(html, /<input type="checkbox" name="maAllow"\s*>/, "the switch is off");
  assert.match(html, /<fieldset id="maOptions" disabled>/);
  assert.match(html, /They apply when the synthesis phase runs\./, "no synthesis has run yet");
  assert.doesNotMatch(html, /maSaveRerun/, "nothing to re-run");
});

test("saved settings are shown in words, with the method", () => {
  assert.match(poolingSummary({ allow_meta_analysis: true, min_studies: 3 }),
    /allowed, at least 3 independent studies per group.*random effects, REML, Hartung-Knapp-Sidik-Jonkman interval.*described, not pooled/s);
  assert.match(poolingSummary({ allow_meta_analysis: true, random_effects: false, pool_prevalence_dependent: true }),
    /fixed effect.*Accuracy, PPV, NPV, F1, AUPRC<\/dt><dd>pooled/s);
});

test("a save keeps the outcome selection and everything else in the strategy", () => {
  const saved = { outcome_selection: "reviewer", outcomes: [{ name: "depression" }], subgroups: ["population"] };
  const merged = mergedStrategy(saved, { allow_meta_analysis: true, min_studies: 2 });
  assert.deepEqual(merged, { ...saved, allow_meta_analysis: true, min_studies: 2 });
});

test("the page says when the synthesis ran with other settings", () => {
  const ran = { authorised: false, min_studies: 2, pool_prevalence_dependent: false, random_effects: true, tau2_estimator: "REML", hksj: true };
  assert.equal(changedSinceRun(ran, {}), false, "the defaults are what it ran with");
  assert.equal(changedSinceRun(ran, { allow_meta_analysis: true }), true);
  assert.equal(changedSinceRun(null, { allow_meta_analysis: true }), false, "it has not run");
  withStrategy({ allow_meta_analysis: true });
  assert.match(metaAnalysisCard({ pooling_settings: ran }), /changed since the synthesis ran\. Re-run the synthesis to apply them\./);
});

test("subgroups default to population, never the time point, and the review's data items can be chosen", () => {
  app.overview = { config: { synthesis_strategy: { allow_meta_analysis: true }, extraction_schema: { fields: ["sample_size", "setting", "time_horizon"] } } };
  const html = metaAnalysisCard({});
  for (const d of ["population", "sample_size", "setting"]) assert.match(html, new RegExp(`name="maSubgroup"\\s*value="${d}"`));
  assert.doesNotMatch(html, /name="maSubgroup"\s*value="time_horizon"/, "every group is keyed by its time point");
  assert.match(html, /value="population" checked/);
  assert.doesNotMatch(html, /value="setting" checked/);
  assert.match(poolingSummary({ allow_meta_analysis: true, subgroups: [] }), /Subgroup analyses<\/dt><dd>none/);
  const ran = { authorised: true, min_studies: 2, pool_prevalence_dependent: false, random_effects: true, tau2_estimator: "REML",
                hksj: true, subgroups: ["population"] };
  assert.equal(changedSinceRun(ran, { allow_meta_analysis: true }), false);
  assert.equal(changedSinceRun(ran, { allow_meta_analysis: true, subgroups: ["setting"] }), true);
});

test("a review's own metrics are shown one per line and read back with what the box does not show", async () => {
  const { metricsText, metricsOf } = await import("../../ui/js/components/meta_analysis_settings.js");
  const saved = [{ name: "Peak efficiency", unit: "%", aliases: ["efficiency", "peak eff."], higher_is_better: true },
                 { name: "Latency", unit: "ms" }, { name: "Speedup" }];
  const text = metricsText(saved);
  assert.equal(text, "Peak efficiency | % | efficiency; peak eff.\nLatency | ms\nSpeedup");
  assert.deepEqual(metricsOf(text, saved), saved, "the direction saved earlier is kept");
  assert.deepEqual(metricsOf("  \nThroughput | req/s |  \n", saved), [{ name: "Throughput", unit: "req/s" }]);
  withStrategy({ metrics: saved });
  assert.match(metaAnalysisCard({}), /id="maMetrics"[^>]*>Peak efficiency \| % \| efficiency; peak eff\.\nLatency \| ms\nSpeedup<\/textarea>/);
});
