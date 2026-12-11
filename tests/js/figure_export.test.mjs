/* Figures and the synthesis report, saved: files that stand on their own.
 *
 * A figure on the page takes its colours from the theme's variables; a file
 * has none, so an exported figure must carry its own styles, and the report
 * must carry its figures. Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

globalThis.document = { querySelector: () => null, querySelectorAll: () => [] };
const { exportableSvg, figureFileName: fileName, reviewReport } = await import("../../ui/js/components/figure_export.js");
const { pairedPlot, rocPlot } = await import("../../ui/js/components/synthesis_view.js");

const pairs = [{ study_id: "a", label: "Rykov et al., 2021", analysis: "LSTM", sensitivity: 0.84, specificity: 0.26 }];

test("an exported figure is a standalone SVG: namespace, size, its own styles and a white ground", () => {
  const svg = exportableSvg(pairedPlot(pairs, "depression"));
  assert.match(svg, /^<\?xml version="1\.0" encoding="UTF-8"\?>/);
  assert.match(svg, /<svg width="620" height="\d+" xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
  assert.match(svg, /<style>[\s\S]*\.fp-dot \{ fill: #6b0f14;/);
  assert.match(svg, /<rect width="100%" height="100%" fill="#ffffff"\/>/);
  assert.doesNotMatch(svg, /var\(--/);                                   // no theme variable survives into the file
  assert.equal((svg.match(/xmlns="http:\/\/www\.w3\.org\/2000\/svg"/g) || []).length, 1);
});

test("the ROC figure exports too, and a figure's name becomes a safe file name", () => {
  assert.match(exportableSvg(rocPlot(pairs, "depression")), /1 − specificity/);
  assert.equal(fileName("depression-sensitivity-specificity", "svg"), "depression-sensitivity-specificity.svg");
  assert.equal(fileName("../../etc/<passwd> & co", "png"), "etc-passwd-co.png");
  assert.equal(fileName("", "svg"), "figure.svg");
});

test("the report: the question, each declared outcome with its figures and tables, what was set apart, and nothing unescaped", () => {
  const html = reviewReport({
    review: { title: "ML & actigraphy", research_question: "Can <b>wearables</b> detect depression?" },
    metrics: {
      decision_rationale: "The synthesis is about the declared outcomes.",
      declared_outcomes: [{ name: "depression", definition: "detection of depression", studies: 2 },
                          { name: "schizophrenia", definition: "", studies: 0 }],
      outcome_sections: [
        { outcome: "depression", definition: "detection of depression", studies: 2, narrative: 0, pairs, plotted: [],
          tabulated: [{ metric: "accuracy", metric_label: "Accuracy", studies: 2, descriptive: { median: 0.8, min: 0.7, max: 0.9 },
                        reason: "depends on prevalence" }] },
        { outcome: "schizophrenia", definition: "", studies: 0, narrative: 0, pairs: [], plotted: [], tabulated: [] }],
      additional_findings: [{ study_id: "x", label: "Doe et al.", outcome: "biological sex", metric_label: "AUROC", value: 0.91,
                              reason: "its outcome (biological sex) is not one of the declared synthesis outcomes" }] },
    figures: { "depression-sensitivity-specificity": pairedPlot(pairs, "depression"), "depression-roc-space": rocPlot(pairs, "depression") },
    tables: [{ title: "Study characteristics", columns: [{ key: "study", label: "Study" }, { key: "n", label: "Sample size" }],
               rows: [{ values: { study: "Rykov et al., 2021", n: 150 } }, { values: { study: "Price", n: null }, flags: { n: "not_reported" } }] }],
  });
  assert.match(html, /^<!DOCTYPE html>/);
  assert.match(html, /<title>Systematic review report — ML &amp; actigraphy<\/title>/);
  assert.match(html, /Can &lt;b&gt;wearables&lt;\/b&gt; detect depression\?/);
  assert.match(html, /<li><b>depression<\/b> — detection of depression: 2 studies<\/li>/);
  assert.match(html, /<h3>depression<\/h3>[\s\S]*<svg width="620"[\s\S]*<svg width="\d+"/);   // both figures, inline
  assert.doesNotMatch(html.slice(html.indexOf("<body>")), /<\?xml/);                          // no prolog inside the page
  assert.match(html, /<td>Rykov et al\., 2021 · LSTM<\/td><td class="num">0\.84<\/td><td class="num">0\.26<\/td>/);
  assert.match(html, /<h3>schizophrenia<\/h3>[\s\S]*No included study reported this outcome/);
  assert.match(html, /<h2>\d\. Additional findings<\/h2>[\s\S]*not one of the declared synthesis outcomes/);
  assert.match(html, /<h3>Study characteristics<\/h3>[\s\S]*<td>Price<\/td><td>not reported<\/td>/);
});

test("the report carries each table value's quote, coloured as on the page, and the results narrative", () => {
  const html = reviewReport({
    metrics: { outcome_sections: [] },
    tables: [{ title: "Results", columns: [{ key: "study", label: "Study" }, { key: "auroc", label: "AUROC" }],
               rows: [{ values: { study: "Rykov", auroc: 0.81 }, evidence: { auroc: { span: "an AUROC of 0.81", verified: true } } },
                      { values: { study: "Price", auroc: 0.7 }, evidence: { auroc: { span: "AUC 0.70", verified: false } } }] }],
    narrative: { note: "Draft.", sections: [{ heading: "Study selection", paragraphs: [[{ text: "Rykov", href: "https://doi.org/10.1/x" }]] }],
                 references: [{ n: 1, label: "Rykov et al.", title: "T", url: "https://doi.org/10.1/x" }] } });
  assert.match(html, /<td>0\.81<blockquote class="c-cite c-cite-found"><span class="c-cite-text"[^>]*>“an AUROC of 0\.81”/);
  assert.match(html, /c-cite-not_found[\s\S]*✗ not found in the source/);
  assert.match(html, /\.c-cite-found \{ border-left-color: #14713f/);            // its own colours, no theme needed
  assert.match(html, /<h2>\d\. Results narrative \(draft\)<\/h2>[\s\S]*<a href="https:\/\/doi\.org\/10\.1\/x">Rykov<\/a>/);
});

test("the report opens with a contents list and carries the PRISMA flow diagram and counts inline", () => {
  const html = reviewReport({
    review: { title: "R" }, metrics: { outcome_sections: [] },
    prisma: { counts: { records_identified: 10, studies_included: 2 }, title_abstract_exclusion_reasons: { off_topic: 3 }, reconciliation_errors: [], search: { sources: ["pubmed"] } },
    prismaDiagram: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" width="10" height="10"></svg>' });
  assert.match(html, /<nav class="toc">[\s\S]*href="#prisma"/);
  assert.match(html, /<section id="prisma"><h2>2\. PRISMA 2020 flow<\/h2>[\s\S]*<svg[\s\S]*Records identified \(all methods\)/);
  assert.match(html, /The flow counts reconcile/);
  assert.match(html, /off topic: 3/);
});
