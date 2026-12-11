/* A report assessed under several risk-of-bias instruments is shown, and
 * adjudicated, one instrument at a time; the review's tables are one per
 * instrument, each with its own download.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

import { robByFramework, robTables } from "../../ui/js/components/cards.js";
import { riskOfBiasTables } from "../../ui/js/components/tables.js";
import { app } from "../../ui/js/state.js";

app.overview = { risk_judgments: ["low", "some_concerns", "high", "unclear"] };
const entry = {
  framework: "ai_prediction", not_applicable: ["randomized_trials"],
  assessments: {
    ai_prediction: { framework: "ai_prediction", items: [{ domain: "validation", judgment: "high", uncertainty: "low" }] },
    diagnostic_prediction: { framework: "diagnostic_prediction", items: [{ domain: "reference_standard", judgment: "low", uncertainty: "low" }] },
  },
};

test("each instrument is its own table, with its own overall judgment to adjudicate", () => {
  assert.deepEqual(robByFramework(entry).map(([name]) => name), ["ai_prediction", "diagnostic_prediction"]);
  const html = robTables(entry, true);
  assert.equal((html.match(/class="overallJudgment"/g) || []).length, 2);
  assert.match(html, /data-domain="reference_standard" data-framework="diagnostic_prediction"/);
  assert.match(html, /Not applicable to this report's design/);
});

test("an entry from before reports had several instruments is its own one table", () => {
  assert.deepEqual(robByFramework({ framework: "observational", items: [] }).map(([name]) => name), ["observational"]);
});

test("the review's tables come one per instrument, each downloadable", () => {
  const html = riskOfBiasTables({ review_id: "r", tables: [
    { key: "risk_of_bias_ai_prediction", title: "Risk of bias — PROBAST", description: "", columns: [{ key: "report", label: "Report" }], rows: [{ id: "a", values: { report: "a" }, evidence: {}, flags: {} }] },
    { key: "risk_of_bias_diagnostic_prediction", title: "Risk of bias — QUADAS-2", description: "", columns: [{ key: "report", label: "Report" }], rows: [{ id: "a", values: { report: "a" }, evidence: {}, flags: {} }] },
  ] });
  assert.match(html, /data-download-table="risk_of_bias_ai_prediction"/);
  assert.match(html, /data-download-table="risk_of_bias_diagnostic_prediction"/);
  assert.match(html, /data-download-table="all"/);
  assert.match(riskOfBiasTables({ tables: [] }), /No report has been assessed yet/);
});
