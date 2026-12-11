/* A report's rows are shown: every group, every cell, and how each cell was arrived at.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

import { rowTables, rowTotal } from "../../ui/js/components/extraction_rows.js";

const quoted = (value, span, extra = {}) => ({ value, units: null, evidence_span: span, ...extra });
const extraction = {
  rows: {
    Parameters: [
      { "Parameter value": quoted(36, "The case fatality rate was 36%", { units: "%" }), "Parameter class": { value: "Severity", coded: true },
        "Parameter type": quoted("case fatality rate", "The case fatality rate was 36%") },
      { "Parameter value": quoted(50, "a <b>rate</b> of 50%", { verification: { valid: false } }), "Parameter class": { value: null, coded: true } },
    ],
    Outbreaks: [],
  },
};

test("each group with rows is a table, in the form's column order", () => {
  const html = rowTables(extraction, { Parameters: ["Parameter type", "Parameter value", "Parameter class"] });
  assert.equal(rowTotal(extraction), 2);
  assert.match(html, /<h4>Parameters<\/h4><span class="muted">2 rows<\/span>/);
  assert.doesNotMatch(html, /Outbreaks/);
  assert.ok(html.indexOf("<th>Parameter type</th>") < html.indexOf("<th>Parameter value</th>"));
  assert.match(html, /36 %/);
});

test("a chosen value is marked, a quote not found is said, and a shared quote is given once", () => {
  const html = rowTables(extraction);
  assert.match(html, /Severity <span class="row-mark"[^>]*>chosen<\/span>/);
  assert.match(html, /50 <span class="ground bad">✗ quote not found<\/span>/);
  assert.equal(html.split("The case fatality rate was 36%").length - 1, 1);
  assert.match(html, /a &lt;b&gt;rate&lt;\/b&gt; of 50%/, "a paper's text is escaped");
});

test("an extraction without rows shows nothing", () => {
  assert.equal(rowTables({ fields: [] }), "");
  assert.equal(rowTotal(null), 0);
});
