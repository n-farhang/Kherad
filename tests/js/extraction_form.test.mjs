/* The extraction form's editor: a field's group, options and definition are shown, and saved as the server takes them.
 *
 * Run with: node --test tests/js/*.test.mjs
 */
import assert from "node:assert/strict";
import test from "node:test";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { querySelector: () => null, querySelectorAll: () => [] };

const { extractionFormCard, rowsOfForm, formOf } = await import("../../ui/js/components/extraction_form.js");
const { app } = await import("../../ui/js/state.js");

const FORM = {
  fields: ["Country", "Parameter value", "Value type"],
  groups: { Parameters: ["Parameter value", "Value type"] },
  choices: { "Value type": ["Mean", "Median"] },
  definitions: { "Parameter value": "The central estimate.", Parameters: "One row for each estimate." },
  kept: "something a later version of the form holds",
};

test("a saved form reads into rows and back out unchanged", () => {
  const { rows, groups } = rowsOfForm(FORM);
  assert.deepEqual(rows[2], { name: "Value type", group: "Parameters", options: "Mean\nMedian", definition: "" });
  assert.deepEqual(groups, { Parameters: "One row for each estimate." });
  assert.deepEqual(formOf(rows, groups, FORM), FORM);
  assert.deepEqual(rowsOfForm(["a", "b"]).rows.map((r) => r.name), ["a", "b"], "a form saved as a bare list of names");
});

test("blank and repeated names are left out, and a group no field names takes its definition with it", () => {
  const rows = [{ name: " Deaths ", group: "", options: " \n", definition: " in the outbreak " },
                { name: "", group: "Parameters", options: "x", definition: "y" },
                { name: "Deaths", group: "Outbreaks", options: "", definition: "" }];
  assert.deepEqual(formOf(rows, { Parameters: "gone", Outbreaks: "also gone" }, null),
                   { fields: ["Deaths"], groups: {}, choices: {}, definitions: { Deaths: "in the outbreak" } });
});

test("the card shows the fields, which repeat, and a box for what one row of each group is", () => {
  const html = extractionFormCard({ extraction_schema: FORM });
  assert.match(html, /Extraction form <span class="muted">\(3 fields\)<\/span>/);
  assert.match(html, /Extracted row by row: Parameters\./);
  assert.match(html, /data-form-field="group" list="formGroups" value="Parameters"/);
  assert.match(html, /data-form-group="Parameters"[^>]*>One row for each estimate\.<\/textarea>/);
  assert.match(html, /data-form-field="options"[^>]*>Mean\nMedian<\/textarea>/);
  assert.match(extractionFormCard({}), /No extraction form yet/);
});

test("a model is offered only where the review has one", () => {
  app.overview = { capabilities: { orchestrator: true, model_version: "heuristic-placeholder (no LLM credentials configured)" } };
  assert.doesNotMatch(extractionFormCard({}), /id="formPropose"/);
  app.overview = { capabilities: { orchestrator: true, model_version: "local:muse" } };
  assert.match(extractionFormCard({}), /id="formPropose"[^>]*>Ask a model to propose it</);
  assert.match(extractionFormCard({ extraction_schema: FORM }), /Ask a model to revise it/);
  app.overview = null;
});
