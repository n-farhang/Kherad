/* The protocol form's per-criterion settings: which criteria screening leaves
 * to the full text, and the core terms whose absence from an abstract excludes.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

import { criterionSettings } from "../../ui/js/components/criterion_settings.js";
import { app } from "../../ui/js/state.js";

app.overview = { exclusion_reasons: ["wrong_population", "wrong_data_source", "other"] };
const inclusion = ["Adults", "A wearable  accelerometer was used"];
const exclusion = ["Animal studies"];

test("every criterion gets a full-text box; only inclusion criteria get core terms", () => {
  const html = criterionSettings(inclusion, exclusion, ["Animal studies"], []);
  assert.equal((html.match(/name="fulltextOnly"/g) || []).length, 3);
  assert.equal((html.match(/class="core-terms"/g) || []).length, 2);
  assert.match(html, /value="Animal studies" checked/);
});

test("stored core terms and reason are shown against their criterion, matched across spacing", () => {
  const html = criterionSettings(inclusion, exclusion, [],
    [{ criterion: "A wearable accelerometer was used", terms: ["actigraph", "accelerometer"], reason: "wrong_data_source" }]);
  assert.match(html, /data-criterion="A wearable accelerometer was used" value="actigraph, accelerometer"/);
  assert.match(html, /<option value="wrong_data_source" selected>/);
});

test("criterion text is escaped", () => {
  const html = criterionSettings(['<img src=x> "q"'], [], [], []);
  assert.doesNotMatch(html, /<img/);
});
