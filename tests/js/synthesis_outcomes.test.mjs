/* The declared outcomes' editor: a time window and an order of instruments are shown, and kept, beside each outcome.
 *
 * Run with: node --test tests/js/*.test.mjs
 */
import assert from "node:assert/strict";
import test from "node:test";

globalThis.localStorage = { getItem: () => null, setItem: () => {} };
globalThis.document = { querySelector: () => null, querySelectorAll: () => [] };

const { outcomesCard } = await import("../../ui/js/components/synthesis_outcomes.js");
const { app } = await import("../../ui/js/state.js");

test("a declared outcome's window is in its row and in what the synthesis covered", () => {
  const window = { from: 3, to: 5, unit: "years", label: "3 to <5 years" };
  app.overview = { config: { synthesis_strategy: { outcome_selection: "reviewer",
    outcomes: [{ name: "IQ", definition: "", aliases: [], time_window: window },
               { name: "pain", aliases: [], direction: "higher_is_worse", instruments: ["VAS", "WOMAC"] }] } } };
  app.phases = null;
  const html = outcomesCard({ declared_outcomes: [{ name: "IQ", groups: 1, studies: 2, time_window: "3 to <5 years" },
                                                  { name: "pain", groups: 1, studies: 1, instruments: ["VAS", "WOMAC"] }] });
  assert.match(html, /id="outWhen0" data-outcome-field="when" value="3 to &lt;5 years"/);
  assert.match(html, /id="outWhen1" data-outcome-field="when" value=""/, "an outcome without one is left empty");
  assert.match(html, /Pooled within: 3 to &lt;5 years/);
  assert.match(html, /<option value="higher_is_worse" selected>worse<\/option>/, "a saved direction is selected");
  assert.match(html, /id="outDir0"[^]*?<option value="" selected>as its name says/, "none saved reads the name");
  assert.match(html, /id="outIns1" data-outcome-field="instruments" value="VAS, WOMAC"/, "the order is kept, preferred first");
  assert.match(html, /id="outIns0" data-outcome-field="instruments" value=""/);
  assert.match(html, /Instruments, preferred first: VAS, WOMAC/);
});
