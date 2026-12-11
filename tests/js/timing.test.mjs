/* The time a phase has taken and has left, shown as the server derived it. */
import assert from "node:assert/strict";
import test from "node:test";

import { duration, forecast, reviewLeft, timeCard, timeInline } from "../../ui/js/components/timing.js";

const row = (timing, status = "RUNNING", key = "ai_screening") => ({ key, status, timing });

test("durations read as a person says them, and forecasts are never more precise than the pace", () => {
  assert.equal(duration(45), "45s");
  assert.equal(duration(127), "2m 07s");
  assert.equal(duration(43 * 60), "43m");
  assert.equal(duration(2 * 3600 + 5 * 60), "2h 05m");
  assert.equal(forecast(30), "under a minute");
  assert.equal(forecast(9144), "~2h 30m", "over an hour, to five minutes");
});

test("a running phase shows what was spent, what is left, and a bar in that proportion", () => {
  const html = timeInline(row({ spent_s: 600, remaining_s: 1800, live: true, items_timed: 5, needed: 0 }));
  assert.match(html, /<b>10m<\/b> spent/);
  assert.match(html, /<b>~30m<\/b> left/);
  assert.match(html, /width:25\.0%/);
});

test("until enough items are timed it says how many more, and draws no proportion", () => {
  const html = timeInline(row({ spent_s: 40, remaining_s: null, live: true, items_timed: 1, needed: 2 }));
  assert.match(html, /forecast after 2 more/);
  assert.match(html, /tm-unknown/);
  assert.match(html, /width:0\.0%/);
});

test("a finished phase says how long it took, and a phase never run shows nothing", () => {
  assert.match(timeInline(row({ spent_s: 5000, remaining_s: 0, live: false }, "COMPLETED")), /took <b>1h 23m<\/b>/);
  assert.equal(timeInline(row({ spent_s: 0, remaining_s: null, live: false }, "NOT_STARTED")), "");
  assert.equal(timeInline({ key: "criteria", status: "COMPLETED" }), "");
});

test("the phase page adds the pace, and the clock only while it runs", () => {
  const t = { spent_s: 600, remaining_s: 1800, per_item_s: 127, live: true, items_timed: 5, needed: 0 };
  assert.match(timeCard(row(t)), /2m 07s per record/);
  assert.match(timeCard(row(t)), /done around/);
  assert.doesNotMatch(timeCard(row(t, "PAUSED")), /done around/);
  assert.match(timeCard(row(t, "RUNNING", "extraction")), /per report/);
});

test("the review's remaining time appears only when there is a forecast", () => {
  assert.match(reviewLeft({ spent_s: 60, remaining_s: 1200 }), /~20m left/);
  assert.equal(reviewLeft({ spent_s: 60, remaining_s: null }), "");
});
