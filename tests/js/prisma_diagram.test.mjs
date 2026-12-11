/* The PRISMA 2020 figure is a pure function of the counts the server derived.
 * These pin what a reader of the downloaded file relies on: every count is on
 * it, every exclusion reason is on it, and the geometry holds together.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

import { prismaDiagram, prismaLayout, prismaRows, wrapText } from "../../ui/js/components/prisma_diagram.js";

const payload = {
  counts: {
    identified_from_databases: 11_243, identified_from_hand_search: 7, duplicate_occurrences: 3_180,
    unique_records: 8_070, records_screened: 8_070, title_abstract_excluded: 7_901,
    records_requiring_full_text: 169, reports_not_retrieved: 12, reports_assessed: 157,
    reports_excluded: 133, reports_included: 24, studies_included: 21,
  },
  title_abstract_exclusion_reasons: { wrong_population: 4_200, not_primary_research: 3_701 },
  full_text_exclusion_reasons: { no_outcome_of_interest: 90, "conference_abstract_<only>": 43 },
  reconciliation_errors: [],
};

test("wrapText breaks on the budget and never loses a word", () => {
  assert.deepEqual(wrapText("Reports assessed for eligibility", 18), ["Reports assessed", "for eligibility"]);
  assert.deepEqual(wrapText("one", 1), ["one"]);
  assert.deepEqual(wrapText("", 10), [""]);
});

test("every count and every reason is on the figure", () => {
  const svg = prismaDiagram(payload);
  for (const v of [11243, 7, 3180, 8070, 7901, 169, 12, 157, 133, 24, 21, 4200, 3701, 90, 43]) {
    assert.match(svg, new RegExp(`\\(n = ${v}\\)`), `n = ${v}`);
  }
  assert.match(svg, /Wrong population/);
  assert.match(svg, /No outcome of interest/);
  for (const band of ["IDENTIFICATION", "SCREENING", "INCLUDED"]) assert.match(svg, new RegExp(band));
});

test("a count the server did not emit is drawn as zero, and both sources are always named", () => {
  const svg = prismaDiagram({ counts: {} });
  assert.match(svg, /Records screened<\/tspan><tspan[^>]*>\(n = 0\)/);
  assert.match(svg, /Other methods \(n = 0\)/);
  assert.match(prismaDiagram(payload), /Other methods \(n = 7\)/);
});

test("a flow drawn mid-review shows what is not yet screened or assessed, and nothing when finished", () => {
  const mid = { ...payload, counts: { ...payload.counts, records_screened: 651, records_awaiting_screening: 7_419,
    reports_awaiting_assessment: 20 } };
  const svg = prismaDiagram(mid);
  assert.match(svg, /Records not yet screened<\/tspan><tspan[^>]*>\(n = 7419\)/);
  assert.match(svg, /Reports not yet assessed<\/tspan><tspan[^>]*>\(n = 20\)/);
  assert.doesNotMatch(prismaDiagram(payload), /not yet/);
});

test("third-party text is escaped, so a reason cannot inject markup", () => {
  const svg = prismaDiagram(payload);
  assert.doesNotMatch(svg, /<only>/);
  assert.match(svg, /Conference abstract &lt;only&gt;/);
});

test("the markup is a standalone SVG document", () => {
  const svg = prismaDiagram(payload);
  assert.ok(svg.startsWith('<svg xmlns="http://www.w3.org/2000/svg"'));
  assert.ok(svg.trimEnd().endsWith("</svg>"));
  const l = prismaLayout(payload);
  assert.match(svg, new RegExp(`viewBox="0 0 ${l.width} ${l.height}"`));
  // Every rect and path is self-closed and every opened text/tspan is closed.
  assert.equal((svg.match(/<text\b/g) || []).length, (svg.match(/<\/text>/g) || []).length);
  assert.equal((svg.match(/<tspan\b/g) || []).length, (svg.match(/<\/tspan>/g) || []).length);
});

test("boxes stay inside the canvas and do not overlap within a row", () => {
  const l = prismaLayout(payload);
  for (const b of l.boxes) {
    assert.ok(b.x >= 0 && b.x + b.w <= l.width, "inside horizontally");
    assert.ok(b.y >= 0 && b.y + b.h <= l.height, "inside vertically");
    assert.ok(b.h >= 2 * 11 + b.lines.length * 17, "tall enough for its lines");
  }
  const mains = l.boxes.filter((b) => b.kind === "main");
  for (let i = 1; i < mains.length; i++) assert.ok(mains[i].y > mains[i - 1].y + mains[i - 1].h, "rows descend");
  assert.deepEqual(l.bands.map((b) => b.key), ["identification", "screening", "included"]);
  for (const band of l.bands) {
    const inBand = l.boxes.filter((b) => b.band === band.key);
    assert.ok(inBand.every((b) => b.y >= band.y && b.y + b.h <= band.y + band.h), `${band.key} strip spans its boxes`);
    assert.ok(band.h >= band.title.length * 8, `${band.key} strip is tall enough for its rotated label`);
  }
  for (let i = 1; i < l.bands.length; i++) assert.ok(l.bands[i].y >= l.bands[i - 1].y + l.bands[i - 1].h, "strips do not overlap");
  for (const a of l.arrows) assert.ok(a.y2 <= l.height && a.y1 <= l.height, "arrows end on the canvas");
});

test("more exclusion reasons make the figure taller, nothing else moves the width", () => {
  const few = prismaLayout(payload);
  const many = prismaLayout({ ...payload, full_text_exclusion_reasons: Object.fromEntries(Array.from({ length: 9 }, (_, i) => [`reason_${i}`, i])) });
  assert.ok(many.height > few.height);
  assert.equal(many.width, few.width);
});

test("the rows follow the PRISMA 2020 template top to bottom", () => {
  const rows = prismaRows(payload);
  assert.deepEqual(rows.map((r) => r.main[0].t), [
    "Records identified from:", "Records screened", "Reports sought for retrieval",
    "Reports assessed for eligibility", "Studies included in review",
  ]);
  assert.deepEqual(rows.map((r) => (r.side ? r.side[0].t : null)), [
    "Records removed before screening:", "Records excluded", "Reports not retrieved", "Reports excluded", null,
  ]);
});

test("records from other methods are part of the one main path, named in the identification box", () => {
  const withOther = { counts: { identified_from_databases: 5, identified_from_hand_search: 2, duplicate_occurrences: 1,
    records_screened: 6, title_abstract_excluded: 2, records_requiring_full_text: 4, reports_not_retrieved: 1,
    reports_assessed: 3, reports_excluded: 1, reports_included: 2, studies_included: 2,
    other_records_screened: 2, other_title_abstract_excluded: 1, other_reports_sought: 1, other_reports_not_retrieved: 0,
    other_reports_assessed: 1, other_reports_excluded: 0, other_reports_included: 1 },
    title_abstract_exclusion_reasons: { wrong_population: 2 }, other_title_abstract_exclusion_reasons: { wrong_population: 1 } };
  const rows = prismaRows(withOther);
  const text = (lines) => lines.map((l) => l.t).join(" | ");
  assert.equal(text(rows[0].main), "Records identified from: | Databases (n = 5) | Other methods (n = 2)");
  assert.match(text(rows[1].main), /Records screened \| \(n = 6\)/);                  // both sources, together
  assert.match(text(rows[1].side), /Wrong population \(n = 2\)/);
  assert.match(text(rows[2].main), /Reports sought for retrieval \| \(n = 4\)/);
  assert.ok(rows.every((row) => row.other === undefined), "no second column");
  const l = prismaLayout(withOther);
  assert.equal(l.width, 780);
  assert.ok(l.boxes.every((b) => b.column === "main" || b.column === "side"));
});

