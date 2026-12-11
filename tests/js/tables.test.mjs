/* The CSV a reviewer downloads is the table the page showed.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

import { allTablesCsv, comparisonTable, csvField, quoteHtml, tableCsv } from "../../ui/js/components/tables.js";

const table = {
  key: "studies", title: "Study characteristics", description: "d",
  columns: [{ key: "study", label: "Study" }, { key: "population", label: "Population" }, { key: "n", label: "N, analysed" }],
  rows: [
    { id: "a", values: { study: "10.1/a", population: 'adults, "healthy"', n: 120 }, evidence: { population: { span: "we enrolled 120 adults" } }, flags: {} },
    { id: "b", values: { study: "10.1/b", population: null, n: 40 }, evidence: {}, flags: { population: "not_reported", n: "unverified" } },
  ],
};

test("fields with commas, quotes or line breaks are quoted the RFC 4180 way", () => {
  assert.equal(csvField("plain"), "plain");
  assert.equal(csvField('adults, "healthy"'), '"adults, ""healthy"""');
  assert.equal(csvField("two\nlines"), '"two\nlines"');
  assert.equal(csvField(null), ""); assert.equal(csvField(0.81), "0.81");
});

test("a table becomes a header and one line per row, flags spelled out", () => {
  const lines = tableCsv(table).split("\r\n");
  // A quoted column is followed by its quote and whether the quote was found in the source.
  assert.equal(lines[0], 'Study,Population,Population — quote,Population — quote in source,"N, analysed"');
  assert.equal(lines[1], '10.1/a,"adults, ""healthy""",we enrolled 120 adults,not checked against the source,120');
  assert.equal(lines[2], "10.1/b,not reported,,,40 [unverified]");
  assert.equal(lines[3], "", "the file ends with a line break");
});

test("all tables go into one file under their titles", () => {
  const csv = allTablesCsv({ tables: [table, { ...table, key: "results", title: "Results, by study", rows: [] }] });
  assert.match(csv, /^Study characteristics\r\nStudy,Population/);
  assert.match(csv, /\r\n"Results, by study"\r\nStudy,Population,"N, analysed"\r\n$/);
});

test("the rendered table carries the evidence on the cell and marks what is missing or unverified", () => {
  const html = comparisonTable(table);
  assert.match(html, /title="“we enrolled 120 adults”"/);
  assert.match(html, /<span class="nr-chip">not reported<\/span>/);
  assert.match(html, /unverified/);
  assert.match(html, /data-download-table="studies"/);
  assert.match(comparisonTable({ ...table, rows: [] }), /disabled/);
});

test("a metric value that could not be put on its column's scale is marked as reported, on the page and in the file", () => {
  const table = { key: "studies", title: "Study characteristics", description: "", columns: [{ key: "auroc", label: "auroc (AUROC, 0-1)" }],
    rows: [{ id: "s1", values: { auroc: 0.85 }, evidence: { auroc: { reported: "85%", transformation: "percentage to proportion", assumptions: [] } }, flags: {} },
           { id: "s2", values: { auroc: "0.9 (0.8 to 0.95)" }, evidence: {}, flags: { auroc: "not_unified" } }] };
  assert.equal(tableCsv(table), '"auroc (AUROC, 0-1)"\r\n0.85\r\n0.9 (0.8 to 0.95) [as reported]\r\n');
  const html = comparisonTable(table);
  assert.match(html, /title="reported 85%; percentage to proportion"/);
  assert.match(html, />as reported<\/span>/);
});

test("the study is named and linked, its identifiers kept for the download, and long text clamped", () => {
  const long = "x".repeat(120);
  const studies = { key: "studies", title: "Study characteristics", description: "",
    columns: [{ key: "study", label: "Study" }, { key: "title", label: "Title" },
      { key: "reports", label: "Report ID(s)", download_only: true }],
    rows: [{ id: "10.1/a", values: { study: "Rykov et al., 2021", title: long, reports: "10.1/a; 10.1/b" },
      evidence: { study: { href: "https://doi.org/10.1/a", reports: ["10.1/a", "10.1/b"] } }, flags: {} }] };
  const html = comparisonTable(studies);
  assert.match(html, /<a href="https:\/\/doi.org\/10.1\/a" target="_blank" rel="noopener noreferrer">Rykov et al., 2021<\/a>/);
  assert.match(html, /2 reports/);
  assert.doesNotMatch(html, /Report ID\(s\)/, "a download-only column is not on the page");
  assert.match(html, /class="c-clamp"/);
  assert.match(tableCsv(studies), /Study,Title,Report ID\(s\)\r\n"Rykov et al\., 2021",x+,10\.1\/a; 10\.1\/b/, "but it is in the file");
});

test("a value's quote is shown with it, coloured by whether it was found in the paper", () => {
  const found = quoteHtml({ span: "AUROC was 0.81", verified: true });
  assert.match(found, /<blockquote class="c-cite c-cite-found"><span class="c-cite-text"[^>]*>“AUROC was 0\.81”<\/span><span class="c-cite-state">✓ found in the source<\/span>/);
  assert.match(quoteHtml({ span: "AUC 0.9", verified: false }), /c-cite-not_found[\s\S]*✗ not found in the source/);
  assert.match(quoteHtml({ span: "x" }, "unverified"), /c-cite-not_found/);          // the table's own flag says so too
  assert.match(quoteHtml({ span: "n = 40" }), /c-cite-unchecked[\s\S]*not checked against the source/);
  assert.equal(quoteHtml({}), "");
  assert.equal(quoteHtml(null), "");
});

test("a quote is escaped and whole in the markup; the page clamps it, and a click or Enter opens it", () => {
  assert.match(quoteHtml({ span: "<script>x</script>", verified: true }), /&lt;script&gt;x&lt;\/script&gt;/);
  const long = quoteHtml({ span: "a".repeat(400), verified: true });
  assert.match(long, /<span class="c-cite-text" role="button" tabindex="0" aria-expanded="false"[^>]*>“a{400}”<\/span>/);
  const listeners = {};
  globalThis.document = { addEventListener: (type, fn) => { listeners[type] = fn; }, querySelector: () => null, querySelectorAll: () => [] };
  return import(`../../ui/js/components/tables.js?toggle=${Date.now()}`).then(() => {
    const classes = new Set();
    const quote = { classList: { contains: (c) => (c === "c-cite-text" ? true : classes.has(c)),
                                 toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)) },
                    attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } };
    listeners.click({ target: { closest: () => quote } });
    assert.ok(classes.has("is-open")); assert.equal(quote.attrs["aria-expanded"], "true");
    let prevented = false;
    listeners.keydown({ target: quote, key: "Enter", preventDefault: () => { prevented = true; } });
    assert.ok(!classes.has("is-open")); assert.ok(prevented);
  });
});

test("the rendered table shows each quote in its cell, not only on hover", () => {
  const html = comparisonTable({ ...table, rows: [{ ...table.rows[0], evidence: { population: { span: "we enrolled 120 adults", verified: true } } }] });
  assert.match(html, /adults, &quot;healthy&quot;<blockquote class="c-cite c-cite-found"/);
  assert.doesNotMatch(html, /❝/);
});
