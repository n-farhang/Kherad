/* Tabs and folds (components/tabs.js): the long pages are split with them.
 *
 * Every panel is rendered and one shown, so a form in another tab keeps what
 * was typed and its controls stay bound; the chosen tab and an opened fold are
 * remembered across the page's own re-render.
 */
import assert from "node:assert/strict";
import test from "node:test";

const stored = {};
globalThis.localStorage = { getItem: (k) => (k in stored ? stored[k] : null), setItem: (k, v) => { stored[k] = String(v); } };

// Just enough of a document for selectTab: boxes with a tab bar and panels.
function element(attrs = {}) {
  const el = { attrs, dataset: {}, children: [], hidden: false, tabIndex: 0, classes: new Set(),
    classList: { toggle(c, on) { on ? el.classes.add(c) : el.classes.delete(c); } },
    setAttribute(k, v) { el.attrs[k] = v; }, getAttribute(k) { return el.attrs[k]; },
    querySelectorAll(sel) {
      if (sel.includes("[data-tab-key]")) return el.children.filter((c) => c.kind === "bar").flatMap((b) => b.children);
      if (sel.includes("[data-tab-panel]")) return el.children.filter((c) => c.kind === "panel");
      return [];
    } };
  return el;
}
const boxes = [];
globalThis.document = { querySelectorAll: (sel) => (sel === "[data-tabs]" ? boxes : []) };

const { tabbed, selectTab, fold, paged } = await import("../../ui/js/components/tabs.js");

const items = [
  { key: "a", label: "First", body: "<p>one</p>" },
  null,
  { key: "b", label: "Second <b>", count: 3, warn: true, body: "<form id='kept'></form>" },
];

test("every panel is rendered and one shown; a missing item leaves no tab", () => {
  const html = tabbed("g1", items);
  assert.equal((html.match(/role="tab"/g) || []).length, 2);
  assert.equal((html.match(/data-tab-panel=/g) || []).length, 2);
  assert.match(html, /data-tab-panel="a" >/, "the first is shown");
  assert.match(html, /data-tab-panel="b" hidden/, "the other is rendered, hidden");
  assert.match(html, /<form id='kept'><\/form>/, "a hidden panel's form is on the page");
  assert.match(html, /Second &lt;b&gt;/, "labels are escaped");
  assert.match(html, /tab-n warn">3/);
});

test("the remembered tab is shown, a stale one ignored, a fallback honoured", () => {
  stored["kherad.tab.g2"] = "b";
  assert.match(tabbed("g2", items), /data-tab-panel="b" >/);
  stored["kherad.tab.g2"] = "gone";
  assert.match(tabbed("g2", items), /data-tab-panel="a" >/);
  assert.match(tabbed("g3", items, { fallback: "b" }), /data-tab-panel="b" >/);
  assert.equal(tabbed("g4", [null, false]), "");
});

test("selecting a tab shows its panel, marks it selected and remembers it", () => {
  const box = element(); box.dataset.tabs = "g5";
  const bar = element(); bar.kind = "bar";
  const tabs = ["a", "b"].map((key) => { const t = element(); t.dataset.tabKey = key; return t; });
  bar.children = tabs;
  const panels = ["a", "b"].map((key) => { const p = element(); p.kind = "panel"; p.dataset.tabPanel = key; return p; });
  box.children = [bar, ...panels];
  boxes.push(box);
  selectTab("g5", "b");
  assert.deepEqual(panels.map((p) => p.hidden), [true, false]);
  assert.deepEqual(tabs.map((t) => t.attrs["aria-selected"]), ["false", "true"]);
  assert.deepEqual(tabs.map((t) => t.tabIndex), [-1, 0], "only the selected tab is in the tab order");
  assert.equal(stored["kherad.tab.g5"], "b");
});

test("a fold opens as remembered, or as asked when nothing is remembered", () => {
  assert.doesNotMatch(fold("f1", "T", "x"), / open>/);
  assert.match(fold("f2", "T", "x", { open: true }), / open>/);
  stored["kherad.fold.f3"] = "1";
  assert.match(fold("f3", "T", "x"), / open>/);
  stored["kherad.fold.f3"] = "0";
  assert.doesNotMatch(fold("f3", "T", "x", { open: true }), / open>/);
  assert.doesNotMatch(fold(null, "T", "x"), /data-fold/, "a fold with no key is not remembered");
});

test("a long list is shown a page at a time; a short one is left alone", () => {
  const rows = Array.from({ length: 30 }, (_, i) => `<tr class="r"><td>${i}</td></tr>`);
  const short = paged("p1", rows.slice(0, 25));
  assert.equal(short.bar, "", "nothing to turn");
  assert.doesNotMatch(short.rows, /data-page-of/);
  const long = paged("p2", rows);
  assert.equal((long.rows.match(/<tr data-page-of="p2" data-page="0" class/g) || []).length, 25, "the attributes go on the row itself");
  assert.equal((long.rows.match(/data-page="1" hidden/g) || []).length, 5, "the rest are rendered, hidden");
  assert.match(long.bar, /1&ndash;25 of 30/);
  assert.match(long.bar, /data-page-go="-1"\s+disabled/, "no page before the first");
  assert.equal(paged("p3", rows, { size: 10 }).rows.match(/hidden/g).length, 20);
});
