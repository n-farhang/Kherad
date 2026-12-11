/* A rebuild of the panel must not close what the reviewer opened. */
import assert from "node:assert/strict";
import test from "node:test";

import { captureDisclosures, disclosureKeys, restoreDisclosures, scrollKeys } from "../../ui/js/disclosure.js";

// Just enough DOM for a page of disclosures and event rows, rebuilt at will.
function page({ details = [], events = [] }) {
  const owners = new Map();
  const ds = details.map(({ owner, summary, open }) => {
    if (owner && !owners.has(owner)) owners.set(owner, { dataset: { id: owner } });
    const parent = { closest: () => owners.get(owner) || null };
    return { parentElement: parent, open: !!open, children: [{ tagName: "SUMMARY", textContent: ` ${summary} ` }] };
  });
  const rows = events.map(({ id, expanded }) => {
    const row = { nextElementSibling: null, after(el) { this.nextElementSibling = el; } };
    if (expanded) row.nextElementSibling = { classList: { contains: (c) => c === "evDetail" }, innerHTML: `<pre>${id}</pre>` };
    return { dataset: { id }, closest: () => row, row };
  });
  return { ds, rows, querySelectorAll: (sel) => (sel === "details" ? ds : sel === ".evBtn" ? rows : []) };
}
globalThis.document = { createElement: () => ({ classList: { contains: (c) => c === "evDetail" } }) };

test("a summary repeated on a page is told apart by its record and its place", () => {
  assert.deepEqual(disclosureKeys([{ owner: "a", summary: "Abstract" }, { owner: "b", summary: "Abstract" },
    { owner: "", summary: "Abstract" }, { owner: "", summary: "Abstract" }]),
  ["a|Abstract#0", "b|Abstract#0", "|Abstract#0", "|Abstract#1"]);
});

test("what was opened is open again after the rebuild, and what was closed stays closed", () => {
  const spec = { details: [{ owner: "r1", summary: "Abstract" }, { summary: "Why the agents disagreed", open: true }] };
  const before = page(spec);
  before.ds[0].open = true;   // the reviewer opened the abstract
  before.ds[1].open = false;  // and closed a disclosure that is open by default
  const snap = captureDisclosures(before, "v");
  const after = page(spec);
  restoreDisclosures(after, snap, "v");
  assert.deepEqual(after.ds.map((d) => d.open), [true, false]);
});

test("an expanded event pane comes back without asking the server again", () => {
  const snap = captureDisclosures(page({ events: [{ id: "e1", expanded: true }, { id: "e2" }] }), "v");
  const after = page({ events: [{ id: "e0" }, { id: "e1" }, { id: "e2" }] });
  restoreDisclosures(after, snap, "v");
  assert.equal(after.rows[1].row.nextElementSibling.innerHTML, "<pre>e1</pre>");
  assert.equal(after.rows[0].row.nextElementSibling, null);
  assert.equal(after.rows[2].row.nextElementSibling, null);
});

test("nothing is carried onto another page", () => {
  const spec = { details: [{ summary: "Abstract" }] };
  const before = page(spec); before.ds[0].open = true;
  const after = page(spec);
  restoreDisclosures(after, captureDisclosures(before, "record/a"), "record/b");
  assert.equal(after.ds[0].open, false);
});

// Boxes that scroll on their own, rebuilt at will.
function scrolling(boxes) {
  const made = boxes.map(({ event, kind, top = 0 }) => {
    const pane = event ? { previousElementSibling: { querySelector: () => ({ dataset: { id: event } }) } } : null;
    return { className: kind, scrollTop: top, scrollLeft: 0, parentElement: { closest: () => null },
             closest: (sel) => (sel === ".evDetail" ? pane : null) };
  });
  return { made, querySelectorAll: (sel) => (sel === "details" || sel === ".evBtn" ? [] : made) };
}

test("a scrolling box is named by the event it shows, or by its kind and place", () => {
  assert.deepEqual(scrollKeys([{ event: "e1", owner: "", kind: "json" }, { event: "", owner: "", kind: "abstract" },
    { event: "", owner: "", kind: "abstract" }]), ["event|e1", "|abstract#0", "|abstract#1"]);
});

test("an open pane keeps its place through a rebuild, instead of going back to its first line", () => {
  const before = scrolling([{ event: "e1", kind: "json", top: 480 }, { kind: "abstract", top: 0 }]);
  const snap = captureDisclosures(before, "v");
  const after = scrolling([{ event: "e0", kind: "json" }, { event: "e1", kind: "json" }, { kind: "abstract" }]);
  restoreDisclosures(after, snap, "v");
  assert.deepEqual(after.made.map((b) => b.scrollTop), [0, 480, 0]);
});

test("the page goes back to where it was once the panes are back", () => {
  let scrolledTo = null;
  globalThis.window = { scrollY: 900, scrollTo: (_, y) => { scrolledTo = y; } };
  const snap = captureDisclosures(scrolling([]), "v");
  window.scrollY = 300;   // the rebuild made the page shorter for a moment
  restoreDisclosures(scrolling([]), snap, "v");
  assert.equal(scrolledTo, 900);
  delete globalThis.window;
});
