/* An event's JSON can be copied and downloaded, exactly as the server sent it. */
import assert from "node:assert/strict";
import test from "node:test";

const pre = { textContent: '{\n  "shown": true\n}' };
const pane = { querySelector: () => pre };
const button = (cls, id) => ({ dataset: { id }, textContent: cls === "evCopy" ? "Copy" : "Download",
  classList: { contains: (c) => c === cls }, closest: () => pane });
let clicked = null; const appended = [];
globalThis.document = { querySelector: () => null, querySelectorAll: () => [],
  createElement: () => ({ click() { clicked = { href: this.href, download: this.download }; }, remove() {} }),
  body: { appendChild: (el) => appended.push(el) } };
Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true, writable: true });
let blobbed = null;
globalThis.Blob = class { constructor(parts, opts) { blobbed = { text: parts.join(""), type: opts.type }; } };
globalThis.URL.createObjectURL = () => "blob:x"; globalThis.URL.revokeObjectURL = () => {};

const { detailPane, copyJson, downloadJson } = await import("../../ui/js/components/events.js");

test("each pane offers copy and download for its own event, and escapes what it shows", () => {
  const html = detailPane("ev-1", '{"title": "<b>x</b>"}');
  assert.match(html, /class="btn-sm evCopy" data-id="ev-1">Copy/);
  assert.match(html, /class="btn-sm evDownload" data-id="ev-1">Download/);
  assert.match(html, /&lt;b&gt;x&lt;\/b&gt;/);
});

test("download saves the pane's JSON as a file named for the event", () => {
  downloadJson(button("evDownload", "ev-7"));
  assert.deepEqual(clicked, { href: "blob:x", download: "event-ev-7.json" });
  assert.deepEqual(blobbed, { text: pre.textContent, type: "application/json" });
});

test("copy writes the JSON to the clipboard and says so", async () => {
  let written = null;
  navigator.clipboard = { writeText: async (t) => { written = t; } };
  const b = button("evCopy", "ev-8");
  await copyJson(b);
  assert.equal(written, pre.textContent);
  assert.equal(b.textContent, "Copied");
});
