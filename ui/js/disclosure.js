import { $ } from "./dom.js";

/* What the reviewer opened, carried across a rebuild of the panel.
 *
 * The panel is rebuilt from server state on every poll -- every three seconds
 * while the agents run -- and a rebuild is a fresh innerHTML. Every <details>
 * came back in its default state and every expanded event pane vanished, so
 * anything opened closed again by itself a few seconds later. Holding the
 * rebuild is not the answer: some disclosures are open by default, and a page
 * that never refreshes while one is open would never refresh at all.
 *
 * So the state is carried over instead: before a rebuild, which disclosures
 * are open; after it, the same ones opened again. Only within one view -- the
 * same summary on another page is another disclosure. */

/** A stable name for each disclosure: the record it belongs to, if any, its
 * summary text, and which occurrence of that pair it is. A summary whose text
 * changes (a count went up) is a new disclosure and opens in its default state.
 *
 * @param {Array<{owner: string, summary: string}>} items  in document order
 * @returns {string[]} one key per item */
export function disclosureKeys(items) {
  const seen = new Map();
  return items.map(({ owner, summary }) => {
    const base = `${owner}|${summary}`;
    const count = seen.get(base) || 0;
    seen.set(base, count + 1);
    return `${base}#${count}`;
  });
}

function keyed(root) {
  const details = [...root.querySelectorAll("details")];
  const keys = disclosureKeys(details.map((d) => {
    const owner = d.parentElement && d.parentElement.closest("[data-id]");
    const summary = [...d.children].find((c) => c.tagName === "SUMMARY");
    return { owner: owner ? owner.dataset.id : "", summary: summary ? summary.textContent.trim() : "" };
  }));
  return details.map((d, i) => [keys[i], d]);
}

/** Boxes that scroll on their own: an event's JSON, a report's JSON, an
 * abstract, a document preview, a queue, a wide table. */
const SCROLLERS = ".evDetail pre.json, details pre.json, .abstract, .doc, .queue-list, .table-wrap";

/** A stable name for each scrolling box: the event it shows, or else the record
 * it belongs to, its class and which occurrence of that pair it is. */
export function scrollKeys(items) {
  const seen = new Map();
  return items.map(({ event, owner, kind }) => {
    if (event) return `event|${event}`;
    const base = `${owner}|${kind}`;
    const count = seen.get(base) || 0;
    seen.set(base, count + 1);
    return `${base}#${count}`;
  });
}

function scrollers(root) {
  const boxes = [...(root.querySelectorAll(SCROLLERS) || [])];
  const keys = scrollKeys(boxes.map((box) => {
    const pane = box.closest && box.closest(".evDetail");
    const button = pane && pane.previousElementSibling && pane.previousElementSibling.querySelector(".evBtn");
    const owner = box.parentElement && box.parentElement.closest && box.parentElement.closest("[data-id]");
    return { event: button ? button.dataset.id : "", owner: owner ? owner.dataset.id : "", kind: box.className || box.tagName };
  }));
  return boxes.map((box, i) => [keys[i], box]);
}

/** What is open under ``root`` now, and how far each part of it is scrolled. */
export function captureDisclosures(root, view) {
  if (!root) return null;
  const open = new Map(keyed(root).map(([key, d]) => [key, d.open]));
  // An expanded provenance event is a pane inserted after its row, not a
  // <details>; it is kept whole, so restoring it costs no request.
  const events = new Map();
  root.querySelectorAll(".evBtn").forEach((b) => {
    const next = b.closest(".event").nextElementSibling;
    if (next && next.classList.contains("evDetail")) events.set(b.dataset.id, next.innerHTML);
  });
  // A rebuilt box starts at its first line, so a pane someone was reading
  // jumped back to the top on every poll. Where each one was is kept too.
  const scroll = new Map(scrollers(root).filter(([, box]) => box.scrollTop || box.scrollLeft)
    .map(([key, box]) => [key, [box.scrollTop, box.scrollLeft]]));
  const page = typeof window !== "undefined" ? window.scrollY : 0;
  return { view, open, events, scroll, page };
}

/** Open again under ``root`` what ``snapshot`` recorded, if it is the same view. */
export function restoreDisclosures(root, snapshot, view) {
  if (!root || !snapshot || snapshot.view !== view) return;
  for (const [key, d] of keyed(root)) if (snapshot.open.has(key)) d.open = snapshot.open.get(key);
  if (snapshot.events.size) root.querySelectorAll(".evBtn").forEach((b) => {
    const html = snapshot.events.get(b.dataset.id);
    const row = b.closest(".event");
    if (html === undefined || (row.nextElementSibling && row.nextElementSibling.classList.contains("evDetail"))) return;
    const div = document.createElement("div");
    div.className = "evDetail"; div.innerHTML = html;
    row.after(div);
  });
  // Only once the panes are back: until then the page is shorter, and the
  // browser pulls the scroll up to fit -- which is how the page jumped too.
  if (snapshot.scroll && snapshot.scroll.size) {
    for (const [key, box] of scrollers(root)) {
      const at = snapshot.scroll.get(key);
      if (at) { box.scrollTop = at[0]; box.scrollLeft = at[1]; }
    }
  }
  if (typeof window !== "undefined" && snapshot.page && Math.abs(window.scrollY - snapshot.page) > 1) {
    window.scrollTo(0, snapshot.page);
  }
}
