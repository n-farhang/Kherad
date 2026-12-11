import { $, esc, n } from "../dom.js";

/* Tabs and folds for a page that would otherwise be one long scroll.
 *
 * tabbed(group, items) renders every panel and shows one: switching a tab
 * only toggles `hidden`, so a half-filled form in another tab keeps what was
 * typed, and every panel's controls stay bound. The chosen tab is remembered
 * per group, so the page's own polling re-render -- and a reload -- keep it.
 * The clicks and arrow keys are handled once for the whole document
 * (installTabs, from main.js), so a page needs no binding of its own.
 *
 * fold(title, body) is a subpanel that opens on demand: a native <details>,
 * remembered open or closed in the same way.
 *
 * paged(key, rows) is a long list shown a page at a time. Like the tabs, every
 * row is rendered and the others hidden, so a row's controls stay bound and
 * turning a page needs no request. The page is remembered while the tab is
 * open -- the polling re-render keeps it -- and not across a reload.
 */

const STORE = "kherad.tab.";
const FOLD = "kherad.fold.";

function read(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function write(key, value) {
  try { localStorage.setItem(key, value); } catch { /* private window: the default it is */ }
}

/** The remembered tab of a group, when it is still one of `keys`; else `fallback`, else the first. */
function chosen(group, keys, fallback) {
  const stored = read(STORE + group);
  if (keys.includes(stored)) return stored;
  return keys.includes(fallback) ? fallback : keys[0];
}

/**
 * items: [{ key, label, body, count?, warn? }]; a falsy item is left out, so a
 * tab can be conditional in place.
 */
function tabbed(group, items, { fallback } = {}) {
  const shown = items.filter(Boolean);
  if (!shown.length) return "";
  const active = chosen(group, shown.map((item) => item.key), fallback);
  const id = (kind, key) => `${kind}-${group}-${key}`.replace(/[^a-zA-Z0-9_-]/g, "_");
  return `<div class="tabbed" data-tabs="${esc(group)}">
    <div class="tabs-row tabbed-bar" role="tablist">${shown.map((item) => `<button type="button" role="tab"
        class="tab ${item.key === active ? "is-active" : ""}" id="${id("tab", item.key)}" aria-controls="${id("panel", item.key)}"
        aria-selected="${item.key === active}" tabindex="${item.key === active ? 0 : -1}"
        data-tab-group="${esc(group)}" data-tab-key="${esc(item.key)}">${esc(item.label)}${item.count == null ? ""
          : ` <span class="tab-n ${item.warn ? "warn" : ""}">${esc(item.count)}</span>`}</button>`).join("")}</div>
    ${shown.map((item) => `<div class="tab-panel" role="tabpanel" id="${id("panel", item.key)}" aria-labelledby="${id("tab", item.key)}"
        data-tab-panel="${esc(item.key)}" ${item.key === active ? "" : "hidden"}>${item.body}</div>`).join("")}
  </div>`;
}

/** Show one tab of a group; remembered for the next render. */
function selectTab(group, key) {
  write(STORE + group, key);
  // Matched by comparison, not by a selector built from the name: CSS.escape is
  // not everywhere this page is mounted, and the name is never markup.
  [...document.querySelectorAll("[data-tabs]")].filter((box) => box.dataset.tabs === group).forEach((box) => {
    box.querySelectorAll(":scope > .tabbed-bar > [data-tab-key]").forEach((tab) => {
      const on = tab.dataset.tabKey === key;
      tab.classList.toggle("is-active", on);
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
    });
    box.querySelectorAll(":scope > [data-tab-panel]").forEach((panel) => { panel.hidden = panel.dataset.tabPanel !== key; });
  });
}

/** A subpanel that opens on demand, remembered open or closed by `key` (null: not remembered). */
function fold(key, title, body, { open = false, note = "" } = {}) {
  const stored = key ? read(FOLD + key) : null;
  const isOpen = stored == null ? open : stored === "1";
  return `<details class="fold" ${key ? `data-fold="${esc(key)}"` : ""} ${isOpen ? "open" : ""}>
    <summary><span class="fold-title">${title}</span>${note ? `<span class="fold-note">${note}</span>` : ""}</summary>
    <div class="fold-body">${body}</div></details>`;
}

const PAGE_SIZE = 25;
const pages = new Map();

/** Puts the page attributes on a row's first element, whatever element it is (a <tr> cannot be wrapped). */
function mark(row, key, page, shown) {
  return row.replace(/^(\s*<[a-zA-Z][a-zA-Z0-9-]*)/, `$1 data-page-of="${esc(key)}" data-page="${page}"${shown ? "" : " hidden"}`);
}

function pagerBar(key, total, size, page) {
  const last = Math.ceil(total / size) - 1;
  const go = (to, text, off) => `<button type="button" class="btn-sm" data-page-key="${esc(key)}" data-page-go="${to}"
      ${off ? "disabled" : ""}>${text}</button>`;
  return `<div class="pager" data-pager="${esc(key)}" data-total="${total}" data-size="${size}">
    ${go(page - 1, "&larr; Previous", page <= 0)}
    <span class="muted">${n(page * size + 1)}&ndash;${n(Math.min(total, (page + 1) * size))} of ${n(total)}</span>
    ${go(page + 1, "Next &rarr;", page >= last)}</div>`;
}

/**
 * rows: the rendered rows, each one element. Returns { rows, bar }: the rows
 * with the ones off the current page hidden, and the bar that turns the page
 * ("" when everything fits on one).
 */
function paged(key, rows, { size = PAGE_SIZE } = {}) {
  if (rows.length <= size) return { rows: rows.join(""), bar: "" };
  const page = Math.min(pages.get(key) || 0, Math.ceil(rows.length / size) - 1);
  return { rows: rows.map((row, i) => mark(row, key, Math.floor(i / size), Math.floor(i / size) === page)).join(""),
           bar: pagerBar(key, rows.length, size, page) };
}

/** Show one page of a list; remembered until the next reload. */
function selectPage(key, page) {
  pages.set(key, page);
  document.querySelectorAll("[data-page-of]").forEach((row) => {
    if (row.dataset.pageOf === key) row.hidden = Number(row.dataset.page) !== page;
  });
  [...document.querySelectorAll("[data-pager]")].filter((bar) => bar.dataset.pager === key).forEach((bar) => {
    bar.outerHTML = pagerBar(key, Number(bar.dataset.total), Number(bar.dataset.size), page);
  });
}

/** Once, for the whole document: tab clicks, arrow keys between tabs, pages turned, and folds remembered. */
function installTabs(root = document) {
  root.addEventListener("click", (event) => {
    const tab = event.target.closest && event.target.closest("[data-tab-group]");
    if (tab) selectTab(tab.dataset.tabGroup, tab.dataset.tabKey);
    const turn = event.target.closest && event.target.closest("[data-page-go]");
    if (turn && !turn.disabled) selectPage(turn.dataset.pageKey, Number(turn.dataset.pageGo));
  });
  root.addEventListener("keydown", (event) => {
    const tab = event.target.closest && event.target.closest("[data-tab-group]");
    if (!tab || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    const tabs = [...tab.parentElement.querySelectorAll("[data-tab-group]")];
    const at = tabs.indexOf(tab);
    const next = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: tabs.length - 1 }[event.key];
    const target = tabs[(next + tabs.length) % tabs.length];
    event.preventDefault();
    selectTab(target.dataset.tabGroup, target.dataset.tabKey);
    target.focus();
  });
  root.addEventListener("toggle", (event) => {
    const box = event.target;
    if (box && box.dataset && box.dataset.fold) write(FOLD + box.dataset.fold, box.open ? "1" : "0");
  }, true);
}

export { tabbed, selectTab, fold, paged, selectPage, installTabs };
