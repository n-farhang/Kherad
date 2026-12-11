import { $, esc } from "../dom.js";

/* A stage's warnings as one notice instead of one box each.
 *
 * A stage can carry dozens of warnings -- one per extracted value whose quote
 * was not found in its paper -- and a box per warning pushed the stage itself
 * off the screen. One notice says how many there are, shows the first few, and
 * keeps the rest a click away in a list that scrolls on its own. */

function warningList(warnings, { show = 3 } = {}) {
  const all = warnings || [];
  if (!all.length) return "";
  const item = (w) => `<li>${esc(w)}</li>`;
  const head = all.length === 1 ? "" : `<b>${all.length} warnings</b>`;
  const rest = all.slice(show);
  return `<div class="notice warn warn-list">${head}
    <ul>${all.slice(0, show).map(item).join("")}</ul>
    ${rest.length ? `<details><summary>Show all ${all.length}</summary><ul class="warn-more">${rest.map(item).join("")}</ul></details>` : ""}</div>`;
}

export { warningList };
