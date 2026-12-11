import { $, esc, n } from "../dom.js";

/* The rows of a report's extraction: one table for each group of fields that repeats.
 *
 * A paper that estimates six parameters gives six rows of one group. They were stored
 * beside the fields and shown nowhere, so a reviewer signed off an extraction without
 * seeing most of what it held. A cell is either quoted from the paper, and its quote is
 * checked against it, or chosen from the options the form lists, and is marked as such:
 * a chosen value is a reading of the paper, not a quotation from it.
 */

const present = (value) => value !== null && value !== undefined && value !== "";

function cellHtml(cell) {
  if (!cell || !present(cell.value)) return `<span class="muted">—</span>`;
  const value = `${esc(cell.value)}${present(cell.units) ? ` ${esc(cell.units)}` : ""}`;
  if (cell.coded) return `${value} <span class="row-mark" title="Chosen from the options the form lists">chosen</span>`;
  return cell.verification && cell.verification.valid === false
    ? `${value} <span class="ground bad">✗ quote not found</span>` : value;
}

/** The distinct sentences a row's cells were quoted from, in the order they appear. */
function rowQuotes(row) {
  const seen = [];
  for (const cell of Object.values(row)) {
    const quote = cell && !cell.coded && cell.evidence_span;
    if (quote && !seen.includes(quote)) seen.push(quote);
  }
  return seen;
}

/** The fields of a group in the form's order, then any a row holds that the form no longer names. */
function columnsOf(rows, fields) {
  const held = [];
  for (const row of rows) for (const name of Object.keys(row)) if (!held.includes(name)) held.push(name);
  return (fields || []).filter((name) => held.includes(name)).concat(held.filter((name) => !(fields || []).includes(name)));
}

function groupTable(name, rows, fields) {
  const columns = columnsOf(rows, fields);
  return `<div class="card-head"><h4>${esc(name)}</h4><span class="muted">${esc(n(rows.length))} row${rows.length === 1 ? "" : "s"}</span></div>
    <div class="table-wrap"><table class="phase-table"><thead><tr><th>#</th>${columns.map((c) => `<th>${esc(c)}</th>`).join("")}<th>Quoted from</th></tr></thead><tbody>
    ${rows.map((row, i) => `<tr><td class="num">${i + 1}</td>${columns.map((c) => `<td>${cellHtml(row[c])}</td>`).join("")}
      <td>${rowQuotes(row).map((q) => `<i class="phase-note">${esc(q)}</i>`).join("<br>") || `<span class="muted">no quote</span>`}</td></tr>`).join("")}
    </tbody></table></div>`;
}

/** Every group of the extraction that has rows; ``groups`` is the form's, for the column order. */
function rowTables(extraction, groups) {
  const rows = (extraction || {}).rows || {};
  return Object.keys(rows).filter((name) => (rows[name] || []).length)
    .map((name) => groupTable(name, rows[name], (groups || {})[name])).join("");
}

/** How many rows an extraction holds, for the line above the tables. */
function rowTotal(extraction) {
  return Object.values((extraction || {}).rows || {}).reduce((sum, rows) => sum + (rows || []).length, 0);
}

export { rowTables, rowTotal };
