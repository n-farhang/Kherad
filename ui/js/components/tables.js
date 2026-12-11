import { $, esc, label, toast, badge } from "../dom.js";
import { app } from "../state.js";

/* The comparison tables the synthesis is read through, as the server built
 * them (GET /api/synthesis/tables), rendered with the evidence behind every
 * cell a hover away, and downloadable as CSV in the browser. `tableCsv` is a
 * pure function so the file a reviewer saves can be tested without a page. */

const FLAG_TEXT = { not_reported: "not reported", unverified: "quote not found in the document",
  not_unified: "shown as reported: it could not be put on the column's scale" };

function cellText(value) {
  if (value === null || value === undefined) return "";
  return typeof value === "number" ? String(value) : String(value);
}

// RFC 4180: quote when the value holds a comma, a quote or a line break, and
// double the quotes. A UTF-8 byte order mark first, so Excel reads accents.
function csvField(value) {
  const text = cellText(value);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** One table as CSV: a header row, then one line per row, flags spelled out.
 *
 * A column whose values were taken from quotes is followed by two more: the
 * quote itself, and whether it was found in the source. The number stays a
 * number in its own column, so the file still sorts and sums in a spreadsheet. */
function tableCsv(table) {
  const quoted = new Set(table.columns.filter((c) => c.key !== "study"
    && table.rows.some((row) => ((row.evidence || {})[c.key] || {}).span)).map((c) => c.key));
  const head = table.columns.flatMap((c) => (quoted.has(c.key)
    ? [c.label, `${c.label} — quote`, `${c.label} — quote in source`] : [c.label])).map(csvField).join(",");
  const lines = table.rows.map((row) => table.columns.flatMap((c) => {
    const flag = (row.flags || {})[c.key];
    const value = (row.values || {})[c.key];
    const cell = flag === "not_reported" && (value === null || value === undefined) ? csvField("not reported")
      : flag === "not_unified" ? csvField(`${cellText(value)} [as reported]`)
      : csvField(flag === "unverified" ? `${cellText(value)} [unverified]` : value);
    if (!quoted.has(c.key)) return [cell];
    const e = (row.evidence || {})[c.key];
    const standing = quoteStanding(e, flag);
    return [cell, csvField(e && e.span ? e.span : ""), csvField(standing ? STANDING_TEXT[standing] : "")];
  }).join(","));
  return [head, ...lines].join("\r\n") + "\r\n";
}

/** Every table in one file, each under its title, separated by a blank line. */
function allTablesCsv(payload) {
  return payload.tables.map((t) => `${csvField(t.title)}\r\n${tableCsv(t)}`).join("\r\n");
}

function evidenceTitle(e) {
  if (!e) return "";
  const parts = [];
  if (e.span) parts.push(`“${e.span}”`);
  if (e.location) parts.push(e.location);
  if (e.rationale) parts.push(e.rationale);
  // A metric put on its column's scale: what the paper said, and how it was converted.
  if (e.transformation && e.transformation !== "as reported") parts.push(`reported ${e.reported}; ${e.transformation}`);
  (e.assumptions || []).forEach((a) => parts.push(a));
  if (e.confidence !== undefined && e.confidence !== null) parts.push(`confidence ${e.confidence}`);
  if (e.adjudicated) parts.push("adjudicated by the reviewer");
  if (e.chosen) parts.push("chosen from the options the form lists, not quoted from the paper");
  if (e.verified === false) parts.push("quote not found in the document");
  return parts.join(" — ");
}

//: Past this many characters a cell is clamped to a few lines; the whole text is a hover away.
const CLAMP_AT = 90;

function cellHtml(row, col, wide) {
  const value = (row.values || {})[col.key]; const flag = (row.flags || {})[col.key]; const e = (row.evidence || {})[col.key];
  const cls = [wide ? "c-wide" : ""];
  if (flag === "not_reported" && (value === null || value === undefined)) {
    return `<td class="${cls.join(" ")}"><span class="nr-chip">${esc(FLAG_TEXT.not_reported)}</span></td>`;
  }
  // The study, named as a reader cites it and linked to the paper; its report
  // identifiers stay in the download and in the hover.
  if (col.key === "study" && e && (e.href || e.reports)) {
    const reports = e.reports || [];
    const name = e.href ? `<a href="${esc(e.href)}" target="_blank" rel="noopener noreferrer">${esc(cellText(value))}</a>` : esc(cellText(value));
    return `<th scope="row" class="c-study" title="${esc(reports.join("; "))}">${name}${reports.length > 1
      ? `<span class="c-sub">${esc(reports.length)} reports</span>` : ""}</th>`;
  }
  const text = cellText(value);
  const title = [text.length > CLAMP_AT ? text : "", evidenceTitle(e)].filter(Boolean).join(" — ");
  const mark = flag === "unverified" ? ` <span class="badge j-high" title="${esc(FLAG_TEXT.unverified)}">unverified</span>`
    : flag === "not_unified" ? ` <span class="badge j-unclear" title="${esc(FLAG_TEXT.not_unified)}">as reported</span>` : "";
  if (/^(low|high|unclear|some_concerns|moderate|serious|critical)$/.test(String(value))) cls.push(`j-${esc(value)}`);
  if (typeof value === "number") cls.push("c-num");
  const body = text.length > CLAMP_AT ? `<span class="c-clamp">${esc(text)}</span>` : esc(text);
  return `<td class="${cls.filter(Boolean).join(" ")}"${title ? ` title="${esc(title)}"` : ""}>${body}${mark}${quoteHtml(e, flag)}</td>`;
}

/** Whether a quote was found in its source: "found", "not_found", or "unchecked" where nothing says. */
function quoteStanding(e, flag) {
  if (!e || !e.span) return null;
  if (e.verified === false || flag === "unverified") return "not_found";
  return e.verified === true ? "found" : "unchecked";
}

const STANDING_TEXT = { found: "found in the source", not_found: "not found in the source", unchecked: "not checked against the source" };

/** The quote a value was taken from, shown with it: coloured by whether it was found in the paper. */
function quoteHtml(e, flag) {
  const standing = quoteStanding(e, flag);
  if (!standing) return "";
  const span = String(e.span);
  const label = `<span class="c-cite-state">${standing === "found" ? "✓" : standing === "not_found" ? "✗" : "?"} ${esc(STANDING_TEXT[standing])}</span>`;
  // Clamped to three lines on the page; the whole quote is a click (or Enter) away,
  // and always whole in the downloads.
  const text = `<span class="c-cite-text" role="button" tabindex="0" aria-expanded="false" title="Show the whole quote">“${esc(span)}”</span>`;
  return `<blockquote class="c-cite c-cite-${standing}">${text}${label}</blockquote>`;
}

/** A column is wide when its cells are prose rather than values. */
function wideColumns(table, shown) {
  const wide = new Set();
  shown.forEach((c) => {
    const lengths = table.rows.map((r) => cellText((r.values || {})[c.key]).length);
    const mean = lengths.reduce((a, b) => a + b, 0) / (lengths.length || 1);
    if (mean > 40) wide.add(c.key);
  });
  return wide;
}

/** One table as a card with its download button. */
function comparisonTable(table) {
  const shown = table.columns.filter((c) => !c.download_only);
  const wide = wideColumns(table, shown);
  const rows = table.rows.map((row) => `<tr>${shown.map((c) => cellHtml(row, c, wide.has(c.key))).join("")}</tr>`).join("");
  return `<div class="card comparison" data-table="${esc(table.key)}">
    <div class="card-head"><h3>${esc(table.title)} <span class="muted comparison-count">${esc(table.rows.length)}</span></h3>
      <button type="button" class="btn btn-sm" data-download-table="${esc(table.key)}" ${table.rows.length ? "" : "disabled"}>Download CSV</button></div>
    <p class="muted comparison-desc">${esc(table.description)}</p>
    ${table.rows.length ? `<div class="table-wrap comparison-wrap"><table class="comparison-table"><thead><tr>${shown.map((c, i) => `<th scope="col"${i === 0 ? ' class="c-first"' : ""}${wide.has(c.key) ? ' data-wide=""' : ""}>${esc(c.label)}</th>`).join("")}</tr></thead>
      <tbody>${rows}</tbody></table></div>
      <small class="muted">Each value shows the quote it was taken from, green where it was found in the paper and red where it was not. Hover a cell for where in the paper, and for text too long to show. The download carries every quote beside its value, and each study's report IDs and link.</small>`
      : `<p class="empty">Nothing to show yet.</p>`}</div>`;
}

/** Every table, with the one button that saves them all. */
function comparisonTables(payload) {
  if (!payload) return "";
  return `<div class="card"><div class="card-head"><h2>Comparison tables</h2>
      <button type="button" class="btn btn-sm btn-primary" data-download-table="all">Download all tables</button></div>
    <p class="muted">${esc(payload.studies)} included stud${payload.studies === 1 ? "y" : "ies"}. Built from the extraction, the risk-of-bias assessments and the synthesis groups as they stand now; the download is the table shown.</p></div>
    ${payload.tables.map(comparisonTable).join("")}`;
}

function saveText(text, name) {
  const url = URL.createObjectURL(new Blob(["﻿" + text], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a"); a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/** The risk-of-bias tables, one per instrument, with the button that saves them all. */
function riskOfBiasTables(payload) {
  if (!payload) return "";
  if (!payload.tables.length) return `<div class="card"><h3>Risk-of-bias tables</h3><p class="empty">No report has been assessed yet.</p></div>`;
  return `<div class="card"><div class="card-head"><h2>Risk-of-bias tables</h2>
      <button type="button" class="btn btn-sm btn-primary" data-download-table="all">Download all tables</button></div>
    <p class="muted">One table per instrument the protocol selected. Every report is assessed under every selected
      instrument, each on its own domains; a report a reviewer limited to one instrument is listed as not applicable
      in the others.</p></div>
    ${payload.tables.map(comparisonTable).join("")}`;
}

/** Wire the download buttons under the tables just rendered from ``payload``. */
function bindComparisonTables(payload = app.synthesisTables, allName = "comparison-tables") {
  if (!payload) return;
  const stem = `${payload.review_id || app.reviewId || "review"}`;
  document.querySelectorAll("[data-download-table]").forEach((b) => (b.onclick = () => {
    const key = b.dataset.downloadTable;
    if (key === "all") { saveText(allTablesCsv(payload), `${stem}-${allName}.csv`); toast("All tables saved as CSV"); return; }
    const table = payload.tables.find((t) => t.key === key);
    if (!table) return;
    saveText(tableCsv(table), `${stem}-${key}.csv`); toast(`${label(table.title)} saved as CSV`);
  }));
  if (!$("[data-download-table]")) return;
}

// One delegated listener, registered once when the module loads: a quote opens
// and closes in place, on every table the page draws, without each table
// binding its own.
function toggleQuote(target) {
  const open = !target.classList.contains("is-open");
  target.classList.toggle("is-open", open);
  target.setAttribute("aria-expanded", String(open));
}
if (typeof document !== "undefined" && document.addEventListener) {
  document.addEventListener("click", (event) => {
    const quote = event.target && event.target.closest ? event.target.closest(".c-cite-text") : null;
    if (quote) toggleQuote(quote);
  });
  document.addEventListener("keydown", (event) => {
    const quote = event.target && event.target.classList && event.target.classList.contains("c-cite-text") ? event.target : null;
    if (quote && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); toggleQuote(quote); }
  });
}

export { tableCsv, allTablesCsv, csvField, comparisonTable, comparisonTables, quoteHtml, quoteStanding, riskOfBiasTables, bindComparisonTables };
