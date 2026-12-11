import { prismaDiagram } from "../components/prisma_diagram.js";
import { quoteHtml } from "../components/tables.js";
import { $, esc, toast } from "../dom.js";

/* The synthesis, saved: each figure as a file of its own (SVG, PNG), and the
 * whole review (PRISMA flow, synthesis, narrative, tables) as one self-contained HTML report a reviewer can open,
 * print, attach or paste from.
 *
 * On the page a figure takes its colours from the theme's variables, which a
 * file on its own does not have, so an exported figure carries its own print
 * stylesheet: black on white, the accent the article's red. `exportableSvg` and
 * `reviewReport` are pure functions of what the page already holds, so the
 * files can be tested without a browser; only the saving needs one. */

/** The print styles an exported figure carries, one rule per class the plots draw with. */
const PRINT_CSS = `
  text { font-family: Arial, Helvetica, sans-serif; }
  .fp-h { font-size: 11.5px; font-weight: 700; fill: #333333; }
  .fp-study { font-size: 12.5px; fill: #111111; }
  .fp-link { fill: #6b0f14; }
  .fp-num { font-size: 11.5px; fill: #333333; font-family: "Courier New", monospace; }
  .fp-bold { font-weight: 700; fill: #111111; }
  .fp-ci { stroke: #444444; stroke-width: 1.4; }
  .fp-box, .fp-dot { fill: #6b0f14; stroke: #ffffff; stroke-width: 1.2; }
  .fp-diamond { fill: #2e7d32; stroke: #2e7d32; }
  .fp-pi { stroke: #2e7d32; stroke-width: 1.4; stroke-dasharray: 4 3; }
  .fp-null { stroke: #888888; stroke-width: 1; stroke-dasharray: 3 3; }
  .fp-median { stroke: #b26a00; stroke-width: 1.4; stroke-dasharray: 5 3; }
  .fp-axis, .roc-frame { stroke: #555555; stroke-width: 1; fill: none; }
  .fp-tick { font-size: 11px; fill: #555555; }`;

/** A figure's markup as a standalone SVG file: its namespace, its styles, a white ground. */
function exportableSvg(markup) {
  const withNs = markup.includes("xmlns=") ? markup : markup.replace(/^<svg\b/, '<svg xmlns="http://www.w3.org/2000/svg"');
  const viewBox = (withNs.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/) || []).slice(1).map(Number);
  const [w, h] = viewBox.length === 2 ? viewBox : [600, 400];
  const sized = withNs.replace(/^<svg\b/, `<svg width="${w}" height="${h}"`);
  return `<?xml version="1.0" encoding="UTF-8"?>\n${sized.replace(/(<svg\b[^>]*>)/,
    `$1<style>${PRINT_CSS}</style><rect width="100%" height="100%" fill="#ffffff"/>`)}`;
}

/** A name safe to save a file under. */
function figureFileName(name, extension) {
  // Letters, digits, _ and - only: a dot would let a name start "..", or look like an extension.
  const slug = String(name || "figure").normalize("NFKD").replace(/[^\w-]+/g, "-").replace(/-{2,}/g, "-")
    .replace(/^-+|-+$/g, "").slice(0, 80);
  return `${slug || "figure"}.${extension}`;
}

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a"); a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/** The figure drawn onto a canvas at twice its size, for a document that takes images, not SVG. */
function pngOf(svgText, scale = 2) {
  return new Promise((resolve, reject) => {
    const [w, h] = ((svgText.match(/width="([\d.]+)" height="([\d.]+)"/) || []).slice(1).map(Number));
    const image = new Image();
    const url = URL.createObjectURL(new Blob([svgText], { type: "image/svg+xml;charset=utf-8" }));
    image.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = Math.ceil((w || image.width) * scale); canvas.height = Math.ceil((h || image.height) * scale);
      const context = canvas.getContext("2d");
      context.fillStyle = "#ffffff"; context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("the figure could not be drawn as PNG"))), "image/png");
    };
    image.onerror = () => { URL.revokeObjectURL(url); reject(new Error("the figure could not be drawn as PNG")); };
    image.src = url;
  });
}

/** The two buttons under a figure. */
function figureTools(name) {
  return `<div class="fig-tools"><button type="button" class="btn-sm" data-download-figure="${esc(name)}" data-format="svg">Download SVG</button>
    <button type="button" class="btn-sm" data-download-figure="${esc(name)}" data-format="png">Download PNG</button></div>`;
}

async function downloadFigure(name, format) {
  const svg = [...document.querySelectorAll("svg[data-figure]")].find((el) => el.dataset.figure === name);
  if (!svg) return toast("That figure is not on the page any more", true);
  const text = exportableSvg(svg.outerHTML);
  try {
    if (format === "png") saveBlob(await pngOf(text), figureFileName(name, "png"));
    else saveBlob(new Blob([text], { type: "image/svg+xml;charset=utf-8" }), figureFileName(name, "svg"));
  } catch (err) { toast(err.message, true); }
}

/* ---------------------------------------------------------------- report */

const REPORT_CSS = `
  :root { --ink: #151515; --muted: #626262; --rule: #dedbd8; --accent: #6b0f14; --soft: #f7f1f1; }
  * { box-sizing: border-box; }
  body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: var(--ink); max-width: 980px; margin: 0 auto;
    padding: 2.5rem 1.25rem 4rem; line-height: 1.5; font-size: 15px; }
  header.cover { border-bottom: 3px solid var(--accent); padding-bottom: 1rem; margin-bottom: 1.5rem; }
  header.cover .kicker { text-transform: uppercase; letter-spacing: .12em; font-size: .75rem; color: var(--accent); font-weight: 700; }
  h1 { font-size: 1.9rem; line-height: 1.2; margin: .3rem 0 .6rem; }
  h2 { font-size: 1.3rem; margin: 2.4rem 0 .8rem; padding-bottom: .3rem; border-bottom: 1px solid var(--rule); color: var(--accent); }
  h3 { font-size: 1.05rem; margin: 1.6rem 0 .4rem; } h4 { font-size: .95rem; margin: 1.2rem 0 .3rem; }
  .muted { color: var(--muted); } .lead { font-size: 1.05rem; }
  .meta { display: flex; flex-wrap: wrap; gap: .4rem 1.5rem; color: var(--muted); font-size: .85rem; }
  nav.toc { background: var(--soft); border: 1px solid var(--rule); border-radius: 6px; padding: .8rem 1.2rem; margin: 1rem 0 0; }
  nav.toc b { font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }
  nav.toc ol { margin: .3rem 0 0; padding-left: 1.2rem; } nav.toc a { color: var(--accent); text-decoration: none; }
  .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .6rem; margin: 1rem 0; }
  .tile { border: 1px solid var(--rule); border-radius: 6px; padding: .6rem .8rem; background: var(--soft); }
  .tile .v { font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; } .tile .l { font-size: .78rem; color: var(--muted); }
  .figure { margin: 1rem 0; overflow-x: auto; text-align: center; page-break-inside: avoid; }
  .figure figcaption { font-size: .82rem; color: var(--muted); margin-top: .3rem; }
  table { border-collapse: collapse; width: 100%; margin: .6rem 0 1.2rem; font-size: .88rem; }
  th, td { border: 1px solid var(--rule); padding: .35rem .55rem; text-align: left; vertical-align: top; }
  th { background: var(--soft); } td.num { text-align: right; font-variant-numeric: tabular-nums; }
  tbody tr:nth-child(even) td { background: #fbfcfd; }
  .notice { border-left: 4px solid #b26a00; background: #fff7e8; padding: .5rem .8rem; margin: .8rem 0; border-radius: 0 5px 5px 0; }
  .notice.ok { border-left-color: #14713f; background: #e8f5ed; }
  svg { max-width: 100%; height: auto; }
  .c-cite { margin: .3rem 0 0; padding: .25rem .45rem; border-left: 3px solid #999; border-radius: 0 5px 5px 0;
    font-style: italic; font-size: .82rem; }
  .c-cite-found { border-left-color: #14713f; background: #e2f3e8; }
  .c-cite-not_found { border-left-color: #a81f16; background: #fbe7e5; }
  .c-cite-state { display: block; font-style: normal; font-size: .72rem; color: #555; }
  .c-cite-found .c-cite-state { color: #14713f; } .c-cite-not_found .c-cite-state { color: #a81f16; font-weight: 600; }
  .c-cite-text { cursor: default; }
  footer { margin-top: 3rem; padding-top: .6rem; border-top: 1px solid var(--rule); font-size: .8rem; color: var(--muted); }
  @media print { body { padding: 0; max-width: none; } h2 { page-break-after: avoid; } nav.toc { display: none; } }`;

const numText = (v) => (typeof v === "number" && Number.isFinite(v) ? String(+v.toFixed(3)) : "—");

function htmlTable(head, rows) {
  if (!rows.length) return "";
  return `<table><thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${
    rows.map((r) => `<tr>${r.map((c) => (c && typeof c === "object" && "html" in c ? `<td>${c.html}</td>`   // built and escaped here
      : `<td${typeof c === "number" ? ' class="num"' : ""}>${esc(typeof c === "number" ? numText(c) : c ?? "")}</td>`)).join("")}</tr>`).join("")}</tbody></table>`;
}

function comparisonHtml(table) {
  return `<h3>${esc(table.title)}</h3>${table.description ? `<p class="muted">${esc(table.description)}</p>` : ""}${htmlTable(
    table.columns.map((c) => c.label),
    table.rows.map((row) => table.columns.map((c) => {
      const value = (row.values || {})[c.key]; const flag = (row.flags || {})[c.key];
      const text = value === null || value === undefined ? (flag === "not_reported" ? "not reported" : "") : value;
      // The quote the value was taken from goes with it, as on the page.
      const quote = c.key === "study" ? "" : quoteHtml((row.evidence || {})[c.key], flag);
      return quote ? { html: `${esc(typeof text === "number" ? numText(text) : text)}${quote}` } : text;
    })))}`;
}

/** The results narrative as the page shows it: headings, paragraphs whose citations link, references. */
function narrativeHtml(narrative) {
  if (!narrative || !(narrative.sections || []).length) return "";
  const runs = (p) => (p || []).map((r) => (r.href ? `<a href="${esc(r.href)}">${esc(r.text)}</a>` : esc(r.text))).join("");
  const refs = narrative.references || [];
  return `<h2>Results — narrative draft</h2>${narrative.note ? `<p class="muted">${esc(narrative.note)}</p>` : ""}
    ${narrative.sections.map((sec) => `<h3>${esc(sec.heading)}</h3>${(sec.paragraphs || []).map((p) => `<p>${runs(p)}</p>`).join("")}`).join("")}
    ${refs.length ? `<h3>References</h3><ol>${refs.map((r) => `<li value="${esc(r.n)}">${esc(r.label)}. ${esc(r.title || "")}${
      r.journal ? `. <i>${esc(r.journal)}</i>` : ""}.${r.url ? ` <a href="${esc(r.url)}">${esc(r.url)}</a>` : ""}</li>`).join("")}</ol>` : ""}`;
}

const PRISMA_ROWS = [
  ["Records identified (all methods)", "records_identified"], ["— from databases", "identified_from_databases"],
  ["— from other methods", "identified_from_hand_search"], ["Duplicate records removed", "duplicate_occurrences"],
  ["Records after duplicates removed", "unique_records"], ["Records screened (title/abstract)", "records_screened"],
  ["Records excluded at title/abstract", "title_abstract_excluded"], ["Reports sought for retrieval", "records_requiring_full_text"],
  ["Reports not retrieved", "reports_not_retrieved"], ["Reports assessed for eligibility", "reports_assessed"],
  ["Reports excluded at full text", "reports_excluded"], ["Reports of included studies", "reports_included"],
  ["Studies included", "studies_included"]];

/** The PRISMA section: the flow diagram as drawn on the page, the counts behind it, and what was searched. */
function prismaSection(prisma, diagram) {
  if (!prisma) return "";
  const c = prisma.counts || {};
  const reasons = (obj) => Object.entries(obj || {}).map(([k, v]) => `${String(k).replace(/_/g, " ")}: ${v}`).join("; ");
  const why = { title_abstract_excluded: reasons(prisma.title_abstract_exclusion_reasons), reports_excluded: reasons(prisma.full_text_exclusion_reasons) };
  const errors = prisma.reconciliation_errors || [];
  const search = prisma.search || {};
  const tile = (key, text) => `<div class="tile"><div class="v">${esc(c[key] ?? "—")}</div><div class="l">${esc(text)}</div></div>`;
  return `<h2 id="prisma">PRISMA 2020 flow</h2>
    <div class="tiles">${tile("records_identified", "Records identified")}${tile("records_screened", "Screened")}${tile("reports_assessed", "Assessed for eligibility")}${tile("studies_included", "Studies included")}</div>
    ${errors.length ? `<div class="notice"><b>The counts do not reconcile.</b><br>${errors.map(esc).join("<br>")}</div>` : `<div class="notice ok">The flow counts reconcile.</div>`}
    ${diagram ? `<figure class="figure">${diagram}<figcaption>PRISMA 2020 flow diagram, as derived from the review's decisions.</figcaption></figure>` : ""}
    <h3>Flow counts</h3>
    ${htmlTable(["Item", "Count", "Note"], PRISMA_ROWS.map(([l, k]) => [l, c[k] === undefined ? "—" : String(c[k]), why[k] || ""]))}
    <h3>Search</h3>
    <p><b>Sources:</b> ${esc((search.sources || []).join(", ") || "—")}. <b>Date limits:</b> ${esc(search.dates ? `${search.dates.from || "…"} to ${search.dates.to || "…"}` : "—")}.</p>
    ${search.last_query ? `<p class="muted">Last query: <code>${esc(search.last_query)}</code></p>` : ""}`;
}

/** The whole review as one HTML document: question, PRISMA flow, results per outcome, narrative and tables.
 *
 * ``figures`` maps each synthesis figure's name to its markup and ``prismaDiagram`` is the flow
 * diagram's SVG; each goes in as a standalone SVG so the file needs nothing but itself. */
function reviewReport({ review = {}, metrics = {}, figures = {}, tables = [], narrative = null, prisma = null, prismaDiagram = "" }) {
  const sections = metrics.outcome_sections || [];
  const figure = (name) => (figures[name] ? `<div class="figure">${exportableSvg(figures[name]).replace(/^<\?xml[^>]*>\n/, "")}</div>` : "");
  const outcomes = sections.map((sec) => {
    const tabulated = (sec.tabulated || []).map((g) => [g.metric_label || g.metric, g.studies ?? "", (g.descriptive || {}).median,
      (g.descriptive || {}).min, (g.descriptive || {}).max, g.reason || ""]);
    const pairs = (sec.pairs || []).map((p) => [`${p.label || p.study_id}${p.analysis ? ` · ${p.analysis}` : ""}`, p.sensitivity, p.specificity]);
    const plotted = (sec.plotted || []).map((g) => {
      const name = `${(g.dimensions || {}).outcome || sec.outcome}-${(g.dimensions || {}).metric || g.metric}`;
      const p = g.pooled || {}; const d = g.descriptive || {};
      return `<h4>${esc(g.metric_label || g.metric)} <span class="muted">(${esc(g.studies ?? g.reports ?? "")} studies)</span></h4>
        <p>${g.pooled ? `Pooled ${esc(numText(p.estimate_natural))} (95% CI ${esc(numText((p.ci_natural || [])[0]))} to ${esc(numText((p.ci_natural || [])[1]))}), I² ${esc(numText(p.i2_percent))}%.`
          : `Median ${esc(numText(d.median))} (range ${esc(numText(d.min))} to ${esc(numText(d.max))}); not pooled: ${esc(g.reason || "")}`}</p>${figure(name)}`;
    }).join("");
    return `<h3>${esc(sec.outcome)}</h3>${sec.definition ? `<p class="muted">${esc(sec.definition)}</p>` : ""}
      <p>${esc(sec.studies || 0)} included stud${sec.studies === 1 ? "y" : "ies"} reported this outcome${sec.narrative ? `, ${esc(sec.narrative)} without a number` : ""}.</p>
      ${!sec.studies && !pairs.length && !tabulated.length ? "<p><b>No included study reported this outcome.</b></p>" : ""}
      ${pairs.length ? `<h4>Sensitivity and specificity</h4><p class="muted">Each study's pair, read together; not pooled (a joint, bivariate model is needed).</p>
        ${figure(`${sec.outcome}-sensitivity-specificity`)}${figure(`${sec.outcome}-roc-space`)}${htmlTable(["Study · analysis", "Sensitivity", "Specificity"], pairs)}` : ""}
      ${plotted}
      ${tabulated.length ? `<h4>Other results</h4>${htmlTable(["Metric", "Studies", "Median", "Min", "Max", "Why it is not pooled"], tabulated)}` : ""}`;
  }).join("");
  const additional = (metrics.additional_findings || []).map((f) => [f.label || f.study_id || f.report_id, f.outcome || f.read_as,
    f.metric_label || f.metric || "", typeof f.value === "number" ? f.value : "", f.reason]);
  const declared = metrics.declared_outcomes || [];
  const narrativeBlock = narrativeHtml(narrative);
  // Numbered in the order they appear, so the contents list and the headings cannot disagree.
  const parts = [
    ["scope", "Review question and scope", `${review.research_question ? `<p class="lead">${esc(review.research_question)}</p>` : ""}
      ${declared.length ? `<ul>${declared.map((d) => `<li><b>${esc(d.name)}</b>${d.definition ? ` — ${esc(d.definition)}` : ""}: ${esc(d.studies || 0)} stud${d.studies === 1 ? "y" : "ies"}</li>`).join("")}</ul>`
        : "<p>No outcomes were declared, so every outcome the included studies reported is shown.</p>"}
      ${metrics.decision_rationale ? `<p class="muted">${esc(metrics.decision_rationale)}</p>` : ""}`],
    prisma ? ["prisma", "PRISMA 2020 flow", prismaSection(prisma, prismaDiagram).replace(/^<h2[^>]*>.*?<\/h2>/, "")] : null,
    ["results", "Results by outcome", outcomes || "<p>The synthesis has no results yet.</p>"],
    additional.length ? ["additional", "Additional findings", `<p class="muted">Reported by the included studies but not synthesised, each with the reason.</p>
      ${htmlTable(["Study", "Outcome as reported", "Metric", "Value", "Why it is apart"], additional)}`] : null,
    narrativeBlock ? ["narrative", "Results narrative (draft)", narrativeBlock.replace(/^<h2>.*?<\/h2>/, "")] : null,
    tables.length ? ["tables", "Comparison tables", tables.map(comparisonHtml).join("")] : null,
  ].filter(Boolean);
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(`Systematic review report — ${review.title || "review"}`)}</title>
<style>${REPORT_CSS}</style></head><body>
<header class="cover"><div class="kicker">Systematic review report</div>
<h1>${esc(review.title || "Untitled review")}</h1>
<div class="meta"><span>Generated ${esc(new Date().toISOString().slice(0, 10))}</span>${review.review_id ? `<span>Review ${esc(review.review_id)}</span>` : ""}</div>
<nav class="toc"><b>Contents</b><ol>${parts.map(([id, title]) => `<li><a href="#${id}">${esc(title)}</a></li>`).join("")}</ol></nav></header>
${parts.map(([id, title, html], i) => `<section id="${id}"><h2>${i + 1}. ${esc(title)}</h2>${html}</section>`).join("\n")}
<footer>Generated from the review's recorded decisions and extracted results as they stood; every number is traceable to its study in the workspace.</footer>
</body></html>`;
}

/** Every figure on the page, by name, for the report. */
function pageFigures() {
  const figures = {};
  document.querySelectorAll("svg[data-figure]").forEach((el) => { figures[el.dataset.figure] = el.outerHTML; });
  return figures;
}

function downloadReport(input) {
  saveBlob(new Blob([reviewReport({ ...input, figures: { ...pageFigures(), ...(input.figures || {}) } })], { type: "text/html;charset=utf-8" }),
    figureFileName(`report-${(input.review || {}).review_id || "review"}`, "html"));
}

/** One listener for every figure button, wherever the page draws one. */
function bindFigureDownloads(root = document) {
  root.querySelectorAll("[data-download-figure]").forEach((button) => (button.onclick = () =>
    downloadFigure(button.dataset.downloadFigure, button.dataset.format)));
}

export { PRINT_CSS, bindFigureDownloads, downloadReport, exportableSvg, figureFileName, figureTools, reviewReport };
