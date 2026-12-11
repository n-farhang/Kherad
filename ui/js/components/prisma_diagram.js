import { $, esc, n, label, toast } from "../dom.js";
import { app } from "../state.js";

/* The PRISMA 2020 flow diagram, drawn as an SVG from the counts the server
 * derived (GET /api/prisma). Nothing here computes a review fact: every number
 * on the figure is one the counts table beside it also shows.
 *
 * The figure follows the PRISMA 2020 template: three bands down the left
 * (Identification, Screening, Included), the main sequence of boxes in the
 * middle, and the exclusion boxes to the right with their reason breakdowns.
 * Colours are fixed rather than taken from the page theme so the file a
 * reviewer downloads looks the same in a manuscript as it did on screen, and
 * each band is a distinct tint that still separates in greyscale.
 *
 * `prismaLayout` and `prismaDiagram` are pure functions of the payload so
 * they can be tested without a browser; `bindPrismaDiagram` wires the two
 * download buttons after `viewPrisma` has rendered. */

const W = 780;
const TOP = 14;
const GAP = 28;                      // between rows of boxes
const PAD = 11;                      // inside a box
const FS = 12.5;                     // body font size
const LH = 17;                       // line height at that size
const INDENT = 14;                   // a reason line under its heading
const FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif";
const INK = "#1f2937";
const LINE = "#374151";
const STRIP = { x: 0, w: 36, fs: 11, spacing: ".06em" };
// A band strip must be tall enough for its rotated label. A band whose rows
// are shorter than that is stretched, and everything below it moves down.
const stripMinHeight = (title) => Math.ceil(title.length * STRIP.fs * 0.74) + 24;
const MAIN = { x: 60, w: 336 };
const SIDE = { x: 458, w: 308 };
const BANDS = {
  identification: { title: "Identification", fill: "#e3ecf8", stroke: "#3d6ba8" },
  screening:      { title: "Screening",      fill: "#fcf3de", stroke: "#b17d1c" },
  included:       { title: "Included",       fill: "#dff0e3", stroke: "#2e7d47" },
};

// Greedy wrap on a character budget. SVG has no line wrapping of its own, and
// a character count at a known font size is close enough for a figure whose
// longest line is "Reports assessed for eligibility".
function wrapText(text, maxChars) {
  const words = String(text ?? "").split(/\s+/).filter(Boolean);
  const lines = []; let current = "";
  for (const word of words) {
    const next = current ? `${current} ${word}` : word;
    if (next.length > maxChars && current) { lines.push(current); current = word; } else current = next;
  }
  if (current) lines.push(current);
  return lines.length ? lines : [""];
}

// A count the derivation did not emit is a zero in flow terms, not unknown.
const num = (v) => (v === null || v === undefined ? 0 : v);
const nOf = (v) => `(n = ${num(v)})`;
const sentence = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/** The rows of the template, top to bottom: which band each sits in, what the
 * main box says and, where the template has one, what the exclusion box says.
 * A line is `{ t, b, indent }`: text, bold, and whether it sits under a heading.
 *
 * One path. Records identified by other methods -- hand search, citation
 * chasing, a paper the reviewer uploaded -- are screened, sought and assessed
 * like the database records, so they are counted in the same boxes, and the
 * identification box says where the records came from: "Records identified
 * from: Databases (n = ..), Other methods (n = ..)". This departs from the
 * PRISMA 2020 template for new reviews that searched other sources, which gives
 * other methods a second column; the report's methods say so. */
function prismaRows(p) {
  const c = p.counts || {};
  const reasons = (obj) => Object.entries(obj || {}).filter(([, v]) => v).map(([k, v]) => ({ t: `${sentence(label(k))} ${nOf(v)}`, indent: true }));
  const awaitingLines = (n) => (n ? [{ t: "Reports awaiting classification", b: true }, { t: nOf(n) }] : []);
  // Mid-review only: records no one has screened yet and reports retrieved but not yet
  // assessed, so every step of a flow drawn before the review ends still adds up.
  const pendingLines = (heading, n) => (n ? [{ t: heading, b: true }, { t: nOf(n) }] : []);
  return [
    { band: "identification",
      main: [{ t: "Records identified from:", b: true }, { t: `Databases ${nOf(c.identified_from_databases)}`, indent: true },
             { t: `Other methods ${nOf(c.identified_from_hand_search)}`, indent: true }],
      side: [{ t: "Records removed before screening:", b: true },
             { t: `Duplicate records removed ${nOf(c.duplicate_occurrences)}`, indent: true }] },
    { band: "screening", main: [{ t: "Records screened", b: true }, { t: nOf(c.records_screened) }],
      side: [{ t: "Records excluded", b: true }, { t: nOf(c.title_abstract_excluded) }, ...reasons(p.title_abstract_exclusion_reasons),
             ...pendingLines("Records not yet screened", c.records_awaiting_screening)] },
    { band: "screening", main: [{ t: "Reports sought for retrieval", b: true }, { t: nOf(c.records_requiring_full_text) }],
      side: [{ t: "Reports not retrieved", b: true }, { t: nOf(c.reports_not_retrieved) },
             ...pendingLines("Reports not yet assessed", c.reports_awaiting_assessment)] },
    { band: "screening", main: [{ t: "Reports assessed for eligibility", b: true }, { t: nOf(c.reports_assessed) }],
      // Read, not settled: neither excluded nor included (Cochrane's "awaiting classification").
      side: [{ t: "Reports excluded", b: true }, { t: nOf(c.reports_excluded) }, ...reasons(p.full_text_exclusion_reasons),
             ...awaitingLines(c.reports_awaiting_classification)] },
    { band: "included", main: [{ t: "Studies included in review", b: true }, { t: nOf(c.studies_included) },
                               { t: "Reports of included studies", b: true }, { t: nOf(c.reports_included) }] },
  ];
}

// Break a box's lines on the box width; returns the visual lines with their
// x offset and weight, which is what the renderer draws.
function layoutLines(lines, width) {
  const out = [];
  for (const line of lines) {
    const indent = line.indent ? INDENT : 0;
    const budget = Math.floor((width - 2 * PAD - indent) / (FS * 0.52));
    for (const t of wrapText(line.t, budget)) out.push({ t, b: !!line.b, x: indent });
  }
  return out;
}

/** Positions for every box, arrow and band strip. Pure; no DOM. */
function prismaLayout(p) {
  const rows = prismaRows(p || {});
  const cols = { main: MAIN, side: SIDE };
  const width = W;
  const boxes = []; const arrows = []; const bands = [];
  let y = TOP; let previous = null;
  for (const row of rows) {
    const make = (kind, lines) => {
      const box = { kind, column: kind, band: row.band, x: cols[kind].x, y, w: cols[kind].w,
        lines: layoutLines(lines, cols[kind].w) };
      box.h = 2 * PAD + box.lines.length * LH;
      boxes.push(box);
      return box;
    };
    const main = make("main", row.main);
    let rowH = main.h;
    const pair = (left, rightKind, rightLines) => {
      const right = make(rightKind, rightLines);
      rowH = Math.max(rowH, right.h);
      const ay = y + Math.min(left.h, right.h) / 2;
      arrows.push({ x1: left.x + left.w, y1: ay, x2: right.x, y2: ay });
    };
    if (row.side) pair(main, "side", row.side);
    if (previous) arrows.push({ x1: previous.x + previous.w / 2, y1: previous.y + previous.h, x2: main.x + main.w / 2, y2: y });
    const band = bands[bands.length - 1];
    if (band && band.key === row.band) band.h = y + rowH - band.y;
    else bands.push({ key: row.band, ...BANDS[row.band], x: STRIP.x, y, w: STRIP.w, h: rowH });
    previous = main;
    y += rowH + GAP;
  }
  let height = y - GAP + TOP;
  for (const band of bands) {
    const delta = stripMinHeight(band.title.toUpperCase()) - band.h;
    if (delta <= 0) continue;
    const bottom = band.y + band.h;
    band.h += delta; height += delta;
    for (const b of boxes) if (b.y > bottom) b.y += delta;
    for (const b of bands) if (b.y > bottom) b.y += delta;
    for (const a of arrows) { if (a.y1 > bottom) a.y1 += delta; if (a.y2 > bottom) a.y2 += delta; }
  }
  return { width, height, bands, boxes, arrows };
}

function renderBox(box) {
  const band = BANDS[box.band];
  const fill = box.kind === "main" ? band.fill : "#ffffff";
  const dash = box.kind === "side" ? ` stroke-dasharray="5 3"` : "";
  const text = box.lines.map((l, i) => `<tspan x="${box.x + PAD + l.x}" dy="${i ? LH : 0}"${l.b ? ` font-weight="700"` : ""}>${esc(l.t)}</tspan>`).join("");
  return `<rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" rx="4" fill="${fill}" stroke="${band.stroke}" stroke-width="1.3"${dash}/>
  <text x="${box.x + PAD}" y="${box.y + PAD + FS}" fill="${INK}">${text}</text>`;
}

function renderBand(band) {
  const cx = band.x + band.w / 2; const cy = band.y + band.h / 2;
  return `<rect x="${band.x}" y="${band.y}" width="${band.w}" height="${band.h}" rx="4" fill="${band.stroke}"/>
  <text x="${cx}" y="${cy}" fill="#ffffff" font-weight="700" font-size="${STRIP.fs}" letter-spacing="${STRIP.spacing}" text-anchor="middle" dominant-baseline="central" transform="rotate(-90 ${cx} ${cy})">${esc(band.title.toUpperCase())}</text>`;
}

const renderArrow = (a) => `<path d="M${a.x1} ${a.y1} L${a.x2} ${a.y2}" stroke="${LINE}" stroke-width="1.3" fill="none" marker-end="url(#prisma-arrowhead)"/>`;

/** The whole figure as standalone SVG markup: it carries its own size, fonts
 * and colours, so the same string is what the page shows and what downloads. */
function prismaDiagram(p) {
  const l = prismaLayout(p);
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${l.width} ${l.height}" width="${l.width}" height="${l.height}" role="img" aria-label="PRISMA 2020 flow diagram" font-family="${FONT}" font-size="${FS}">
<defs><marker id="prisma-arrowhead" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="${LINE}"/></marker></defs>
<rect width="${l.width}" height="${l.height}" fill="#ffffff"/>
${l.bands.map(renderBand).join("\n")}
${l.arrows.map(renderArrow).join("\n")}
${l.boxes.map(renderBox).join("\n")}
</svg>`;
}

// --- downloads: nothing leaves the browser; the file is built from the same
// markup the page is showing.

const fileName = (ext) => `${app.reviewId || "review"}-prisma-2020-flow.${ext}`;

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a"); a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function downloadSvg(svg) {
  saveBlob(new Blob([`<?xml version="1.0" encoding="UTF-8"?>\n${svg}`], { type: "image/svg+xml;charset=utf-8" }), fileName("svg"));
}

// Rasterised at three times the drawn size, which is print resolution for a
// figure this wide. The SVG is loaded into an <img> and painted on a canvas;
// that is the one way a browser converts vector to bitmap without a server.
function downloadPng(svg, width, height, scale = 3) {
  const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }));
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    URL.revokeObjectURL(url);
    canvas.toBlob((blob) => (blob ? saveBlob(blob, fileName("png")) : toast("PNG export failed", true)), "image/png");
  };
  img.onerror = () => { URL.revokeObjectURL(url); toast("PNG export failed", true); };
  img.src = url;
}

/** Wire the download buttons under whatever `viewPrisma` just rendered. */
function bindPrismaDiagram() {
  const root = $("[data-prisma-figure]");
  if (!root || !app.prisma) return;
  const svgBtn = $("[data-prisma-download='svg']"); const pngBtn = $("[data-prisma-download='png']");
  if (svgBtn) svgBtn.onclick = () => downloadSvg(prismaDiagram(app.prisma));
  if (pngBtn) pngBtn.onclick = () => { const l = prismaLayout(app.prisma); downloadPng(prismaDiagram(app.prisma), l.width, l.height); };
}

export { wrapText, prismaRows, prismaLayout, prismaDiagram, bindPrismaDiagram };
