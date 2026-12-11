import { figureTools } from "../components/figure_export.js";
import { fold } from "../components/tabs.js";
import { $, esc, n, label, pill } from "../dom.js";

/* The synthesis, drawn: a card per outcome-and-metric group with its headline
 * number, and a forest plot of the studies behind it. Everything plotted is
 * what the server derived (domain/derivations/stages/synthesis.py); this file
 * only places it. Colours come from the theme's tokens, so the plots follow
 * light and dark mode. */

const num = (v) => {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
};
const span = (pair) => (Array.isArray(pair) && pair.length === 2 ? `${num(pair[0])} to ${num(pair[1])}` : "—");
const clip = (text, n) => (text.length > n ? `${text.slice(0, n - 1)}…` : text);

/* Nice tick values across [lo, hi] on the scale drawn. */
function ticks(lo, hi, log) {
  if (log) {
    const decades = (hi - lo) / Math.LN10;
    // Over about two decades, powers of ten; within them, the familiar 1-2-5 steps.
    const candidates = decades > 2
      ? Array.from({ length: Math.ceil(hi / Math.LN10) - Math.floor(lo / Math.LN10) + 1 }, (_, i) => 10 ** (Math.floor(lo / Math.LN10) + i))
      : [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 4, 5, 10, 20, 50, 100, 200, 500, 1000];
    let inside = candidates.filter((c) => Math.log(c) >= lo && Math.log(c) <= hi);
    while (inside.length > 6) inside = inside.filter((_, i) => i % 2 === 0);
    return inside;
  }
  const raw = (hi - lo) / 5;
  const mag = 10 ** Math.floor(Math.log10(raw || 1));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) out.push(+t.toFixed(10));
  return out;
}

/** A forest plot of one group: studies as weighted squares (or dots, when
 * described), the pooled diamond and prediction interval, the no-effect line. */
function forestPlot(g) {
  const rows = g.rows || [];
  if (!rows.length) return "";
  const log = g.pooling_scale === "log";
  const f = (v) => (log ? Math.log(v) : v);
  const p = g.pooled;
  const values = [];
  rows.forEach((r) => { values.push(r.value); if (r.interval) values.push(...r.interval); });
  // The axis spans the studies, the confidence interval and the no-effect line.
  // A prediction interval can run to astronomical values on a log axis (a
  // diagnostic odds ratio's reached 3.5e7); it is drawn clipped at the edge
  // rather than allowed to shrink every study into one pixel.
  if (p) values.push(...(p.ci_natural || []));
  if (typeof g.null === "number") values.push(g.null);
  const finite = values.filter((v) => typeof v === "number" && Number.isFinite(v) && (!log || v > 0)).map(f);
  let lo = Math.min(...finite); let hi = Math.max(...finite);
  if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  // Sized for the card it sits in (about 520px), so a viewBox unit is close to a pixel and the type stays legible.
  const W = 560; const L = 150; const R = 360; const rowH = 26; const top = 30;
  const n = rows.length + (p ? 2 : 1);
  const H = top + n * rowH + 38;
  const x = (v) => L + ((f(v) - lo) / (hi - lo)) * (R - L);
  const maxW = Math.max(...rows.map((r) => r.weight || 0), 1);
  const described = !p;
  let svg = `<text x="8" y="16" class="fp-h">Study</text><text x="${(L + R) / 2}" y="16" class="fp-h" text-anchor="middle">${esc(clip((g.metric_label || "").split(" / ")[0], 24))}${log ? " (log scale)" : ""}</text>
    <text x="${R + 12}" y="16" class="fp-h">Estimate [95% CI]</text>${p ? `<text x="${W - 8}" y="16" class="fp-h" text-anchor="end">Weight</text>` : ""}`;
  if (typeof g.null === "number" && f(g.null) >= lo && f(g.null) <= hi) {
    svg += `<line x1="${x(g.null)}" x2="${x(g.null)}" y1="${top - 6}" y2="${top + n * rowH}" class="fp-null"/>`;
  }
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    const name = esc(clip(r.label || r.study_id || "", 22));
    svg += r.url ? `<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer"><text x="8" y="${y + 4}" class="fp-study fp-link">${name}<title>${esc(r.label || "")}</title></text></a>`
      : `<text x="8" y="${y + 4}" class="fp-study">${name}<title>${esc(r.label || "")}</title></text>`;
    if (r.interval && (!log || r.interval[0] > 0)) {
      const a = Math.max(L, Math.min(R, x(r.interval[0]))); const b = Math.max(L, Math.min(R, x(r.interval[1])));
      svg += `<line x1="${a}" x2="${b}" y1="${y}" y2="${y}" class="fp-ci"/>`;
    }
    const cx = x(r.value);
    if (described || !r.weight) svg += `<circle cx="${cx}" cy="${y}" r="4.2" class="fp-dot"/>`;
    else { const s = 4 + 9 * Math.sqrt(r.weight / maxW); svg += `<rect x="${cx - s / 2}" y="${y - s / 2}" width="${s}" height="${s}" class="fp-box"/>`; }
    svg += `<text x="${R + 12}" y="${y + 4}" class="fp-num">${esc(num(r.value))}${r.interval ? ` [${esc(num(r.interval[0]))}, ${esc(num(r.interval[1]))}]` : ""}</text>`;
    if (p && r.weight) svg += `<text x="${W - 8}" y="${y + 4}" class="fp-num" text-anchor="end">${esc(r.weight.toFixed(1))}%</text>`;
  });
  const yP = top + rows.length * rowH + rowH / 2 + 6;
  if (p && p.ci_natural) {
    const [a, b] = p.ci_natural.map(x); const c = x(p.estimate_natural);
    if (p.prediction_interval_natural) {
      const [pa, pb] = p.prediction_interval_natural.map((v) => Math.max(L, Math.min(R, x(v))));
      svg += `<line x1="${pa}" x2="${pb}" y1="${yP}" y2="${yP}" class="fp-pi"/><line x1="${pa}" x2="${pa}" y1="${yP - 4}" y2="${yP + 4}" class="fp-pi"/><line x1="${pb}" x2="${pb}" y1="${yP - 4}" y2="${yP + 4}" class="fp-pi"/>`;
    }
    svg += `<polygon points="${a},${yP} ${c},${yP - 8} ${b},${yP} ${c},${yP + 8}" class="fp-diamond"/>
      <text x="8" y="${yP + 4}" class="fp-study fp-bold">Pooled (${esc(p.k)} studies)</text>
      <text x="${R + 12}" y="${yP + 4}" class="fp-num fp-bold">${esc(num(p.estimate_natural))} [${esc(num(p.ci_natural[0]))}, ${esc(num(p.ci_natural[1]))}]</text>`;
  } else if (g.descriptive && typeof g.descriptive.median === "number") {
    const m = x(g.descriptive.median);
    svg += `<line x1="${m}" x2="${m}" y1="${top - 6}" y2="${top + rows.length * rowH}" class="fp-median"/>
      <text x="8" y="${yP + 4}" class="fp-study fp-bold">Median of ${esc(rows.length)} studies</text>
      <text x="${R + 12}" y="${yP + 4}" class="fp-num fp-bold">${esc(num(g.descriptive.median))}</text>`;
  }
  const axisY = top + n * rowH + 6;
  svg += `<line x1="${L}" x2="${R}" y1="${axisY}" y2="${axisY}" class="fp-axis"/>`;
  ticks(lo, hi, log).forEach((t) => {   // ticks are natural values; place them on the drawn scale
    const tx = L + ((f(t) - lo) / (hi - lo)) * (R - L);
    svg += `<line x1="${tx}" x2="${tx}" y1="${axisY}" y2="${axisY + 4}" class="fp-axis"/><text x="${tx}" y="${axisY + 16}" class="fp-tick" text-anchor="middle">${esc(String(+t.toPrecision(3)))}</text>`;
  });
  return `<svg class="forest" data-figure="${esc(`${(g.dimensions || {}).outcome || "outcome"}-${(g.dimensions || {}).metric || "metric"}`)}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(`Forest plot: ${g.metric_label || ""} for ${(g.dimensions || {}).outcome || ""}`)}">${svg}</svg>`;
}

function i2Meter(p) {
  const v = Math.max(0, Math.min(100, p.i2_percent || 0));
  const tone = v >= 75 ? "fail" : v >= 50 ? "warn" : v >= 30 ? "verify" : "ok";
  return `<div class="i2"><div class="i2-bar"><span class="i2-fill i2-${tone}" style="width:${v}%"></span></div>
    <span>I² ${esc(v.toFixed(0))}% · ${esc(p.i2_reading || "")}</span></div>`;
}

/** One line per sensitivity analysis: what was left out, and the summary without it. */
function sensitivityList(s, pooled) {
  if (!s) return "";
  const result = (r) => (r.estimate_natural !== null && r.estimate_natural !== undefined
    ? `${num(r.estimate_natural)}${r.ci_natural ? ` (95% CI ${span(r.ci_natural)})` : ""}, ${r.k} stud${r.k === 1 ? "y" : "ies"}`
    : (r.note || "could not be estimated"));
  const lines = [];
  const loo = (s.leave_one_out || []).filter((r) => typeof r.estimate_natural === "number");
  if (loo.length) {
    const values = loo.map((r) => r.estimate_natural);
    const far = loo.reduce((a, b) => (Math.abs(b.estimate_natural - pooled.estimate_natural) > Math.abs(a.estimate_natural - pooled.estimate_natural) ? b : a));
    lines.push(`Leaving out each study in turn: ${num(Math.min(...values))} to ${num(Math.max(...values))}; leaving out ${far.omitted} moves it most, to ${num(far.estimate_natural)}`);
  }
  for (const [instrument, r] of Object.entries(s.excluding_high_risk_of_bias || {})) {
    const waiting = (r.unadjudicated || []).length;
    const provisional = waiting
      ? ` — ${waiting} of the ${(r.left_out || []).length || waiting} left out on an assessor's judgement no reviewer has adjudicated`
      : "";
    const unclear = (r.unclear_kept || []).length;
    const kept = unclear ? ` — ${unclear} judged at unclear risk kept in` : "";
    lines.push(`Excluding studies at high risk of bias under ${label(instrument)}: ${result(r)}${provisional}${kept}`);
  }
  if (s.excluding_assumed_standard_errors) {
    lines.push(`Excluding estimates whose standard error rests on an assumption: ${result(s.excluding_assumed_standard_errors)}`);
  }
  return lines.map((x) => `<li>${esc(x)}</li>`).join("");
}

function groupCard(g) {
  const d = g.dimensions || {};
  const p = g.pooled;
  const status = g.status === "pooled" ? pill("completed", "pooled") : pill("pending", "described");
  const k = g.studies ?? g.reports;
  const head = `<div class="syn-head"><div class="syn-title"><div class="syn-outcome">${esc(d.outcome || "outcome not reported")}</div>
    <div class="syn-metric"><span class="syn-chip">${esc(g.metric_label || d.metric || "")}</span>${esc(k)} stud${k === 1 ? "y" : "ies"}${g.excluded ? ` · ${esc(g.excluded)} without a usable standard error` : ""}</div></div>${status}</div>`;
  const headline = p
    ? `<div class="syn-headline"><span class="syn-est">${esc(num(p.estimate_natural))}</span>
        <span class="syn-ci">95% CI ${esc(span(p.ci_natural))}${p.prediction_interval_natural ? `<br>prediction interval ${esc(span(p.prediction_interval_natural))}` : ""}</span></div>
       ${i2Meter(p)}
       <div class="syn-model muted">${esc([p.method && label(p.method), p.tau2_estimator, p.interval_method].filter(Boolean).join(" · "))}</div>`
    : `<div class="syn-headline"><span class="syn-est">${esc(num((g.descriptive || {}).median))}</span>
        <span class="syn-ci">median · range ${esc(span([(g.descriptive || {}).min, (g.descriptive || {}).max]))}</span></div>
       ${g.reason ? `<p class="syn-reason">Not pooled: ${esc(g.reason)}</p>` : ""}`;
  const sensitivity = sensitivityList(g.sensitivity, p);
  const tests = (g.subgroup_tests || []).map((t) => `<li>${esc(label(t.dimension))}: Q = ${esc(num(t.q_between))}, df = ${esc(t.df)}, p = ${esc(num(t.p_value))}</li>`).join("");
  const extra = [
    (g.outcome_labels || []).length > 1 ? `<div><b>Wordings grouped as this outcome</b><ul>${g.outcome_labels.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></div>` : "",
    tests ? `<div><b>Tests for subgroup differences</b><ul>${tests}</ul></div>` : "",
    sensitivity ? `<div><b>Sensitivity analyses</b><ul>${sensitivity}</ul></div>` : "",
    (g.notes || []).length ? `<div><b>Notes</b><ul>${g.notes.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>` : "",
  ].filter(Boolean).join("");
  return `<div class="syn-card syn-${esc(g.status || "described")}">${head}${headline}
    <div class="forest-wrap">${forestPlot(g)}</div>
    ${(g.rows || []).length ? figureTools(`${d.outcome || "outcome"}-${d.metric || "metric"}`) : ""}
    ${extra ? `<details class="syn-more"><summary>Details</summary>${extra}</details>` : ""}</div>`;
}

/** The groups, split the way the page shows them: plotted (pooled, or
 * described across several studies), from a single study, and narrative. */
function partitionGroups(groups) {
  const quantitative = groups.filter((g) => g.status === "pooled" || g.status === "described");
  const plotted = quantitative.filter((g) => g.status === "pooled" || (g.studies || 0) > 1)
    .sort((a, b) => (a.status === "pooled" ? 0 : 1) - (b.status === "pooled" ? 0 : 1) || (b.studies || 0) - (a.studies || 0));
  const single = quantitative.filter((g) => !plotted.includes(g));
  const narrative = groups.filter((g) => g.status === "narrative");
  return { plotted, single, narrative };
}

/** A card with a forest plot for each plotted group. */
function groupCards(plotted) {
  return plotted.length ? `<div class="syn-grid">${plotted.map(groupCard).join("")}</div>`
    : `<p class="empty">No outcome was reported by more than one study, so there is nothing to compare or pool.</p>`;
}

/** Results only one study reported, and the studies that reported no number at all. */
function singleAndNarrative(single, narrative) {
  const singleRows = single.map((g) => {
    const r = (g.rows || [])[0] || {};
    return `<tr><th scope="row" class="c-study">${r.url ? `<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.label || r.study_id || "")}</a>` : esc(r.label || r.study_id || "")}</th>
      <td>${esc((g.dimensions || {}).outcome || "")}</td><td>${esc(g.metric_label || "")}</td>
      <td class="c-num">${esc(num(r.value))}${r.interval ? ` <span class="muted">[${esc(num(r.interval[0]))}, ${esc(num(r.interval[1]))}]</span>` : ""}</td></tr>`;
  }).join("");
  const studies = narrative.reduce((a, g) => a + (g.reports || 0), 0);
  return `${single.length ? `<h3 class="syn-section">Results from a single study <span class="muted">(${esc(single.length)})</span></h3>
      <p class="muted">An outcome and metric only one study reported: described as reported, and compared with nothing.</p>
      <div class="table-wrap comparison-wrap"><table class="comparison-table"><thead><tr><th scope="col" class="c-first">Study</th><th scope="col">Outcome</th>
      <th scope="col">Metric</th><th scope="col">Estimate [95% CI]</th></tr></thead><tbody>${singleRows}</tbody></table></div>` : ""}
    ${narrative.length ? `<h3 class="syn-section">Studies with no numeric result <span class="muted">(${esc(studies)})</span></h3>
      <p class="muted">These report no number with a recognised effect or performance measure, and contribute to the synthesis narratively.</p>
      <ul class="syn-narrative">${narrative.map((g) => `<li><b>${esc((g.dimensions || {}).outcome || "outcome not reported")}</b>
        <span class="muted">· ${esc(g.reports || 0)} stud${g.reports === 1 ? "y" : "ies"}</span></li>`).join("")}</ul>` : ""}
    ${!single.length && !narrative.length ? `<p class="empty">Every result was reported by more than one study.</p>` : ""}`;
}

/* ---------------------------------------------------- results by outcome */

const pct = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Each study's sensitivity beside its specificity: one row per pair, two panels
 * on a 0-1 scale, the interval drawn where the paper gave one. A pair is one
 * result; drawing either half alone hides the threshold that trades them. */
function pairedPlot(pairs, outcome) {
  if (!(pairs || []).length) return "";
  const W = 620; const L = 190; const P = 170; const G = 40; const rowH = 24; const top = 34;
  const H = top + pairs.length * rowH + 34;
  const panel = (x0, title, key) => {
    const x = (v) => x0 + v * P;
    let svg = `<text x="${x0 + P / 2}" y="16" class="fp-h" text-anchor="middle">${esc(title)}</text>`;
    pairs.forEach((r, i) => {
      const y = top + i * rowH + rowH / 2; const v = pct(r[key]); const ci = r[`${key}_interval`];
      if (Array.isArray(ci) && ci.every((c) => typeof c === "number")) svg += `<line x1="${x(Math.max(0, ci[0]))}" x2="${x(Math.min(1, ci[1]))}" y1="${y}" y2="${y}" class="fp-ci"/>`;
      if (v !== null) svg += `<circle cx="${x(Math.max(0, Math.min(1, v)))}" cy="${y}" r="4.2" class="fp-dot"><title>${esc(`${title} ${num(v)}`)}</title></circle>
        <text x="${x0 + P + 4}" y="${y + 4}" class="fp-num">${esc(num(v))}</text>`;
    });
    const axisY = top + pairs.length * rowH + 6;
    svg += `<line x1="${x0}" x2="${x0 + P}" y1="${axisY}" y2="${axisY}" class="fp-axis"/>`;
    [0, 0.5, 1].forEach((t) => { svg += `<line x1="${x(t)}" x2="${x(t)}" y1="${axisY}" y2="${axisY + 4}" class="fp-axis"/><text x="${x(t)}" y="${axisY + 16}" class="fp-tick" text-anchor="middle">${t}</text>`; });
    return svg;
  };
  let svg = `<text x="8" y="16" class="fp-h">Study · analysis</text>`;
  pairs.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2;
    const name = clip(`${r.label || r.study_id}${r.analysis ? ` · ${r.analysis}` : ""}`, 30);
    svg += r.url ? `<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer"><text x="8" y="${y + 4}" class="fp-study fp-link">${esc(name)}<title>${esc(`${r.label || ""} ${r.analysis || ""}`)}</title></text></a>`
      : `<text x="8" y="${y + 4}" class="fp-study">${esc(name)}<title>${esc(`${r.label || ""} ${r.analysis || ""}`)}</title></text>`;
  });
  svg += panel(L, "Sensitivity", "sensitivity") + panel(L + P + G, "Specificity", "specificity");
  return `<svg class="forest paired" data-figure="${esc(outcome)}-sensitivity-specificity" viewBox="0 0 ${W} ${H}" role="img"
    aria-label="${esc(`Paired sensitivity and specificity for ${outcome}`)}">${svg}</svg>`;
}

/** The same pairs in ROC space: each a point at (1 − specificity, sensitivity),
 * the diagonal the line of a test no better than chance. */
function rocPlot(pairs, outcome) {
  const points = (pairs || []).filter((r) => pct(r.sensitivity) !== null && pct(r.specificity) !== null);
  if (!points.length) return "";
  const S = 240; const M = 44; const W = S + M + 16; const H = S + M + 12;
  const x = (v) => M + v * S; const y = (v) => 8 + (1 - v) * S;
  let svg = `<rect x="${M}" y="8" width="${S}" height="${S}" class="roc-frame"/>
    <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" class="fp-null"/>`;
  [0, 0.5, 1].forEach((t) => {
    svg += `<text x="${x(t)}" y="${8 + S + 16}" class="fp-tick" text-anchor="middle">${t}</text>
      <text x="${M - 6}" y="${y(t) + 4}" class="fp-tick" text-anchor="end">${t}</text>`;
  });
  svg += `<text x="${M + S / 2}" y="${H - 2}" class="fp-h" text-anchor="middle">1 − specificity</text>
    <text x="12" y="${8 + S / 2}" class="fp-h" text-anchor="middle" transform="rotate(-90 12 ${8 + S / 2})">Sensitivity</text>`;
  points.forEach((r) => {
    svg += `<circle cx="${x(1 - r.specificity)}" cy="${y(r.sensitivity)}" r="4.5" class="fp-dot roc-point"><title>${esc(
      `${r.label || r.study_id}${r.analysis ? ` · ${r.analysis}` : ""}: sensitivity ${num(r.sensitivity)}, specificity ${num(r.specificity)}`)}</title></circle>`;
  });
  return `<svg class="roc" data-figure="${esc(outcome)}-roc-space" viewBox="0 0 ${W} ${H}" role="img"
    aria-label="${esc(`Sensitivity against 1 − specificity for ${outcome}`)}">${svg}</svg>`;
}

/** Every other metric reported for the outcome, one row each, compared with nothing it cannot be compared with. */
function metricTable(rows) {
  if (!(rows || []).length) return "";
  return `<div class="table-wrap comparison-wrap"><table class="comparison-table"><thead><tr><th scope="col" class="c-first">Metric</th>
    <th scope="col">Studies</th><th scope="col">Median [range]</th><th scope="col">Why it is not pooled</th></tr></thead><tbody>
    ${rows.map((g) => { const d = g.descriptive || {};
      return `<tr><th scope="row">${esc(g.metric_label || g.metric || "")}</th><td class="c-num">${esc(g.studies ?? "—")}</td>
        <td class="c-num">${esc(num(d.median))}${typeof d.min === "number" && d.max !== d.min ? ` <span class="muted">[${esc(num(d.min))}, ${esc(num(d.max))}]</span>` : ""}</td>
        <td><small>${esc(g.reason || (g.studies === 1 ? "one study: nothing to compare it with" : ""))}</small></td></tr>`; }).join("")}
    </tbody></table></div>`;
}

/** One outcome: what the studies found for it, drawn where a figure helps and tabulated where it would mislead. */
function outcomeSection(sec, folded = false) {
  const pairs = sec.pairs || [];
  const unpaired = Object.entries(sec.unpaired || {}).filter(([, v]) => v).map(([k, v]) => `${v} ${k}`).join(", ");
  const figures = [
    pairs.length ? `<div class="syn-figure"><h4>Sensitivity and specificity, by study <span class="muted">(${esc(sec.pairs_total)} pair${sec.pairs_total === 1 ? "" : "s"})</span></h4>
      <p class="muted">Each result is a pair, read together; they are pooled only jointly (a bivariate model), which this synthesis does not fit.
        ${sec.duplicate_pairs ? ` ${esc(sec.duplicate_pairs)} pair(s) reported twice (rounded and recomputed, or with the other class as positive) are shown once.` : ""}
        ${unpaired ? ` Reported without their other half: ${esc(unpaired)}.` : ""}</p>
      <div class="forest-wrap">${pairedPlot(pairs, sec.outcome)}</div>${figureTools(`${sec.outcome}-sensitivity-specificity`)}
      <div class="roc-wrap">${rocPlot(pairs, sec.outcome)}</div>${figureTools(`${sec.outcome}-roc-space`)}</div>` : "",
    ...(sec.plotted || []).map(groupCard),
  ].filter(Boolean).join("");
  const empty = !sec.studies && !pairs.length && !(sec.tabulated || []).length && !sec.narrative;
  const studies = `${esc(n(sec.studies || 0))} stud${sec.studies === 1 ? "y" : "ies"}`;
  return `<section class="syn-outcome" data-outcome="${esc(sec.outcome)}">${folded ? ""
      : `<h3 class="syn-section">${esc(sec.outcome)} <span class="muted">${studies}</span></h3>`}
    ${sec.definition ? `<p class="muted">${esc(sec.definition)}</p>` : ""}
    ${empty ? `<p class="empty">No included study reported this outcome.</p>` : ""}
    ${figures ? `<div class="syn-grid">${figures}</div>` : ""}
    ${(sec.tabulated || []).length ? `<h4>Other results for ${esc(sec.outcome)}</h4>${metricTable(sec.tabulated)}` : ""}
    ${sec.narrative ? `<p class="muted">${esc(sec.narrative)} stud${sec.narrative === 1 ? "y" : "ies"} reported this outcome without a number.</p>` : ""}
  </section>`;
}

// One outcome reads as a section; several fold, the first open, so a synthesis
// of many outcomes is a list of them to open rather than one long page of plots.
function outcomeSections(sections) {
  const list = sections || [];
  if (!list.length) return `<p class="empty">The synthesis has no results yet.</p>`;
  if (list.length === 1) return outcomeSection(list[0]);
  return list.map((sec, i) => fold(`synthesis.outcome.${sec.outcome}`, esc(sec.outcome), outcomeSection(sec, true),
    { open: i === 0, note: `${esc(n(sec.studies || 0))} stud${sec.studies === 1 ? "y" : "ies"}` })).join("");
}

/** Every figure the synthesis draws, by the name its download carries, built from the metrics alone so a
 * report can include them from a page that never drew them. */
function reportFigures(sections) {
  const figures = {};
  for (const sec of sections || []) {
    if ((sec.pairs || []).length) {
      figures[`${sec.outcome}-sensitivity-specificity`] = pairedPlot(sec.pairs, sec.outcome);
      figures[`${sec.outcome}-roc-space`] = rocPlot(sec.pairs, sec.outcome);
    }
    for (const g of sec.plotted || []) {
      const markup = forestPlot(g);
      const name = (markup.match(/data-figure="([^"]*)"/) || [])[1];
      if (name) figures[name.replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&#39;/g, "'")] = markup;
    }
  }
  return figures;
}

export { reportFigures, forestPlot, groupCards, outcomeSections, pairedPlot, partitionGroups, rocPlot, singleAndNarrative };
