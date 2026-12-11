import { $, esc, label } from "../dom.js";

/* Time spent on a phase and the time it has left, as the server derived them
 * from the ledger (domain/derivations/timing.py). Nothing here estimates:
 * the forecast arrives as `remaining_s`, or not at all while too few items
 * have been timed. The only thing computed here is the wall-clock time the
 * forecast lands on, which is presentation, in the reader's own time zone. */

/** A duration as a person says it: 45s, 2m 07s, 12m, 2h 05m. */
function duration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0));
  if (s < 60) return `${s}s`;
  if (s < 600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

/** A forecast, which is never more precise than the pace it came from. */
function forecast(seconds) {
  const s = Number(seconds) || 0;
  if (s < 60) return "under a minute";
  return "~" + duration(s >= 3600 ? Math.round(s / 300) * 300 : s);
}

function clock(seconds) {
  const at = new Date(Date.now() + (Number(seconds) || 0) * 1000);
  return at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

const ITEM = { ai_screening: "record" };

function parts(r) {
  const t = r && r.timing;
  if (!t || (!t.spent_s && !t.live)) return null;
  const done = r.status === "COMPLETED" || (t.remaining_s === 0 && !t.live);
  const known = t.remaining_s !== null && t.remaining_s !== undefined;
  const total = (t.spent_s || 0) + (known ? t.remaining_s : 0);
  const share = done ? 100 : known && total ? Math.min(100, (100 * (t.spent_s || 0)) / total) : 0;
  return { t, done, known, share };
}

function track(p, big) {
  const label = p.done ? `took ${duration(p.t.spent_s)}`
    : `${duration(p.t.spent_s)} spent, ${p.known ? forecast(p.t.remaining_s) + " left" : "estimating"}`;
  return `<div class="tm-track${big ? " tm-big" : ""}${p.known || p.done ? "" : " tm-unknown"}" role="img" aria-label="${esc(label)}">
    <i style="width:${p.share.toFixed(1)}%"></i></div>`;
}

function words(p) {
  if (p.done) return `took <b>${esc(duration(p.t.spent_s))}</b>`;
  const left = p.known ? `<b>${esc(forecast(p.t.remaining_s))}</b> left`
    : p.t.needed ? `forecast after ${esc(String(p.t.needed))} more` : "no forecast";
  return `<b>${esc(duration(p.t.spent_s))}</b> spent · ${left}`;
}

/** The line under a phase's name in the control panel. */
export function timeInline(r) {
  const p = parts(r); if (!p) return "";
  return `<span class="tm">${track(p, false)}<span class="tm-text">${words(p)}</span></span>`;
}

/** The time panel on a phase's own page: the bar, and the pace behind the forecast. */
export function timeCard(r) {
  const p = parts(r); if (!p) return "";
  const noun = ITEM[r.key] || "report";
  const pace = p.t.per_item_s ? `${esc(duration(p.t.per_item_s))} per ${noun} (median of recent ${noun}s)` : "";
  const when = !p.done && p.known && p.t.remaining_s > 0 && r.status === "RUNNING" ? `done around <b>${esc(clock(p.t.remaining_s))}</b>` : "";
  const note = [pace, when].filter(Boolean).join(" · ");
  return `<div class="tm-card">
    <div class="tm-ends"><span>${words(p)}</span></div>
    ${track(p, true)}
    ${note ? `<small class="muted">${note}</small>` : ""}</div>`;
}

/** The whole review's remaining agent time, for the panel's "Next" line. */
export function reviewLeft(timing) {
  if (!timing || !timing.remaining_s) return "";
  return ` <span class="tm-next">· ${esc(forecast(timing.remaining_s))} left</span>`;
}

export { duration, forecast };
