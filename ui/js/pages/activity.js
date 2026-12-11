import { api } from "../api.js";
import { eventRows, bindEventRows } from "../components/events.js";
import { fold } from "../components/tabs.js";
import { $, esc, n } from "../dom.js";
import { rerender } from "../runtime.js";
import { KIND_LABEL, app } from "../state.js";

async function viewActivity() {
  const f = app.eventFilters;
  // The ledger is fetched here rather than in refresh(): it is the only view
  // that needs it, it is filtered per view, and a review with tens of
  // thousands of events should not pay for it on every poll of every page.
  const query = new URLSearchParams({ limit: "200" });
  if (f.kind) query.set("kind", f.kind);
  if (f.stage) query.set("stage", f.stage);
  app.events = await api(`/api/events?${query.toString()}`);
  return `<div class="card"><div class="card-head"><h2>Audit trail (${esc(n(app.events.total))} entries)</h2>
    <form id="eventFilters" class="row"><select id="ekind"><option value="">All kinds</option>${Object.entries(KIND_LABEL).map(([k, v]) => `<option value="${k}" ${f.kind === k ? "selected" : ""}>${v}</option>`).join("")}</select>
    <select id="estage"><option value="">All stages</option>${app.overview.stages.map((s) => `<option value="${s.key}" ${f.stage === s.key ? "selected" : ""}>${esc(s.label)}</option>`).join("")}</select><button class="btn-sm">Filter</button></form></div>
    <p class="muted">Newest first, grouped by day, or by stage when they all fall on one day. Technical payloads (inputs, outputs, model versions, parent links) are available per entry under “details”.</p>${byDay(app.events.events)}</div>`;
}
// Two hundred events in one list was the longest scroll in the workspace. A day
// at a time -- or, when they all fall on one day, a stage at a time -- the
// newest group open, the rest a click away, each saying how much it holds.
function byDay(events) {
  const group = (key) => {
    const groups = new Map();
    for (const event of events || []) {
      const name = key(event);
      if (!groups.has(name)) groups.set(name, []);
      groups.get(name).push(event);
    }
    return groups;
  };
  const days = group((event) => String(event.timestamp || "").slice(0, 10) || "undated");
  const stages = new Map((app.overview.stages || []).map((s) => [s.key, s.label]));
  const groups = days.size > 1 ? days : group((event) => stages.get(event.stage) || "Review");
  if (groups.size <= 1) return eventRows(events);
  return [...groups].map(([title, list], i) => fold(null, esc(title),
    eventRows(list), { open: i === 0, note: `${esc(n(list.length))} entr${list.length === 1 ? "y" : "ies"}` })).join("");
}
function bindActivity() {
  $("#eventFilters").onsubmit = (e) => { e.preventDefault(); app.eventFilters = { kind: $("#ekind").value, stage: $("#estage").value }; rerender(); };
  bindEventRows();
}

export { viewActivity, bindActivity };
