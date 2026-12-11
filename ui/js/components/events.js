import { api } from "../api.js";
import { $, esc, fmtTs, label, toast, badge, actorSymbol } from "../dom.js";
import { KIND_LABEL, ACTION_LABEL, displayValue } from "../state.js";

/* Rows of the provenance ledger, wherever a page shows some. */

// Two lines and a button: who and when on top, what happened below, and the
// details button in a column of its own. It used to be one four-column row,
// which on a record page's narrow column squeezed the text until a DOI ran out
// of the card and the button sat on top of the words beside it.
function eventRows(events, { currentRecord } = {}) {
  if (!events || !events.length) return `<div class="empty">No entries.</div>`;
  return events.map((e) => {
    const meta = [
      // The record the page is already about is not repeated on every row.
      e.target_id && e.target_id !== currentRecord
        ? `<a class="ev-target" href="#record/${encodeURIComponent(e.target_id)}" title="${esc(e.target_id)}"><code>${esc(e.target_id)}</code></a>` : "",
      e.stage ? `<span class="muted">${esc(label(e.stage))}</span>` : "",
      e.human && e.human.reviewer ? `<span class="muted">by ${esc(e.human.reviewer)}</span>` : "",
      e.decision && e.decision.decision ? badge(e.decision.decision) : "",
    ].filter(Boolean);
    return `<div class="event">
      <div class="ev-head"><span class="who ${esc(e.kind)}">${actorSymbol(e.kind)}${esc(KIND_LABEL[e.kind] || e.kind)}</span><span class="ts">${esc(fmtTs(e.timestamp))}</span></div>
      <div class="ev-body"><span class="ev-what">${esc(ACTION_LABEL[e.action] || label(e.action))}</span>
        ${meta.length ? `<span class="ev-meta">${meta.join("")}</span>` : ""}
        ${e.uncertainty ? `<span class="ev-note">${esc(displayValue(e.uncertainty))}</span>` : ""}
        ${e.agent_correction ? `<span class="ev-note muted" title="Not a failure: the agent is told why and tries again">↻ ${esc(e.agent_correction)}</span>` : ""}</div>
      <button class="btn-sm evBtn" data-id="${esc(e.event_id)}">details</button></div>`;
  }).join("");
}

// The JSON each open pane shows, exactly as the server sent it, by event: what
// Copy and Download hand over, rather than the text as laid out on the page.
const payloads = new Map();

function detailPane(eventId, json) {
  return `<div class="ev-tools"><button class="btn-sm evCopy" data-id="${esc(eventId)}">Copy</button>
    <button class="btn-sm evDownload" data-id="${esc(eventId)}">Download</button></div>
    <pre class="json">${esc(json)}</pre>`;
}

function jsonOf(button) {
  const pane = button.closest(".evDetail");
  return payloads.get(button.dataset.id) ?? (pane && pane.querySelector("pre") ? pane.querySelector("pre").textContent : "");
}

async function copyJson(button) {
  const json = jsonOf(button);
  try {
    await navigator.clipboard.writeText(json);
  } catch {
    // The clipboard is refused outside a secure context or without a gesture
    // the browser trusts: select the text instead, so one keystroke copies it.
    const pre = button.closest(".evDetail").querySelector("pre");
    const range = document.createRange(); range.selectNodeContents(pre);
    const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
    const copied = document.execCommand && document.execCommand("copy");
    if (!copied) return toast("The browser would not copy it; the JSON is selected — press Ctrl+C", true);
  }
  button.textContent = "Copied";
  setTimeout(() => { button.textContent = "Copy"; }, 1500);
}

function downloadJson(button) {
  const url = URL.createObjectURL(new Blob([jsonOf(button)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url; link.download = `event-${button.dataset.id}.json`;
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// One listener for the whole document, not one per button: a pane restored
// after a refresh is new markup that no bind step has seen.
let delegated = false;

function bindEventRows() {
  if (!delegated && typeof document.addEventListener === "function") {
    delegated = true;
    document.addEventListener("click", (e) => {
      const button = e.target && e.target.closest && e.target.closest(".evCopy, .evDownload");
      if (!button) return;
      if (button.classList.contains("evCopy")) copyJson(button); else downloadJson(button);
    });
  }
  document.querySelectorAll(".evBtn").forEach((b) => (b.onclick = async () => {
    const row = b.closest(".event"); const next = row.nextElementSibling;
    if (next && next.classList.contains("evDetail")) { next.remove(); return; }
    try {
      const json = JSON.stringify(await api(`/api/events/${encodeURIComponent(b.dataset.id)}`), null, 2);
      payloads.set(b.dataset.id, json);
      const div = document.createElement("div"); div.className = "evDetail";
      div.innerHTML = detailPane(b.dataset.id, json); row.after(div);
    } catch (err) { toast(err.message, true); }
  }));
}

export { eventRows, bindEventRows, detailPane, copyJson, downloadJson };
