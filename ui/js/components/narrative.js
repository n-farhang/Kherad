import { $, esc, toast, actorTag } from "../dom.js";

/* The results section the server wrote from the review's own records
 * (agents/reporting/narrative.py), rendered for reading and copied for a
 * manuscript. Every paragraph arrives as runs -- text, or text with a link --
 * so third-party strings are escaped here and each study still links to its
 * paper. The copy buttons take the server's Markdown or plain text as they
 * are: what is copied is what was derived, not a scrape of the page.
 *
 * Where agents were asked to write a paragraph (agents/reporting/writing.py),
 * the server sends beside it whose text stands and every draft with what was
 * found in it. The page says who wrote the paragraph as a symbol and a word,
 * and keeps the drafts one click away: a reviewer approving the report can see
 * what a model wrote before what was kept. */

let current = null;

function runs(paragraph) {
  return (paragraph || []).map((r) => (r.href
    ? `<a href="${esc(r.href)}" target="_blank" rel="noopener noreferrer">${esc(r.text)}</a>`
    : esc(r.text))).join("");
}

function drafts(w) {
  const list = w.drafts || [];
  if (!list.length) return "";
  return `<details class="narrative-drafts"><summary>${list.length === 1 ? "The draft" : `The ${list.length} drafts`} and what was found</summary>
    <ol>${list.map((d) => `<li><p>${esc(d.text || "No usable draft.")}</p>
      ${(d.found || []).length ? `<ul>${d.found.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>`
    : `<p class="muted">Nothing found: every check passed and the reviewing model supported each sentence.</p>`}</li>`).join("")}</ol>
    <p class="muted">Writer <code>${esc(w.writer || "—")}</code>; reviewer <code>${esc(w.reviewer || "—")}</code>${
  w.independent_review ? "" : " — the same model as the writer, so not an independent reading"}.</p></details>`;
}

// Whose words a paragraph is, said under it; nothing for a paragraph agents were never asked to write.
function writing(w) {
  if (!w || w.state === "unwritten") return "";
  if (w.state === "agents") {
    return `<div class="narrative-writing">${actorTag("agent", "Written by agents")}
      <span>numbers and citations put in by the software</span>${drafts(w)}</div>`;
  }
  const why = w.state === "stale"
    ? "the review's records changed after the agents wrote this paragraph, so their text no longer applies"
    : `the agents' text was not kept: ${w.reason || "it did not pass its checks"}`;
  return `<div class="narrative-writing">${actorTag("system", "Software's wording")}
    <span>${esc(why)}</span>${drafts(w)}</div>`;
}

function narrativeCard(narrative) {
  current = narrative || null;
  if (!narrative || !(narrative.sections || []).length) return "";
  const refs = narrative.references || [];
  return `<div class="card narrative-card" style="margin-top:1rem">
    <div class="card-head"><h2>Results — narrative draft</h2>
      <div class="narrative-tools">
        <button type="button" class="btn btn-sm" data-narrative-copy="markdown">Copy as Markdown</button>
        <button type="button" class="btn btn-sm btn-ghost" data-narrative-copy="text">Copy as text</button>
      </div></div>
    <p class="muted narrative-note">${esc(narrative.note || "")}</p>
    <article class="narrative">
      ${narrative.sections.map((s) => `<section><h3>${esc(s.heading)}</h3>
        ${(s.paragraphs || []).map((p, i) => `<p>${runs(p)}</p>${writing((s.writing || [])[i])}`).join("")}</section>`).join("")}
      ${refs.length ? `<section><h3>References</h3><ol class="narrative-refs">
        ${refs.map((r) => `<li value="${esc(r.n)}">${esc(r.label)}. ${esc(r.title || "")}${r.journal ? `. <i>${esc(r.journal)}</i>` : ""}.
          ${r.url ? `<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.url)}</a>` : ""}</li>`).join("")}
      </ol></section>` : ""}
    </article></div>`;
}

async function copy(text, button) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    // Refused outside a secure context: copy through a selected textarea instead.
    const area = document.createElement("textarea");
    area.value = text; area.setAttribute("readonly", ""); area.style.position = "fixed"; area.style.opacity = "0";
    document.body.appendChild(area); area.select();
    const copied = document.execCommand && document.execCommand("copy");
    area.remove();
    if (!copied) return toast("The browser would not copy it", true);
  }
  const was = button.textContent;
  button.textContent = "Copied";
  setTimeout(() => { button.textContent = was; }, 1500);
  return undefined;
}

// One delegated listener, registered once when the module loads: the card is
// re-rendered on every visit and needs no binding of its own.
if (typeof document !== "undefined" && document.addEventListener) {
  document.addEventListener("click", (event) => {
    const button = event.target && event.target.closest ? event.target.closest("[data-narrative-copy]") : null;
    if (!button || !current) return;
    copy(button.dataset.narrativeCopy === "text" ? current.text : current.markdown, button);
  });
}

export { narrativeCard, writing };
