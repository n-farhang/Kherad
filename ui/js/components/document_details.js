import { $, esc, label } from "../dom.js";

/* What a retrieved full text says it is -- its own DOI, title and abstract,
 * read from the document at retrieval -- and whether that is the record it
 * is filed under. Shown wherever a decision is made on the document. */

const IDENTITY = {
  confirmed: ["ok", "this record's paper"],
  mismatch: ["bad", "another paper?"],
  unconfirmed: ["warn", "not confirmed"],
};

function identityBadge(identity) {
  if (!identity || !IDENTITY[identity.status]) return "";
  const [cls, text] = IDENTITY[identity.status];
  return `<span class="ground ${cls}" title="${esc(identity.reason || "")}">${esc(text)}</span>`;
}

function documentDetails(retrieval) {
  const d = retrieval && retrieval.document_details;
  if (!d) return "";
  const where = d.found_in || {};
  const row = (field, label, value) => `<dt>${label}</dt><dd>${value
    ? `${value}${where[field] ? ` <small class="muted">(${esc(where[field])})</small>` : ""}`
    : '<span class="muted">not found in the document</span>'}</dd>`;
  const reading = retrieval.details_reading;
  const identity = retrieval.identity;
  return `<div class="document-details"><h4>What the document says it is ${identityBadge(identity)}</h4>
    ${identity && identity.status !== "confirmed" ? `<p class="muted">${esc(identity.reason || "")}</p>` : ""}
    <dl class="kv">${row("doi", "DOI", d.doi ? `<code>${esc(d.doi)}</code>` : "")}${row("title", "Title", d.title ? esc(d.title) : "")}</dl>
    ${d.abstract ? `<details><summary>Abstract <small class="muted">(${esc(where.abstract || "")})</small></summary><div class="abstract">${esc(d.abstract)}</div></details>`
      : '<p class="muted">Abstract: not found in the document.</p>'}
    ${reading ? `<small class="muted">${reading.skipped ? `A model was not asked: ${esc(reading.skipped)}`
      : `A model (${esc(reading.model_version)}) was asked for ${esc((reading.asked || []).join(", "))}; kept
         ${esc((reading.filled || []).join(", ") || "nothing")} — a value is kept only when it is found in the document.`}</small>` : ""}</div>`;
}

export { identityBadge, documentDetails };
