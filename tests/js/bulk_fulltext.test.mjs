import assert from "node:assert/strict";
import test from "node:test";

// No DOM: every lookup finds an inert element, so redraws and toasts are no-ops
// and what is left to check is what the card says and what it sends.
const inert = new Proxy({}, { get: (_, k) => (k === "classList" ? { toggle() {} } : undefined), set: () => true });
globalThis.document = { querySelector: () => inert, querySelectorAll: () => [] };
const sent = [];
const entry = (sha, extra) => ({ sha256: sha, filename: `${sha}.pdf`, details: {
  doi: "10.1136/bmj.n71", title: "<b>The PRISMA 2020 statement</b>", authors: ["Page MJ", "McKenzie JE", "Bossuyt PM", "Boutron I"],
  year: "2021", journal: "BMJ", abstract: "An abstract.", missing: ["pmid"] }, recheck: {}, ...extra });
globalThis.fetch = async (path, options) => {
  const body = JSON.parse(options.body);
  sent.push({ path, body });
  const answer = path.endsWith("/fulltext-upload")
    ? entry(body.filename === "a.pdf" ? "sha-a" : "sha-b", body.filename === "a.pdf"
      ? { attached_to: "a", recheck: { status: "linked", method: "doi" } }
      : { attached_to: null, recheck: { status: "unassigned", reason: "no record in the review has this document's DOI" } })
    : path.endsWith("/fulltext-add-record") ? entry(body.sha256, { attached_to: "new", recheck: { status: "added" } })
  : { received: body.index };
  return { status: 200, json: async () => answer };
};
const { app } = await import("../../ui/js/state.js");
app.reviewId = "r";
const { bulkImportCard, uploadAll, uploadFile, addAsRecords } = await import("../../ui/js/components/bulk_fulltext.js");
const file = (name, size) => ({ name, type: "application/pdf", size,
  slice: (a, b) => ({ arrayBuffer: async () => new Uint8Array(Math.max(0, Math.min(b, size) - a)).buffer }) });

test("a file goes in pieces and is finished once", async () => {
  sent.length = 0;
  await uploadFile(file("a.pdf", 9 * 1024 * 1024), { note: "library" });
  const chunks = sent.filter((s) => s.path.endsWith("/upload-chunk"));
  assert.deepEqual(chunks.map((c) => c.body.index), [0, 1, 2]);            // 4 MB pieces, any size
  assert.ok(chunks.every((c) => c.body.upload_id === chunks[0].body.upload_id));
  const finish = sent.filter((s) => s.path.endsWith("/fulltext-upload"));
  assert.equal(finish.length, 1);
  assert.equal(finish[0].body.note, "library");
  assert.equal(finish[0].body.record_id, undefined);                      // the document decides, not the page
});

test("each row says what the document is and where it went, escaped", async () => {
  await uploadAll([file("a.pdf", 10), file("b.pdf", 10), file("notes.docx", 10)]);
  const html = bulkImportCard({ uploads: [], reports: [{ record_id: "a", title: "PRISMA", standing: "missing" },
    { record_id: "d", title: "Decided one", standing: "decided" }] });
  assert.equal(sent.filter((s) => s.path.endsWith("/fulltext-upload") && s.body.filename === "notes.docx").length, 0);
  assert.match(html, /&lt;b&gt;The PRISMA 2020 statement&lt;\/b&gt;/);
  assert.match(html, /Page MJ; McKenzie JE; Bossuyt PM et al\./);
  assert.match(html, /Not found in the document: pmid/);
  assert.match(html, /attached<\/span> to PRISMA/);
  assert.match(html, /no record in the review has this document/);
  assert.match(html, /class="assignPick" data-sha="sha-b"/);
  assert.doesNotMatch(html, /Decided one/);                                // a decided report is not offered
});

test("an upload that is still waiting is listed from the server", () => {
  const html = bulkImportCard({ uploads: [entry("sha-old", { attached_to: null, recheck: { status: "not_sought" } })],
    reports: [] });
  assert.match(html, /sha-old\.pdf/);
  assert.match(html, /1 waiting to be attached/);
});

test("a paper in no record offers to become one, and says so once added", async () => {
  const waiting = entry("sha-new", { attached_to: null, recheck: { status: "unassigned", reason: "no record" } });
  let html = bulkImportCard({ uploads: [waiting, entry("sha-new2", { attached_to: null, recheck: { status: "unassigned" } })],
    reports: [], addable: ["sha-new", "sha-new2"] });
  assert.match(html, /class="btn-sm addRecordBtn" data-sha="sha-new"/);
  assert.match(html, /Add all \d+ as new records/);
  sent.length = 0;
  await addAsRecords(["sha-new"]);
  assert.deepEqual(sent.map((s) => [s.path.split("/").pop(), s.body.sha256]), [["fulltext-add-record", "sha-new"]]);
  html = bulkImportCard();
  assert.match(html, /added to the review<\/span> as a new record/);
});

test("how many can be added as records is the server's answer, not the page's", () => {
  const waiting = [entry("sha-w1", { attached_to: null, recheck: { status: "unassigned" } }),
    entry("sha-w2", { attached_to: null, recheck: { status: "refused" } })];
  // Both look addable to a page reading its own copy; the server, which knows one was attached since, says one.
  assert.doesNotMatch(bulkImportCard({ uploads: waiting, reports: [], addable: ["sha-w1"] }), /Add all/);
  assert.match(bulkImportCard({ uploads: waiting, reports: [], addable: ["sha-w1", "sha-w2"] }), /Add all 2 as new records/);
  assert.doesNotMatch(bulkImportCard({ uploads: waiting, reports: [] }), /Add all/);
});

test("the list offers only the reports the paper could be, and the first is already chosen", () => {
  const two = entry("sha-two", { attached_to: null, recheck: { status: "ambiguous", candidates: [
    { record_id: "x", title: "Copy one", sought: true }, { record_id: "y", title: "Copy two", sought: true }] } });
  const html = bulkImportCard({ uploads: [two], reports: [{ record_id: "z", title: "Unrelated report", standing: "missing" }] });
  const row = html.split("<tr>").find((r) => r.includes('data-sha="sha-two"'));
  assert.match(row, /<option value="x"\s+selected>Copy one/);
  assert.doesNotMatch(row, /Unrelated report/);   // no list of every report in the review
});

test("an attached upload says how far it has got, what it withdrew, and what to run next", () => {
  const attached = entry("sha-prog", { attached_to: "a", recheck: { status: "linked", method: "doi" },
    progress: { step: "not_read", label: "not read yet" }, withdrew: ["the evidence synthesis", "the PRISMA report"] });
  const held = entry("sha-held", { attached_to: null, recheck: { status: "would_replace", record_id: "a", reason: "already assessed as include" } });
  const html = bulkImportCard({ uploads: [attached, held], reports: [], next_phase: { key: "retrieval", label: "Full-text retrieval" } });
  assert.match(html, /not read yet/);
  assert.match(html, /This upload withdrew 2 things/);
  assert.match(html, /Next: run\s+<b>Full-text retrieval<\/b>/);
  assert.match(html, /class="btn-sm replaceBtn" data-sha="sha-held" data-id="a">Replace its copy/);
});

test("only papers retrieval could not get are offered, each linked to its article, and the file goes to that one", async () => {
  const { reportUploadCard, bindReportUpload, followChoice } = await import("../../ui/js/components/bulk_fulltext.js");
  const listing = { reports: [
    { record_id: "b", title: "Missing paper", standing: "not_retrieved", link: "https://doi.org/10.1/b", link_label: "doi:10.1/b" },
    { record_id: "e", title: "Missing, no DOI", standing: "not_retrieved" },
    { record_id: "a", title: "Held paper", standing: "has_full_text" },
    { record_id: "d", title: "Unreached paper", standing: "not_tried" },
    { record_id: "c", title: "Decided paper", standing: "decided" }], reports_missing: 2, reports_not_tried: 1 };
  app.uploads = listing;
  const html = reportUploadCard(listing);
  assert.match(html, /2 not retrieved/);
  assert.match(html, /Missing paper/);
  for (const hidden of ["Held paper", "Unreached paper", "Decided paper"]) assert.doesNotMatch(html, new RegExp(hidden), `${hidden} is not offered`);
  assert.match(html, /Retrieval has not reached 1 paper yet/);
  assert.match(html, /value="b" selected/);
  assert.match(html, /<a href="https:\/\/doi\.org\/10\.1\/b" target="_blank" rel="noopener noreferrer">doi:10\.1\/b/);
  assert.match(html, /keeps\s+running/);

  const none = reportUploadCard({ reports: [listing.reports[2], listing.reports[3]], reports_missing: 0, reports_not_tried: 1,
                                  reports_missing_decided: 1 });
  assert.match(none, /No paper is waiting for its full text/);
  assert.match(none, /1 more is missing but already carries your eligibility decision/,
    "the retrieval tile counts it; the card says why it is not offered");
  assert.doesNotMatch(none, /reportPick/, "nothing to choose, no dropdown");
  assert.equal(reportUploadCard({ reports: [] }), "");

  // The link follows the choice; then a file goes to the chosen paper.
  const pick = { id: "reportPick", value: "e" }; const input = { files: [file("mine.pdf", 10)] };
  const box = { outerHTML: "" };
  globalThis.document.querySelector = (sel) => (sel === "#reportPick" ? pick : sel === "#reportFile" ? input
    : sel === "#reportLink" ? box : inert);
  bindReportUpload(listing);
  followChoice({ target: pick });
  assert.match(box.outerHTML, /Missing, no DOI/);
  assert.match(box.outerHTML, /no DOI or PubMed ID recorded/, "a paper without a link says so");
  pick.value = "b"; followChoice({ target: pick });
  assert.match(box.outerHTML, /doi:10\.1\/b/, "the link follows the choice");
  sent.length = 0;
  await input.onchange();
  const finish = sent.find((s) => s.path.endsWith("/fulltext-upload"));
  assert.equal(finish.body.record_id, "b", "the chosen report, not a match");
  globalThis.document.querySelector = () => inert;
});
