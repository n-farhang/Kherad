# Full-text retrieval and eligibility

Gets the paper, turns it into text an evaluator can read, and assesses it
against the criteria. A retrieval that failed is still assessed, so the
report gets an explicit "not retrieved" decision rather than vanishing.

`retrieval` tries each route for a record and records every attempt;
`routes` holds the routes themselves -- where a copy may be, in the order
they are tried -- and `inspection` says whether what arrived is a readable
copy of the record's paper. `text` converts a PDF to Markdown, `agent` drives
the phase, `tool` decides eligibility.

`agent` takes up the records included at screening in order of their
screening priority (`domain.derivations.priority`), the likeliest includes
first, so a run stopped part-way through assessment has assessed the reports
most likely to matter. Every record is still taken up; the order decides
nothing. It retrieves every
report (and reads its details) before it assesses any: retrieval takes
seconds and assessment minutes, and a reviewer should learn which papers are
missing -- the ones they can supply -- at the start of the phase, not report by
report at its end.

A record with no DOI and no PMID is sought by none of the routes, so
`identifier_lookup` finds one first: an arXiv number written on the record, or
an OpenAlex work whose title is the record's word for word and whose year is
within one. What it finds is kept as `resolved_identifiers`, beside the
record's own fields, and shown as an `identifier_lookup` attempt. OpenAlex
without `OPENALEX_API_KEY` shares a free daily budget per address; a
rate-limited lookup is an error for that attempt and is tried again next time.

PubMed Central is asked twice, through two services. Europe PMC's full-text
service is tried first; NCBI's (`pmc_oa`: `esearch` for the article by its
PMID or DOI, then `efetch`) next, because it also serves the author manuscripts
deposited under funders' public-access policies, and because on the day five
MedSR-Bench reviews ran Europe PMC answered HTTP 500 for every PMC article
they held -- seven of their trials, all in PMC, were recorded as not
retrieved. For an article whose publisher does not allow it, NCBI sends the
JATS front matter without a `<body>`; the route refuses that as the record, not
the paper.

Europe PMC, PubMed Central, Unpaywall, OpenAlex and CORE ask a service where a copy is before
reading one. A service that answers 404 has no such work, and the route offers
nothing. Any other failure -- an error status, no connection, an answer that is
not JSON -- raises `LookupFailed` and is recorded as an `error` attempt for the
route, so a report whose copy sat behind a service that was down is not
recorded as having no open-access copy. Its message names the status, never
the URL, which can carry a key or a contact address.

A report whose full text was not retrieved, or cannot be read, is never
included or excluded at full text: nobody read it. Its only outcome is
`not_retrieved`, which PRISMA counts apart from exclusions. An unattended
review records that automatically; a reviewer is offered nothing else, and the
way forward is a readable copy and a retry. Entries stored before this, which
say "exclude: full text unavailable", are read as `not_retrieved` by
`ReviewState.decision_for` (the one reader every count and view goes through),
with what was written kept as `recorded_as`.
`details` reads what a document says it is; `recheck` finds the report an
uploaded document names.

Every full text is read for its own DOI, title and abstract when it is stored
(`details.document_details`): the embedded metadata, then the first page for
the DOI and the largest type for the title, then the text under an "Abstract"
heading -- never past a "References" heading. A field the document does not
state is recorded as missing, never copied from the record. `details.identity`
compares the result with the record: `confirmed`, `unconfirmed`, or
`mismatch`. From the network, the other routes are still tried for the
record's own paper, and a mismatched copy is kept as the fallback. A mismatch
whose document *names another paper* -- its own DOI or its own title is a
different one (`names_another_paper`) -- is not assessed: judging it would file
another paper's verdict under this record, so eligibility records it as not
retrieved, with the reason, until the right copy is supplied. A copy that only
fails to show the record's DOI or title is assessed, with the mismatch as a
warning on the retrieval stage, the record and the eligibility decision.

## How eligibility is decided

Each assessor is shown the review question, every inclusion criterion (I1..),
every exclusion criterion (E1..), and any notes the protocol wrote among them
(`domain.eligibility.structure_criteria` separates headings and procedural
rules from criteria). It judges each criterion `met`, `not_met` or
`not_reported`, quoting the passage for every claim and writing, before each
judgement, one line of analysis naming how the text relates to the criterion
(synonym, subtype, broader term, nothing; `REASONING_RULE` in the LLM module,
shared with screening). Two more rules hold for every review: an outcome
criterion is met only by reported results, not by an outcome named as an aim
(`RESULTS_RULE`), and a review or commentary is not the original report of
the studies it cites (`PUBLICATION_TYPE_RULE`). The decision is derived by
`domain.eligibility.aggregate` from the judgements whose quotes are in the
paper. One exclusion shown to apply, or one inclusion shown not met, excludes
that assessor's vote and names the criterion; anything else -- every inclusion
met, or criteria the paper did not settle -- is a vote to include, the unsettled
criteria listed as `not_established`.

Full-text review ends in include or exclude, never "uncertain". The votes counted are those held after the
round of argument where the assessors disagreed and argued, and the first-round
votes otherwise (`consensus.votes_of_record`). A report is
excluded when two or three of the assessors exclude it
(`consensus.FULLTEXT_EXCLUSIONS`), each on a criterion shown to fail by a quote
found in the paper (`consensus._fulltext_outcome`) -- judged by the quote the
exclusion rests on, not by every quote the vote gave: an unfound quote about
another criterion is reported, and flags the decision, but does not undo an
exclusion shown in the paper (`consensus._exclusion_shown`). An exclusion one
assessor did not join is flagged `needs_verification` too. Anything less
includes the report, and unless all three found it eligible outright it is
flagged `needs_verification` for a person, with the criteria not established. A reviewer decides include or exclude too.
An "uncertain" recorded before this rule (a reviewer's, or the automated
"awaiting classification") still counts in PRISMA as awaiting classification
and blocks completion until it is revised.

`reading.for_eligibility` gives the assessors the whole paper -- everything
but the reference list, whose cited titles would "ground" a criterion for a
paper that only cites a study meeting it -- with the account stored as
`text_coverage`. A paper longer than one request (`KHERAD_ELIGIBILITY_MAX_CHARS`,
100k characters by default) is read in `reading.parts`, split at sections; the
assessor judges every criterion on every part and `aggregate` combines them
(met anywhere is met). The assessor is told to read the whole text before
judging and to answer "not reported" only once it has looked throughout, and it
is given at least 6000 output tokens and 300 s to do so.
JATS and HTML full texts are converted to text by `infrastructure.markup`
before anyone reads them.

Where a model is configured, `DocumentDetailsTool` (`read_document_details`)
asks it for any missing field before the paper is assessed, as its own
provenance event. A value is kept only if it is found in the document's front
matter; a failure is recorded and does not hold the paper back. The assessors
then read the paper headed by these details (`tool.prepared_for_review`); their
quotes are checked against the paper alone, not the header.

A route's answer is a lead as well as a copy. Unpaywall and OpenAlex list
every open location they know, repository and preprint versions included, and
each is tried with its version recorded as `copy_note`. A landing page is
followed to the PDF it declares for itself (`citation_pdf_url`, a PDF `link`,
or one meta-refresh hop); a PubMed Central link is read through Europe PMC's
open-access full text, since PMC's own PDF links answer a program with a
browser page. At most four such leads per record. A publisher access page is
not followed, and neither is a page that reserves text and data mining under
the TDM Reservation Protocol (`tdm-reservation: 1`): the attempt says so, and
the report stays not retrieved for a person to fetch.

A reviewer uploads PDFs in bulk on the Search step, one or a whole folder, of
any size, since a paper that is in no record becomes a record there like any
other hand-found paper; or gives one report its PDF on Full-text retrieval,
choosing it by title from the reports retrieval tried and could not get. That
one is attached to the chosen report without matching, and does not stop a
run: while the agents work, the file is stored and queued
(`uploads._queue_for_run`), and the run attaches it on its own thread before
its next action (`apply_queued_uploads`, called through
`Orchestrator.between_actions`), when no tool is in flight to write over it
from an older snapshot. A bulk upload is refused while the agents run --
the records it may add would reopen deduplication and screening under them --
and the Search step's upload card says so until the run pauses. Either way, the page sends each file in 4 MB chunks
(`/api/upload-chunk`) and the server assembles it on disk (`application/service/uploads.py`). Nothing is
matched against the searches or on the file name. The file is stored under its
SHA-256 and read first -- DOI, title, abstract, authors, year, journal, PMID
(`details.document_details`) -- and only then does `recheck.link_document`
compare what it says with the review's records: its DOI, then its PMID, then
its title. A document naming one report sought for full text is attached to it
by the ordinary upload, which records `matched_by`. A document in no record of
the review becomes a record of its own, made from what it says and identified
by another method, exactly as a hand-searched paper is
(`ingest.add_found_record`), with its full text already supplied
(`matched_by: document`): it is compared for duplicates, screened on the
abstract it printed, and only then assessed on its text -- PRISMA's order,
whichever phase the review is in when it arrives (deduplication re-runs even
while screening is still open, and keeps every duplicate decision already
taken). A document naming a record that has not been screened yet is kept for
that record (`awaiting_screening`) and read only if screening includes it;
attaching it does not reopen full-text review, which it is not in. One naming
a record excluded at title and abstract,
several reports, or with no readable title to make a record from, is kept in
`uploaded_fulltext` with what was read from it and the reason, for the
reviewer (`/api/fulltext-assign`, `/api/fulltext-add-record`). An upload made
from a record's page goes to that record, with the recheck kept beside it.

Nothing reads an upload until a phase runs: the workspace does not run the
agents on its own. Each upload therefore carries its progress, derived from
the review and checked by its SHA-256 at every step (`uploads.progress`: not
read, read, assessed, extracted, or why not), and the listing names the phase
to run next. An upload says what it withdrew -- the synthesis, the PRISMA
report, a decision made on the copy it replaces (`config.describe_withdrawals`)
-- and a bulk upload that would replace a copy someone's decision stands on is
held as `would_replace` until the reviewer confirms it.

A paper added as a record of its own is identified by another method, and
PRISMA 2020 draws those in their own column with no screening box. The flow
derives each box's other-methods share (`other_*` in
`domain/derivations/prisma.py`) and the diagram draws the second column; the
title/abstract screening this review gives them anyway is reported under its
own name.

What the full-text assessors and the document-details reader are told is here,
one file each: `fulltext.prompt.yaml` and `document_details.prompt.yaml`;
`evaluator.py` assembles them. A review may reword two pieces of the first,
`results_rule` and `publication_type_rule` (`domain.config.EDITABLE_PROMPTS`).
