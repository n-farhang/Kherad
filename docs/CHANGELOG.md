# Changelog

## 0.4.0

- OCR reads the pages a PDF's conversion failed on, in their place, and the
  rest keep the converter's text. A page fails when the conversion holds less
  than half the text the page shows, or more than 2% of its characters are
  unreadable glyphs (U+FFFD, `(cid:N)`, private-use: equations in a symbol
  font, a table's plus and minus signs). On the 474 stored PDFs that is 67 of
  5,407 pages, in 29 PDFs. It happens only when `KHERAD_OCR` names a backend;
  without one the page keeps its conversion and says it reads poorly.
- A scanned PDF that carries an archive's invisible OCR text layer is read
  from that layer. The converter keeps visible text only, so a page with a
  visible download stamp over the scan read as nearly empty: a 1983 BMJ
  article gave 1,692 characters of about 23,000, and the PDF fallback did not
  fire because every page had some text. A page counts as such a scan when one
  image covers it and its hidden text outweighs its visible text. Its text is
  marked as another reader's OCR. Hidden text on a born-digital page is still
  left out. Conversions cached before this change are not redone.
- `KHERAD_OCR_ALL=1` reads every page of every PDF with the `KHERAD_OCR`
  backend, one page at a time, even where the PDF carries text, as AgentSLR
  reads full texts. Off by default. The text is marked as OCR and cached apart
  (`<name>.ocr.md`); the vision backend is asked for the headings and to leave
  out running heads (vision prompt v2). Set without a backend, a PDF is refused
  rather than read from its text layer.
- QUADAS-2 is applied as the published tool, no longer as an adaptation: a
  diagnostic accuracy study is asked its eleven signalling questions (yes, no
  or unclear, each with the quote it rests on), and each domain's risk of bias
  is derived from the answers by one stated rule (every yes: low; any no:
  high; otherwise unclear), since the tool leaves the rule to review authors.
  A "yes" with no quote, or with a quote that is not in the paper, is read as
  unclear. Concerns about applicability are judged against the review question
  and stored apart from risk of bias; the tables do not show them yet. The
  instrument's version is 2.0 and its first domain is now `patient_selection`.
- Runs the same on Linux, macOS and Windows: every text file is checked out
  with LF endings (`.gitattributes`), so a Windows clone no longer breaks the
  container's entrypoint or the golden fixtures; the private JSON writer no
  longer needs `os.fchmod`, which Windows lacks before Python 3.13; the
  launcher falls back to a recorded process id where neither `fuser` nor
  `lsof` exists; and the README has the PowerShell commands.
- The page says when `kherad live` is advancing the review: the supervisor
  writes a heartbeat beside the review, and the workspace shows "kherad live
  working" or "attached", marks the phase it is in as running, and does not
  offer Run for work already under way. A second Ctrl-C stops `live` at once;
  the first waits for the step in progress.
- Docker works on Docker Desktop: `compose.yaml` publishes the port on
  loopback instead of sharing the host's network, which macOS and Windows do
  not have (the container was healthy and nothing answered).
  `compose.host.yaml` keeps host networking for Linux. The entrypoint points a
  loopback model address at the host and refuses an unwritable data directory
  with the command that fixes it.
- `kherad doctor` says whether each configured model can be reached and what
  to install when not; `run-workspace.sh` and the container run it at start.
- `run-workspace.sh` runs on macOS, where it used to report a started server
  as failed, and names the missing prerequisite instead of failing on it.
- The README has both install routes step by step, with what a working start
  prints, and a troubleshooting table.
- Say on start when no model is configured: `kherad serve`, `auto` and `live`
  print a warning that the review is running on heuristic placeholder
  evaluators, which until now showed only as a banner in the page and a refusal
  at sign-off; `run-workspace.sh` repeats it, and the evaluators in use, in the
  terminal. The README says the same, and documents the free 9router models'
  empty answers and the limits of agentic mode.
- The Docker image carries the LICENSE, and its healthcheck follows `PORT`.
- Say that sending a review to an external model is the responsibility of
  whoever runs it: `DISCLAIMER.md` sets out what each kind of model is sent and
  what free and commercial providers may do with it, the README and
  `.env.example` summarise it, and the Protocol page shows it beside the model
  settings and asks once per provider, in each browser, before a third-party
  model is saved.
- Add opt-in phase-scoped native tool calling within the existing persisted
  orchestrator, with bounded turns and resumable task histories.
- Enforce current-task authorization and separate title/abstract evidence from
  full-text access; reject model-supplied paths, URLs, records and unknown tools.
- Let retrieval choose configured OA routes, recover after failures and require
  identity verification for downloaded copies.
- Add source inspection and evaluator-local validation feedback for bounded
  repair, retaining independent votes, uncertainty and human checkpoints.
- Let the search agent probe candidate queries (one page, nothing imported),
  compare them and send one validated, probed revision to the reviewer's
  existing approval gate, which now shows the queries it compared.
- Run the phase's own assessment once when an agent stops or spends its budget
  without assessing, instead of blocking the review; screening evidence returns
  the whole title and abstract, and document search matches single words.
- Save a review's protocol, criteria and search as a JSON template, and start a
  new review from one or load one into a review whose criteria are not yet
  approved; the import is a `protocol_template_imported` ledger event naming
  its source.
- Add citation searching: the reference lists and citing articles of the
  included studies, from OpenAlex, reported under other methods. Candidates
  are previewed first and only the ones the reviewer ticks go to screening;
  works outside the date limits or of a type not asked for are left out and
  counted by reason, and citing articles are off by default.
- Fix three ways a workspace search silently came back short: a date range
  dropped every PubMed record (PubMed's "2026 Jan 5" compared as text sorted
  before "2026-01-05"), a blank override query was searched as the word
  "None", and the page limit defaulted to 5 pages, stopping at 500 records.
  The limit now defaults to its ceiling of 50 pages, and a query containing
  typographic quotes is refused rather than searched.
- Stop re-running a screening assessment because an evaluator voted
  uncertain; at title and abstract that is a result. Evidence that cannot be
  found in the source still triggers a retry.
- Retrieval follows the leads a route returns: every open location Unpaywall
  and OpenAlex list (with the copy's version recorded), a landing page's
  declared PDF, one redirect hop, and PubMed Central links read through Europe
  PMC. Pages that reserve text and data mining (TDMRep) are not followed.
- Add a vision reader for PDFs: `KHERAD_OCR=vision` reads scanned PDFs, and
  `KHERAD_VISION_TABLES=1` reads the pages with tables or figures during
  extraction. Values found only in a transcription are marked as such.
- The vision reader asks again with twice the room when a page's
  transcription is cut off at its output budget, up to 16,000 tokens. A model
  that drafts the page in its reasoning first spent the whole 4,000 there and
  returned nothing: on the MedSR runs, 19 of 104 pages with a table or a
  figure were transcribed. A reply cut off while repeating itself is still
  given up.
- Run a phase to its end from the Run button. It stopped at the orchestrator's
  200-step bound, about 125 screened records, with nothing reporting that it
  had; the unattended runner already carried on past it.
- Never include or exclude a report at full text without its full text. The
  outcome of a report that was not retrieved, or cannot be read, is
  `not_retrieved`: unattended reviews recorded an automated "exclude" and
  reviewers were offered one, and every view but the PRISMA count showed it as
  excluded. Stored entries are read as `not_retrieved`; the ledger is unchanged.
- Look up a DOI for a record that has neither DOI nor PMID before retrieving
  it: an arXiv number on the record, or an exact OpenAlex title match within a
  year, kept as `resolved_identifiers`. On one review this gave 40 of 49 such
  records a DOI and 24 of them a full text. `OPENALEX_API_KEY` is honoured.
- Match an imported full text on its DOI or PMID even when a second record
  carries the same title (the same paper entered twice); say which, for
  deduplication. Say on the import card that a completed review accepts no
  full text until a new configuration version; log every refused request.
- Treat a record with no identifier and the same title as an identified record as
  its duplicate (automated reviews resolve it; the identified record is kept), let a
  person revise an automated deduplication resolution with a note, and withdraw a
  duplicate's screening, retrieval and later entries so it stops counting.
- Create new reviews fully automated by default, written out as their execution
  policy so it is a recorded, changeable choice; the settings form defaults to it
  too. A protocol that names its own policy keeps it, and reviews without one keep
  the meaning they always had.
- Add provisional reporting notes referencing mechanically computed report fields.
- Keep only a summary of each closed agent session in the state document; the
  full transcript stays in the ledger checkpoints.
- Preserve existing phase sequencing, deterministic synthesis and PRISMA accounting.
