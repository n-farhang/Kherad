# Kherad — Technical Architecture

How Kherad 0.4.0 is built and why each technology was chosen. For engineers
who maintain, extend or deploy it. Known gaps are listed in [§12](#12-gaps).

---

## 1. Overview

Kherad runs a systematic review as a fixed sequence of PRISMA 2020 phases.
Language models give advisory judgments inside each phase; people make the
decisions of record; every step is written to an append-only ledger.

```text
  interfaces/      CLI (kherad …) and an HTTP JSON API that serves ui/
       │
  application/     the run loop, the human-review service, automation
       │
  agents/<phase>/  agent.py decides the next action, tool.py does it,
       │           evaluator.py calls the model, verification.py checks quotes
  infrastructure/  SQLite store, model clients, documents, web, configuration
       │
  domain/          pure rules: contracts, policy, statistics, derivations
```

Layers import in one direction only, `interfaces → application → agents →
infrastructure → domain`; `tests/architecture/test_layers.py` fails the build otherwise.

Two invariants hold everywhere:

1. **Every write is an event.** The state document is a view of the ledger, and
   replaying the ledger at completion must reproduce it
   (`domain/audits.py:ledger_reconstruction_audit`).
2. **No model writes a decision.** Model output is stored as advisory content or
   as the input to a human checkpoint.

---

## 2. Technologies and why they are used

| Technology | What it is | How Kherad uses it |
| --- | --- | --- |
| **Python 3.12** (stdlib first) | The implementation language | Six runtime dependencies besides the standard library: `requests`, `pymupdf4llm`, `openai`, `anthropic`, `pyyaml`, `pydantic`. Fewer dependencies mean fewer things to audit in a research tool. |
| **SQLite** (WAL mode) | An embedded, single-file SQL database | One database file per review. WAL (write-ahead logging) lets the UI read while a run writes; `BEGIN IMMEDIATE` takes the write lock before reading, so two writers cannot act on the same state. No database server to install. |
| **Event sourcing** | Storing every change as an immutable event, and deriving current state from the events | The `provenance_events` table is the ledger; `state_json` is a materialised view written in the same transaction. Any decision can be traced to the inputs, model and prompt that produced it. |
| **Pydantic v2** | Typed, validated data models | `Action`, `Observation` and `HumanDecision` cross every boundary and land in the ledger, so they are validated. The configuration schema (`config/models.py`) is also Pydantic. |
| **YAML** (PyYAML) | A human-readable data format | Every prompt is a `<name>.prompt.yaml` file with a version; all defaults live in one `defaults.yaml`. Prompt changes show as file diffs, and provenance records the prompt version. |
| **OpenAI-compatible chat completions** | The de-facto HTTP API for language models | One client (`infrastructure/llm.py`) talks to local servers (Ollama, vLLM, LM Studio), OpenAI, Gemini and OpenRouter. JSON mode makes answers machine-readable. |
| **Anthropic Messages API** | Anthropic's native API for Claude models | `anthropic_messages.py`, so Claude models can be assessors with adaptive thinking. |
| **Ollama** | A local model server | Runs open-weight models on the reviewer's GPU, so papers never leave the machine. Needs `OLLAMA_NUM_PARALLEL=3` because three assessors are asked at once. |
| **9router** | A local gateway that forwards requests to many hosted providers | Access to free hosted models without per-provider accounts. Data leaves the machine. |
| **Function (tool) calling** | A model API feature where the model picks a named function and its arguments | Optional phase agents (`KHERAD_AGENTIC=1`) choose among a phase's tools within a budget. |
| **Scholarly APIs** | PubMed E-utilities, Europe PMC, OpenAlex, Crossref, Semantic Scholar, IEEE Xplore, Scopus | Database search, run with each database's own verbatim query. ACM, Web of Science, Embase and Cochrane come in as RIS, BibTeX, CSV or MEDLINE exports. |
| **Open-access full-text routes** | Europe PMC, Unpaywall, CORE, OpenAlex, Springer Nature; Elsevier and Wiley TDM with the deployment's key | Full-text retrieval, open access first. A 401/403 ends a route and is never worked around. |
| **pymupdf4llm** | A PDF-to-Markdown converter built on PyMuPDF | Turns each PDF into the Markdown every agent reads. JATS XML and HTML are converted the same way. |
| **OCR** (Mistral OCR, PaddleOCR, a local vision model) | Optical character recognition for scanned pages | Off unless `KHERAD_OCR` is set, because sending a full text to a third party is a decision. It reads only what the text layer cannot give: a scanned PDF, a page that is an image, and a page whose conversion failed (`page_quality.py`: under half the page's text kept, or over 2% unreadable glyphs, as in equations set in a symbol font). Each such page is read in its place, the rest keep the converter's text, and OCR text is marked as such. A scan's own invisible OCR layer is read without a backend. `KHERAD_OCR_ALL=1` reads every page by OCR instead. |
| **Random-effects meta-analysis** (REML, Hartung–Knapp–Sidik–Jonkman) | Standard methods to pool effect sizes across studies that differ | `domain/evidence/meta_analysis.py`, written in plain Python and tested against published worked examples. DerSimonian–Laird and Paule–Mandel are available. |
| **PRISMA 2020** | The reporting standard for systematic reviews | The flow diagram counts are derived from the decisions of record; a report is refused if the counts do not reconcile. |
| **`http.server`** (stdlib `ThreadingHTTPServer`) | Python's built-in HTTP server | The JSON API and static UI. Token and cookie authentication, optional TLS, cross-site request checks. Enough for a single-team workspace on loopback. |
| **scrypt** (`hashlib.scrypt`) | A memory-hard password hashing function | Reviewer account passwords. |
| **Plain ES modules** | Browser-native JavaScript modules, no bundler or framework | The UI in `ui/`: no build step, nothing to compile, one page per stage. Tested in Node with jsdom. |
| **Docker / Compose** | Containers | One image with the package and UI; an optional profile runs Ollama with GPU access. |
| **unittest, ruff, mypy** | Test runner, linter, static type checker | Every change passes all three. |

---

## 3. Repository layout

```text
src/kherad/
  domain/             what a review is; no I/O
                        contracts.py (Action, Observation, Tool, Agent, HumanDecision),
                        config.py (the versioned protocol), execution.py (phase tables,
                        gates, controls), audits.py, consensus.py (three votes -> summary),
                        grounding.py (is a quote in its source), eligibility.py, recall.py,
                        study.py, model_slots.py, services.py (closed sets as enums),
                        report_facts/ (each number a report states, named, with its source),
                        evidence/ (metrics, conversions, meta-analysis),
                        state/ (ExecutionPolicy, ReviewState), derivations/ (what the UI shows)
  infrastructure/     what talks to the outside
                        store/ (SQLite ledger and state), llm.py, anthropic_messages.py,
                        tool_chat.py, providers.py, prompts.py, config/ (defaults.yaml,
                        settings.py: the only os.environ reader), env.py, web.py,
                        documents.py, page_quality.py, page_furniture.py, markup.py,
                        ocr.py, vision.py, accounts.py
  agents/             one folder per phase, nothing at the top level:
                        search/ dedup/ screening/ fulltext/ extraction/ risk_bias/
                        synthesis/ reporting/ planning/ study/
  application/        the use cases
                        orchestrator.py (the one run loop), service/ (HumanReviewService,
                        the authority boundary), orchestration/ (the phase table),
                        agentic/ (optional tool-calling sessions), composition.py,
                        registry.py, policy.py, automation.py, supervisor.py, mock.py
  interfaces/         http/ (server, auth, request bodies), cli/ (one module per command)
ui/                   outside the package, imported by nothing
tests/                about 2,000 unittest tests, plus the UI's under tests/js/
docs/                 architecture, models, contributing, security
```

Each phase folder has `agent.py` (what next), `tool.py` (doing it),
`evaluator.py` (the model call), `verification.py` (quote checks),
`<name>.prompt.yaml` and a `README.md`.

---

## 4. The run loop and persistence

```text
Orchestrator.run():
  loop:
    state  = store.get_state()
    stop if completed | blocked | awaiting a person
    action = planner.choose_action(state)        # pure function of state
    if action.requires_human: open a checkpoint; return
    observation = tools[action.tool].execute(state, action)
    record_event(action, observation)            # event + state delta, one transaction
```

Agents decide; tools act. A tool changes state only through
`observation.result["state_update"]`, a per-record delta merged one level deep.
Because `choose_action` reads only persisted state, a run resumes correctly
after a crash or restart. Failures are retried a bounded number of times, then
the review is `blocked` until a reviewer resumes it with a note.

One SQLite file per review, `<data-dir>/<review-id>/review.sqlite3`:

| Table | Holds |
| --- | --- |
| `reviews` | the materialised state and protocol version |
| `provenance_events` | the ledger: inputs, outputs, model version, prompt version, sources, decision, human review |
| `bibliographic_records` | deduplicated records |
| `database_occurrences` | one row per paper per database per search batch |
| `search_batches` | every search, import and update, append-only |
| `deduplication_decisions` | identifier matches with method and confidence |

Full texts are stored under `artifacts/`, each PDF with its converted `.md`.
Copy a database with `ReviewStateStore.backup(path)`, not `cp`.

---

## 5. Phases

The phase order is a state machine (`agents/planning/baseline.py`), not a
model: an agent free to skip deduplication would deviate from the protocol.
An optional model planner may flag or escalate but never reorder.

| Phase | What happens |
| --- | --- |
| **Search** | Each protocol query runs verbatim on its database. A search strategist may propose one revision, probed before the reviewer approves. Every search is a batch; updates add records without touching earlier decisions. Citation searching uses OpenAlex. |
| **Deduplication** | Shared DOI, PMID or PMCID merge; a shared title with different identifiers goes to a person. |
| **Screening** | Three assessors, ideally from three model families, give per-criterion judgments with quotes. An unfound quote makes that judgment `unclear`. Votes summarise as 3/3, 2/3 or no consensus; a tie is never broken by code. A person decides unless the protocol makes the phase automated. |
| **Full text** | Retrieval by route order, identity checks on every document, then eligibility as in screening. A report without full text is *not retrieved*, never *excluded*. |
| **Extraction** | The model copies numbers with their source sentences; code checks them (events above participants, an interval excluding its estimate, arms summing past the study). |
| **Study linking** | Reports are linked to studies by registration identifier; weaker matches wait for a person. |
| **Risk of bias** | One of five frameworks by study design; one quote per domain judgment. |
| **Synthesis** | Results are mapped to a closed registry of metrics, standard errors derived with recorded assumptions, and pooled only when the protocol allows it and two or more independent studies have verified estimates. |
| **Reporting** | PRISMA 2020 counts from the decisions of record; recall against `validation.known_relevant` when given. |

Each phase can be paused, stopped, resumed, re-run or reset from the UI; a
reset keeps the withdrawn outputs in the ledger.

---

## 6. Who decides

`domain/state/policy.py:ExecutionPolicy` is read once from the protocol: a
`mode` (`human_in_loop`, `step_by_step`, `automated`) and one
`human_checkpoints` list. The tool that raises a checkpoint and the runner
that answers it read the same list. Defaults in the human modes: `screening`,
`eligibility`, `risk_bias`, `final`.

- `evidence_human_review` is never resolved by automation.
- `complete_review` is signed off by the runner only when the review is
  automated and `final` is not listed; it is then recorded `automated: true`.
- The decision of record is read through
  `derivations/records.py:final_decision`: the person's decision, else the
  automated one only where the policy makes that phase automated. The two live
  in separate fields.
- Up to two named reviewers can screen blind to each other; a disagreement is
  a recorded conflict one of them resolves with a reason.
- Protocol fields freeze when the criteria are approved; `extraction_schema`
  and `synthesis_strategy` stay editable.

`application/service/` is the authority boundary: every human action
(decide, revise, resolve a gate, run, reset, import) goes through it and
becomes an event.

---

## 7. Models

Each model role (three screeners, three full-text assessors, extraction, risk
of bias, synthesis, search strategist, planner) is a slot holding a reference:
a bare name for the local endpoint, or `9router:`, `openai:`, `anthropic:`,
`google:`, `openrouter:` plus a model. Provenance records the model requested
and the model that answered.

- Three copies of one model count as one opinion: agreement is independent
  only between three different models.
- Local servers are probed before use; a server that is down stops the phase
  with a reason instead of retrying.
- Retrieved text is wrapped in an `<untrusted_document>` block with an
  instruction to ignore embedded directives, and every quoted span is checked
  against the source.
- Without any model, labelled keyword placeholders run, and the completion
  audit refuses to sign off.

Recommended setups and the catalogue: [`models.md`](models.md).

**What leaves the machine.** A local model sends nothing out. A hosted or
9router model receives what its role reads (protocol, abstracts, full texts);
Mistral OCR receives the PDF. The workspace asks before a third-party provider
is saved. See [`DISCLAIMER.md`](DISCLAIMER.md).

---

## 8. Configuration

Three kinds of value, three homes:

| Kind | Home |
| --- | --- |
| Closed sets the code branches on (routes, sources, providers) | enums in `domain/services.py`, `domain/model_slots.py` |
| What is known about each member, and every default | `infrastructure/config/defaults.yaml`, read with `config()` |
| What this deployment chose, and secrets | environment / `.env`, read only in `settings.py` |

Main variables (full list in `.env.example`):

| Variable | Effect |
| --- | --- |
| `KHERAD_LLM_MODEL`, `KHERAD_LLM_BASE_URL` | the local endpoint and default model |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `NINEROUTER_API_KEY` | hosted providers |
| `IEEE_API_KEY`, `SCOPUS_API_KEY`, `OPENALEX_EMAIL` | search sources |
| `KHERAD_FULLTEXT_NETWORK`, `UNPAYWALL_EMAIL`, `SPRINGER_API_KEY`, `CORE_API_KEY`, `ELSEVIER_API_KEY`, `WILEY_TDM_TOKEN` | full-text routes |
| `KHERAD_OCR`, `KHERAD_OCR_ALL`, `KHERAD_VISION_*` | scanned PDFs, image pages and pages that converted poorly; with `KHERAD_OCR_ALL=1`, every page |
| `KHERAD_AGENTIC`, `KHERAD_AGENTIC_*` | phase agents and their budgets |
| `KHERAD_TOKEN`, `KHERAD_DATA_DIR`, `PORT` | serving |

---

## 9. HTTP API and UI

One server serves every review under the data directory. Per-review routes
are under `/api/r/<review-id>/`; `/api/reviews` lists, creates, archives and
deletes reviews. All JSON; errors are `{"error": …}`.

| | Routes |
| --- | --- |
| Read | `overview`, `queue[?phase]`, `status`, `config`, `prisma`, `sources`, `records[?stage&decision&q]`, `records/<id>`, `provenance/<id>`, `document/<id>`, `events`, `phases`, `search-batches`, `study-links`, `credentials` (booleans only), `models`, `prompts`, `fulltext`, `uploads`, `synthesis/tables`, `risk-of-bias/tables`, `protocol/export` |
| Decide | `decisions`, `gate`, `revise`, `resume`, `reset`, `duplicates`, `study-link`, `risk-framework` |
| Run | `run`, `run/{pause,stop,resume}`, `phase/{run,reset,pause,stop,resume,rerun}` |
| Evidence in | `search`, `new-search`, `hand-search`, `import`, `citation-chasing/{preview,import}`, `fulltext-upload`, `upload-chunk`, `fulltext-assign`, `fulltext-add-record(s)`, `retrieve` |
| Session | `login`, `logout`, `password`, `session`, `session/reviewer` |

**Security.** A random access token per server, exchanged for an `HttpOnly`,
`SameSite=Strict` cookie; `Authorization: Bearer` for scripts. Cross-site
POSTs are refused by `Origin`, `Sec-Fetch-Site` and content type. Binding
beyond loopback requires TLS. Refusals go to `logs/workspace.log`.

**UI.** Plain HTML, CSS and ES modules, no build step. Every value shown is
derived on the server by pure functions in `domain/derivations/`; the browser
computes no review fact. One colour palette with light and dark values, checked
for contrast by a test.

---

## 10. Running

```bash
uv sync --extra dev                                    # add --extra ocr | --extra paddle for scanned PDFs
.venv/bin/kherad init --config my_review.json --data-dir data/reviews
./run-workspace.sh                                     # every review under data/reviews, port 8080
.venv/bin/kherad auto --config <protocol> --data-dir data/reviews   # one unattended advance
.venv/bin/python examples/research_demo_review.py --stop-at screening --serve   # offline demo
fuser -k 8080/tcp                                      # stop the workspace
```

`run-workspace.sh` logs to `logs/workspace.log` and starts 9router when
`NINEROUTER_API_KEY` is set. Docker: `compose.yaml` runs the workspace on the
host network with reviews in `./data`; the `ollama` profile adds a GPU model
server.

---

## 11. Testing

About 2,000 unittest tests, ruff and mypy check every change. Tests never touch the network: adapters, HTTP sessions
and model clients are injected. Guards that keep the design in place:

| Test | Guards |
| --- | --- |
| `test_layers.py` | import direction between layers |
| `test_config.py` | no address, route or `os.environ` read outside configuration |
| `test_prompt_files.py`, `golden/prompts.json` | every prompt is a YAML file; any change shows as a diff |
| `test_golden.py` | derivations and HTTP responses for the demo review |
| `test_evidence_statistics.py` | meta-analysis formulas against published examples |
| `test_human_authority.py` | no automation resolves an evidence decision |
| `test_function_length.py` | function length only shrinks |
| `test_composition.py` | §3 of this document names every top-level package |

---

## 12. Gaps

| | Status |
| --- | --- |
| Blinded screening (agent votes hidden until the reviewer decides) | Not implemented; votes are labelled advisory and folded away |
| Inter-rater agreement (kappa) | Not implemented; agreement shown per record |
| Study identity without a registration identifier | Partial; an automated run may overcount studies |
| Meta-analysis | Pairwise random effects only; no network meta-analysis, publication-bias tests or GRADE |
| Search coverage | Four databases import-only; no trial registries or grey literature |
| PRISMA rows for ongoing or awaiting-classification studies | Not implemented |
| Placeholder evaluators | Keyword stand-ins without a model; labelled, not evidence |
| Protocol amendments | Do not invalidate dependent results automatically |

---

## 13. Related documents

[`models.md`](models.md) ·
[`phase-agents-v0.4.0.md`](phase-agents-v0.4.0.md) ·
[`../src/kherad/README.md`](../src/kherad/README.md) ·
[`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) ·
[`DISCLAIMER.md`](DISCLAIMER.md)
