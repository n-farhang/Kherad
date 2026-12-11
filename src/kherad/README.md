# Agentic review workflow

A domain-neutral, state-driven systematic review: the workflow is persisted, every
step is a provenance event, and the decisions that determine what enters the
evidence base belong to a human.

Modules are grouped below by the role they play, because the role is the design.

## The layers

Five, and the dependencies point one way: `interfaces → application → agents →
infrastructure → domain`. `tests/architecture/test_layers.py` fails a build where one points
the other way, which is the answer to the thirteen import cycles this package
used to have.

| Layer | What lives there |
| --- | --- |
| `domain/` | The rules, and no I/O. `config.py` is the versioned protocol; `state/` the state document, its keys and its update builders; `contracts.py` the `Action`, `Observation`, `Agent`, `Tool` and `HumanDecision` the whole system is built from; `derivations/` turns state plus the ledger into stage statuses, PRISMA counts and warnings as pure functions; `audits.py` the cross-phase and ledger-replay checks; `grounding.py` and `consensus.py` the rules for evidence and for three votes; `protocol_template.py` what a saved protocol carries and when a file is one; `publication_dates.py` whether a date as a database writes it falls inside a search's date limits; `run_environment.py` whether a run's environment is new and what the report says about the ones a review used. |
| `infrastructure/` | Where the outside world is. `store/` is the append-only SQLite ledger and the materialised state, written in one transaction with `BEGIN IMMEDIATE` before the read so concurrent writers cannot lose a decision; `llm.py` the model client; `environment.py` the code, runtime and model settings a run executes under, read once per process; `documents.py` what an agent is allowed to read; `vision.py` a vision model reading page images, for scans and for tables and figures; `env.py`, `ocr.py`. |
| `agents/` | One folder per phase — `search/`, `screening/`, `fulltext/`, `extraction/`, `risk_bias/`, `synthesis/`, `reporting/`, `dedup/`, `planning/`, `study/` — and inside each, `agent.py` decides what happens next, `tool.py` does it, `evaluator.py` holds the model call, `verification.py` checks the quoted evidence. |
| `application/` | `orchestrator.py` is the only execution loop: choose an action, run the named tool, record the event, repeat. `orchestration/table.py` sequences the PRISMA phases as a state machine over persisted flags — deliberately not a model, because an agent free to skip deduplication is a protocol-deviation generator. `service/` is the reviewer-facing service and the authority boundary; `automation.py`, `supervisor.py`, `registry.py`, `composition.py`. |
| `interfaces/` | `http/` serves the JSON API and the workspace; `cli/` is `kherad`. Nothing below this layer knows either exists. |

The UI is not in this package at all: it lives in `ui/` at the repository root,
and nothing in `kherad` imports it.

## Capabilities the workflow can call

`Tool` implementations: one job each, a schema, and an `Observation` that says what
happened. Executing one writes a provenance event.

`search/` (adapters for PubMed, Europe PMC, OpenAlex, Crossref, Semantic Scholar,
IEEE Xplore, Scopus; import-only for ACM DL, Web of Science, Embase, Cochrane),
`fulltext/retrieval.py`, `extraction/tool.py`, `fulltext/tool.py`, `risk_bias/tool.py`, `synthesis/tool.py`,
`reporting/tool.py`.

## Specialised agents

Local loops with deterministic routing and a model only where judgement is
required. `search/agent.py` searches, observes each database's yield, and asks
`search/strategist.py` to reason about a shortfall — a proposal is validated
mechanically and taken to a human gate, because changing a query changes the
protocol. `agents/screening/`, `agents/fulltext/agent.py` and
`agents/risk_bias/agent.py` follow the same shape.

Screening runs three evaluators. They are only independent when they are
*distinct* — `agents/screening/tool.py` records `replicated_single_evaluator` when they
are not, and the workspace surfaces it. Three personas over one model produce
correlated errors and a consensus that measures nothing.

## Verification

`agents/screening/verification.py`, `agents/extraction/verification.py`,
`agents/risk_bias/verification.py`, over the rule in `domain/grounding.py`: an evidence span must appear verbatim in the source
text, and an exclusion without evidence is refused. This is the floor that checks
the model, so it can never be the model.

## The autonomous runtime

| Module | Responsibility |
| --- | --- |
| `application/automation.py` | Resolves the process checkpoints and hands back at the two that are judgments: each include/exclude decision, and the final approval. Refuses to approve a search that found nothing, or to invent a risk-of-bias adjudication. Everything it resolves is marked `automated` in state, in the ledger and in the PRISMA disclosure, so an automated approval can never read as a reviewer's. |
| `application/supervisor.py` | The live loop. Advances the review on its own clock so the reviewer is a participant, not the scheduler. Idle polling writes nothing to the ledger. |
| `agents/planning/digest.py` | What the planner is allowed to see: a bounded projection plus a read-only lens. The brief is the same size for ten records and ten thousand. Lens reads are not events. |
| `agents/planning/llm_planner.py` | The model at the planning seam. Wraps the deterministic planner and may `proceed`, `flag`, or `escalate` — it cannot invent an action, reorder a phase, or touch a human checkpoint. Falls back to the deterministic planner when the endpoint is absent or answering badly. |

## The human surface

`interfaces/http/` serves the API and the workspace; `application/service/`
owns the authority boundary:

* `submit` records a record decision; `resolve_gate` refuses to touch one.
* `resolve_gate` also refuses a phase-completion gate while any record in that
  phase has no human decision, so no path — reviewer or runner — carries
  undecided records into the next phase.
* `Orchestrator.approve_human` rejects an evidence decision flagged `automated`.
* A gate is decidable from what is already persisted. The card a reviewer
  answers is built from state and the ledger by `domain/derivations/`, and
  nothing on the path that serves it -- the derivations, the queue, decision
  and view services, `interfaces/http/` -- calls a model. Anything a model
  writes *about* a gate, such as a summary of why the agents disagree, is
  produced beforehand and stored, or arrives afterwards as its own update; a
  gate never opens late, or not at all, because a model was slow, down or
  wrong. `tests/interfaces/test_posture.py` fails if a model client is imported on that
  path.
* No model commentary sits in front of an evidence decision. A model's
  explanation of a screening or eligibility gate would be a fourth vote that
  is not independent of the three it summarises, placed where it anchors the
  person. The card shows the three recommendations, their quoted evidence and
  whether each quote was found in the source; the reviewer weighs them.

Access is by a token minted per `serve` and exchanged for an `HttpOnly`,
`SameSite=Strict` session cookie; cross-origin and non-JSON posts are refused.
The workspace gives each stage its own page and splits screening into counted
tabs, including **agent conflicts** — the records the three agents did not agree
on.

## Running it

```bash
kherad init --config examples/readmission_ml_review.json --data-dir data/reviews
kherad serve <review-id> --data-dir data/reviews   # workspace
kherad live  <review-id> --data-dir data/reviews   # supervisor
```

`serve` and `live` are meant to run together: the supervisor advances the review
while the reviewer works through the queue in the browser.

Offline demonstrations, no literature sources touched:

```bash
.venv/bin/python examples/research_demo_review.py --stop-at screening --serve
```

LLM evaluators are used when `KHERAD_LLM_MODEL` names a model and either
`KHERAD_LLM_BASE_URL` (a local endpoint, no key needed) or a provider key is set,
and heuristic placeholders otherwise — labelled as such in provenance either way,
and announced by `serve`, `auto` and `live` when they start.
The planner is configured separately (`KHERAD_PLANNER_MODEL`,
`KHERAD_PLANNER_BASE_URL`), pointing at any OpenAI-compatible endpoint.

## Phase agents (0.4.0)

`application/agentic/` wraps existing phase tools with persisted, bounded model
turns. `infrastructure/tool_chat.py` performs one native tool-calling request.
See [the execution contract](application/agentic/README.md) for evidence access,
validation, recovery and budget boundaries. Enable with `KHERAD_AGENTIC=1`.
