# Phase-scoped agent execution

Version 0.4.0 adds an opt-in model controller around the existing phase tools.
It does not replace the methodological planner or open another execution loop.
Each call to `PhaseAgentTool.execute` performs at most one controller turn and
one permitted capability. The existing orchestrator commits the observation
and its session update together.

- `composition.py` wires wrappers only when `KHERAD_AGENTIC=1`.
- `settings.py` defines validated deployment budgets.
- `scope.py` rechecks the baseline planner's currently authorized action,
  projects permitted evidence, and fingerprints task inputs.
- `capabilities.py` exposes phase-specific native function schemas and validates
  arguments again on the server. Models cannot supply paths, URLs or record IDs.
- `runner.py` persists conversations, budgets, proposals and tool outcomes in
  `StateKey.AGENT_SESSIONS`. A terminal result uses the original tool's output,
  including its human-review requirements.
- `assessment.py` supplies source excerpts and each evaluator's own prior
  validation feedback through isolated client copies. No peer votes are supplied
  to an independent assessment. Existing explicit deliberation remains separate.
- `retrieval.py` lets the model choose a configured OA route once per task,
  after the runner has tried the reviewer's own file (`supplied_artifact`)
  without asking it: a file the reviewer supplied is the copy the review
  means to read, and is never one choice among several;
  downloading, inspection, access-denial handling and identity checks remain
  deterministic. The agent's route list excludes subscription APIs.
- When an assessment fails because an evaluator's model keeps failing, the
  tool names the slot and the model, and the agent decides the recovery:
  `retry_with_model` moves that slot to another of that phase's models (the
  phase's own slots, the deployment's own model, then
  `screening_policy.fallback_models` -- never a model the review names only for
  another role), moving every failing slot in one retry; or, at screening and
  full-text eligibility, `set_aside_for_reviewer` leaves the item to a person
  with the reason. Extraction is never set aside: nobody can enter one by hand,
  so an empty one would be signed off as data. A set-aside report opens a
  reviewer's checkpoint whatever the policy; a set-aside screening record waits
  in the queue, and the screening-complete gate refuses while it is undecided.
  Both keep any decision already made, and are refused when nothing failed or
  when every evaluator failed because its provider is unavailable (an outage
  stops the review).
- If the agent stops on such a failure anyway, the runner does not block on
  it: once, it moves each failed slot to a model of the phase that slot has not
  run on -- another provider's first -- and assesses again with the tool's own
  retries; if that fails too, it sets the item aside. The substitution is
  recorded on the vote (`model_version`) and in `agent_execution.recoveries`
  (marked automatic), and a panel's independence is worked out again from the
  models it now has.
- `search.py` lets the search agent test candidate queries before it proposes
  one. `probe_query` asks a database in the review for one page and imports
  nothing; a query that fails the mechanical checks is not sent at all.
  `propose_revision` accepts only a query probed in this session, validated,
  for a database the reviewer has not already refused, within the revision
  budget. It writes `pending_revision` with that probe attached, so the search
  delegate goes straight to the `approve_search_revision` gate, where the
  reviewer also sees every query the agent compared. `conclude_search` records
  the conclusion, and the search-complete gate follows as before. These tools
  appear only when the search tool's adapters are wired in.

The first assessment of each task is provisional until its validators run.
Failed extraction quotes can be investigated and repaired. Persistent uncertainty
is committed with the existing conflicts and reviewer requirements. A missing
retrieval remains not retrieved, never a model-generated eligibility exclusion.
At screening an uncertain vote is a result, not a validation failure: the
title and abstract did not say enough, and the protocol's uncertainty rule
applies. Only evidence that cannot be found in the source sends a screening
assessment back for another attempt. At full text an uncertain vote can still
be investigated, because the paper can be searched for what is missing.

A screening agent sees only title, abstract and whitelisted bibliographic
metadata. It cannot request a full paper, another record, an arbitrary file, or
a network tool. Full-text evidence tools resolve the current record's stored
artifact in code. Reading scanned pages still requires the existing explicitly
configured OCR backend; this release does not silently send documents elsewhere.

## Budgets and recovery

Turns, assessment attempts, controller tokens, active time and context size are
bounded and persisted. Active time is measured across calls, excluding pauses.
Controller calls use the remaining timeout; evaluator requests have bounded
timeouts and no hidden retries. Existing synchronous document/network operations
finish their bounded operation before the next budget check: active-time limits
are not process-kill deadlines. Controller token accounting excludes the legacy
phase evaluators, whose output limits and assessment-count bounds still apply.

A restart restores the assistant/tool transcript. Configuration, record changes,
decisions, or changed artifact stat information invalidate an unfinished session.
Each route is tried at most once in a session. A crash after a download but before
its ledger commit can repeat that operation on restart; downloads use the
existing stable artifact path, not an exactly-once network transaction.

An agent that stops or exhausts a budget without having assessed runs the
phase's own assessment once, as the review would with the agents off, recorded
as `fallback_assessment` with the agent's stop reason; its uncertainty and
reviewer requirements stand. A turn budget spent searching used to block the
whole review on its first record. A reply that cannot be run is not executed and never enters the
history; the model is told which tools it may call and what was wrong with
the call, instruction first, so a second attempt can differ from the first.
A reply with no finish reason counts as cut off. A tool-calling endpoint that fails twice
still blocks visibly: that is a deployment fault, and falling back on every
record would hide it. Retrieval has no such fallback; a missing copy is not
retrieved.

Screening's evidence tool returns the whole title and abstract whatever is
asked, since that is all screening may use. Document search matches the phrase
or, failing that, any of its words.

Without a usable result, exhaustion or an unsupported tool-calling endpoint
blocks visibly. With a validated but incomplete proposal, the existing warnings
and human gates retain the unresolved issues. Explicitly resuming a blocked task
starts a fresh bounded session. Completed sessions are replaced on a deliberate
rerun; their earlier checkpoints remain in the append-only ledger. A closed session
keeps only its summary in the state document; its transcript lives in those
checkpoints, so the materialised view does not grow by one transcript per record.

Reporting drafts reference existing computed report fields and are explicitly
provisional. Reference existence is validated; this does not prove that every
sentence is entailed by the cited field. Reviewers approve the report as before.

Everything a phase agent is told is here, in three files with the three prompt
versions a session records: `phase_agent.prompt.yaml` (the system message, the
correction after a reply that could not be run, the note added to an
evaluator's prompt on a retry, and each tool's description as the piece
`tool_<name>`), `search_revision.prompt.yaml` (the search agent's guidance and
its three tools) and `retrieval_agent.prompt.yaml` (the notes of a retrieval
session). A tool's schema is built by `capabilities.schema`, which takes the
description from the file, so a tool cannot be offered without one.
