# Phase agents (Kherad 0.4.0, opt-in)

With phase agents on, a controller model works inside the task the application
currently permits: it chooses among that phase's tools, inspects evidence and
reacts to results. The protocol, the phase order and every reviewer checkpoint
are unchanged, and each controller turn is one ordinary ledger event.

## Enable

The controller needs an OpenAI-compatible endpoint with native tool calling.
It runs on the deployment's own model (`KHERAD_LLM_MODEL`, its endpoint and
key); the per-review model slots still decide which models assess.

```dotenv
KHERAD_AGENTIC=1
KHERAD_AGENTIC_MAX_TURNS=8          # controller turns per task
KHERAD_AGENTIC_MAX_ASSESSMENTS=2    # assessment attempts per task
KHERAD_AGENTIC_MAX_SECONDS=900      # active time, pauses excluded
KHERAD_AGENTIC_MAX_TOKENS=32000     # controller tokens
KHERAD_AGENTIC_TEMPERATURE=1.0
```

The values shown are the defaults. Restart the workspace to load a change.
`KHERAD_AGENTIC=0` returns to plain phase execution. Existing reviews need no
migration, and enabling this does not rerun completed assessments. An endpoint
without tool calling blocks the review with a recorded reason; it is never
replaced by a heuristic.

## What each phase may do

| Phase | The agent may | What still decides |
| --- | --- | --- |
| Search strategy | Inspect yields; probe a candidate query (one page, nothing imported); propose one probed revision, or conclude | Query validation before any probe; the reviewer's revision gate applies a proposal |
| Title/abstract screening | Read the title and abstract; run the three evaluators | Evidence checks, consensus and the reviewer policy |
| Full-text retrieval | Choose one open-access route per attempt and try another on failure | The reviewer's own file is tried first without asking; download and identity checks are deterministic; licensed publisher routes are not offered |
| Full-text eligibility | Search and read the current full text; run the evaluators | Criterion evidence validation and the reviewer policy |
| Extraction | Search and read the full text; run or repair an extraction | Quote, numeric and relational checks; conflicts stay reviewable |
| Risk of bias | Read the full text; run or repair an assessment | Framework, grounding and adjudication rules |
| Reporting | Compute the report; draft a referenced note | Deterministic PRISMA counts and report approval |

Deduplication, synthesis calculations and phase transitions stay deterministic.
A screening agent sees only the title, abstract and bibliographic metadata. No
tool accepts a path, a URL, another record, a protocol edit or an approval.

## When a model keeps failing

A failed assessment names the evaluator slot and its model, and the agent
chooses the recovery:

* `retry_with_model` moves the failing slots to another model: that phase's
  own models, then the deployment's model, then the review's
  `fallback_models`. A model named only for another role is never used.
* `set_aside_for_reviewer` (screening and full-text eligibility only) leaves
  the item to a person with the reason. Extraction is never set aside.

If the agent stops instead, the runner moves each failed slot once to a model
it has not run on and assesses again; if that also fails, it sets the item
aside. An agent that exhausts a budget without assessing runs the phase's
ordinary assessment once, recorded as `fallback_assessment`. An outage of every
provider, or an endpoint whose tool calling fails twice, still stops the
review. Every substitution is recorded on the vote and under
`agent_execution.recoveries`.

## Trace and resume

Each event carries an `agent_step`: controller model, served model, prompt
version, phase, record, counts, active time and the last tool outcome. Final
per-record results carry `agent_execution`, and a reporting draft is stored as
provisional under `prisma_report.agent_draft`.

A paused run starts no new tools. A restart restores the conversation and
continues it. A change to the configuration, the record, a decision or the
stored file invalidates an unfinished session. A closed session keeps only its
summary in the state; its transcript stays in the ledger.

Budgets, crash recovery and the limits of reporting drafts are specified in
the [implementation contract](../src/kherad/application/agentic/README.md).

## Before using it on a full review

The tests use injected model responses and synthetic documents; they cover
access restrictions, extraction repair, route recovery, persistence and the
human gates. They say nothing about scientific accuracy. To judge that, run a
fixed, independently labelled sample with agents on and off, keeping protocol,
models and settings the same, and compare eligibility misses, extraction
accuracy, unsupported quotes, reviewer corrections, retrieval success, tokens
and time.
