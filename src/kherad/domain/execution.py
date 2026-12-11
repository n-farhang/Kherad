"""Execution policy: *who decides at each checkpoint*, kept apart from *where the review is*.

The workflow's state machine answers one question — where is the review? — and it
must give the same answer whether a person or a runner is driving it. Whether a
checkpoint waits for a person is a different question, and it belongs to the
review's configuration, not to the machine. Encoding "a human must decide here"
into the workflow itself produced the recurring failure this module replaces: a
review configured to run unattended, honoured by most components and refused by
whichever one had not been told — the planner that skipped undecided records, the
extraction step that only fired on a reviewer's inclusion, the completion audit
that demanded a person's signature, the synthesis that saw no eligible studies.

Three modes share one workflow, one state machine and one ledger:

* ``automated`` — every checkpoint is resolved by the runner and recorded as
  automated; no person is required, including for sign-off.
* ``human_in_loop`` — the checkpoints named in ``human_checkpoints`` wait for a
  person; the rest are resolved by the runner.
* ``step_by_step`` — the researcher runs one phase at a time. Human checkpoints
  are as configured; each step ends at its phase boundary rather than running on.

A decision a runner made is never written where a person's goes. That invariant
is not the policy's to relax: ``automated_final_decision`` and
``human_final_decision`` stay distinct in every mode, and the policy only says
which of them is the decision of record.
"""
from __future__ import annotations

from typing import Any

from kherad.domain.model_slots import resolve_slots
from kherad.domain.state.document import ReviewState, assessments_by_framework
from kherad.domain.state.keys import DECISION_PHASES, Gate, Phase, StateKey
from kherad.domain.state.policy import (  # noqa: F401  (re-exported; callers import them from here)
    _ALIASES,
    CHECKPOINTS,
    DEFAULT_HUMAN_CHECKPOINTS,
    DUPLICATE_CHECKPOINT,
    GATE_CHECKPOINT,
    MODES,
    ExecutionPolicy,
    _normalise,
)


def decision_of_record(item: dict[str, Any], state: dict[str, Any],
                       phase: str | None = None) -> dict[str, Any]:
    """The decision that counts for one screening or eligibility entry.

    A person's decision always wins. An automated one counts only where the
    policy makes that phase automated — and it lives in its own field so no
    reading of the state can mistake it for a person's.
    """
    return ReviewState(state).decision_for(item, phase)


def included_keys(state: dict[str, Any], collection: str) -> list[str]:
    """Keys in ``collection`` whose decision of record is include, in stable order.

    ``collection`` is screening's or eligibility's; any other is refused. Every
    collection that was not screening's used to be read as eligibility's.
    """
    phase = next((phase for phase in DECISION_PHASES if phase.collection == collection), None)
    if phase is None:
        raise ValueError(f"include decisions are kept under screening or fulltext_eligibility, not {collection!r}")
    document = ReviewState(state)
    return [key for key, item in sorted((state.get(collection) or {}).items())
            if not item.get("withdrawn")
            and document.decision_for(item, phase.stage).get("decision") == "include"]


#: Placeholder evaluators, by the model version they stamp on their output. A
#: review that carries decisions from any of these was not screened by a model.
PLACEHOLDER_MODEL_VERSIONS = frozenset({"mock-v1", "mock-screening-v1", "fulltext-v1",
                                        "extraction-v1", "automated-screening-v1"})
PLACEHOLDER_PREFIXES = ("heuristic-placeholder",)


def is_placeholder_model(version: Any) -> bool:
    text = str(version or "")
    return text in PLACEHOLDER_MODEL_VERSIONS or text.startswith(PLACEHOLDER_PREFIXES)


def placeholder_decisions(state: dict[str, Any]) -> dict[str, int]:
    """How many agent assessments in each phase came from a placeholder evaluator."""
    counts: dict[str, int] = {}
    for phase in (Phase.SCREENING.collection, Phase.ELIGIBILITY.collection):
        n = 0
        for item in (state.get(phase) or {}).values():
            if item.get("withdrawn"):
                continue
            for slot in ("agent_decision_a", "agent_decision_b", "agent_decision_c"):
                agent = item.get(slot) or {}
                if agent and is_placeholder_model(agent.get("model_version")):
                    n += 1
        if n:
            counts[phase] = n
    return counts


def _undecided(state: dict[str, Any], collection: str) -> list[str]:
    phase = "screening" if collection == Phase.SCREENING.collection else "eligibility"
    return sorted(key for key, item in (state.get(collection) or {}).items()
                  if not item.get("withdrawn") and not decision_of_record(item, state, phase).get("decision"))


def risk_of_bias_awaiting_reviewer(state: dict[str, Any]) -> list[str]:
    """Reports a reviewer is to adjudicate and has not, where risk of bias is a reviewer's checkpoint.

    The same reading the tool raises a report's gate on: a domain unclear or
    high, or uncertain, or a report that could not be assessed. Where the
    protocol leaves risk of bias to the runner nobody is waiting, and the
    empty list says so. An adjudication the runner derived is not a
    reviewer's.
    """
    if not ExecutionPolicy.from_config(state.get(StateKey.REVIEW_CONFIG)).requires_human("risk_bias"):
        return []
    waiting = []
    for key, entry in (state.get(Phase.RISK_OF_BIAS.collection) or {}).items():
        if not isinstance(entry, dict) or entry.get("withdrawn") or entry.get("reset"):
            continue
        for assessed in assessments_by_framework(entry).values():
            final = assessed.get("final_adjudication") or {}
            if final and not final.get("automated"):
                continue
            items = assessed.get("items") or []
            if assessed.get("not_assessable") or any(
                    item.get("judgment") in {"unclear", "high"} or item.get("uncertainty") != "low" for item in items):
                waiting.append(key)
                break
    return sorted(waiting)


def phase_gate_prerequisites(state: dict[str, Any], gate: str) -> list[str]:
    """What must be true before a phase-completion gate may be approved.

    A completion gate is an assertion that the phase is done. These are checked
    at the authoritative write — not in the UI — so neither a reviewer clicking
    through nor a runner resolving checkpoints can carry undone work forward.
    Every check is against the decision of record, so the same rule holds in every
    execution mode: it is "is this decided", never "did a person decide it".
    """
    unmet: list[str] = []

    def live(collection: str) -> set[str]:
        return {k for k, v in (state.get(collection) or {}).items() if not v.get("withdrawn") and not v.get("reset")}

    def listed(keys: list[str]) -> str:
        return ", ".join(keys[:5]) + ("…" if len(keys) > 5 else "")

    if gate == Gate.SCREENING_COMPLETE:
        undecided = _undecided(state, Phase.SCREENING.collection)
        if undecided:
            unmet.append(f"{len(undecided)} screened record(s) carry no decision: " + listed(undecided))
        duplicates = {c.get("record_key") for c in (state.get(StateKey.DEDUPLICATION_CANDIDATES) or []) if c.get("resolved") == "duplicate"}
        unscreened = sorted(k for k in (state.get(StateKey.RECORDS) or {}) if k not in live(Phase.SCREENING.collection) and k not in duplicates)
        if unscreened:
            unmet.append(f"{len(unscreened)} record(s) have not been screened: " + listed(unscreened))
    elif gate == Gate.FULLTEXT_EXTRACTION_COMPLETE:
        undecided = _undecided(state, Phase.ELIGIBILITY.collection)
        if undecided:
            unmet.append(f"{len(undecided)} report(s) carry no eligibility decision: " + listed(undecided))
        # An included report with no live assessment — never assessed, or its
        # assessment withdrawn when the reviewer supplied a document — is not
        # done. This check used to look only at entries that existed, which is
        # how four supplied papers were carried past the gate unread.
        unassessed = sorted(k for k in included_keys(state, Phase.SCREENING.collection) if k not in live(Phase.ELIGIBILITY.collection))
        if unassessed:
            unmet.append(f"{len(unassessed)} included report(s) have no eligibility assessment: " + listed(unassessed))
        missing = [key for key in included_keys(state, Phase.ELIGIBILITY.collection) if key not in live(Phase.EXTRACTION.collection)]
        if missing:
            unmet.append(f"{len(missing)} included report(s) have not been extracted: " + listed(missing))
    elif gate == Gate.RISK_OF_BIAS_COMPLETE:
        # Where the protocol says risk of bias is not assessed, no report owes an assessment.
        from kherad.domain.state.policy import risk_of_bias_not_assessed
        missing = [] if risk_of_bias_not_assessed(state.get(StateKey.REVIEW_CONFIG)) else [
            key for key in included_keys(state, Phase.ELIGIBILITY.collection) if key not in live(Phase.RISK_OF_BIAS.collection)]
        if missing:
            unmet.append(f"{len(missing)} included report(s) have no risk-of-bias assessment: "
                         + ", ".join(missing[:5]) + ("…" if len(missing) > 5 else ""))
        waiting = risk_of_bias_awaiting_reviewer(state)
        if waiting:
            unmet.append(f"{len(waiting)} report(s) with uncertain risk-of-bias domains have not been adjudicated "
                         "by a reviewer: " + listed(waiting))
    elif gate == Gate.SYNTHESIS_COMPLETE:
        if not (state.get("synthesis") or {}).get("result"):
            unmet.append("no synthesis has been produced")
    elif gate == Gate.REPORT_COMPLETE:
        if not state.get(StateKey.PRISMA_REPORT):
            unmet.append("no PRISMA report has been generated")
    return unmet


# ------------------------------------------------------------------ phases
#: The researcher's view of the workflow: one row per thing they can run or must
#: decide, in order. Finer than the state machine's phase flags (AI screening and
#: human screening are one flag and two rows) and coarser than the tools.
#: (key, label, workflow stage the row is derived from)
PHASES: tuple[tuple[str, str, str], ...] = (
    ("criteria", "Criteria", "planning"),
    ("search", "Search", "search"),
    ("deduplication", "Deduplication", "deduplication"),
    ("ai_screening", "AI screening", "screening"),
    ("human_screening", "Human screening", "screening"),
    ("retrieval", "Full-text retrieval", "retrieval"),
    ("ai_eligibility", "AI eligibility", "eligibility"),
    ("human_eligibility", "Human eligibility", "eligibility"),
    ("extraction", "Extraction", "extraction"),
    ("risk_bias", "Risk of bias", "risk_of_bias"),
    ("synthesis", "Synthesis", "synthesis"),
    ("prisma", "PRISMA report", "reporting"),
    ("completion", "Completion", "completion"),
)

PHASE_STATUSES = ("NOT_STARTED", "READY", "RUNNING", "PAUSED", "STOPPING", "STOPPED", "COMPLETED",
                  "AWAITING_HUMAN", "FAILED", "BLOCKED", "SKIPPED")

#: Which execution controls each phase supports. Item-wise phases — one tool
#: action per record or report, each committed before the next — can be paused
#: and stopped between items and resumed without recomputing anything. A phase
#: that is one action (deduplication, synthesis, the report) has nothing to
#: pause: it is run, or run again. Phases that are a person's, or the protocol
#: approval, are not executions and have no execution controls.
ITEMWISE_CONTROLS = frozenset({"run", "pause", "stop", "resume", "rerun", "reset"})
SINGLE_ACTION_CONTROLS = frozenset({"run", "rerun", "reset"})
PHASE_CONTROLS: dict[str, frozenset[str]] = {
    "criteria": frozenset(), "search": ITEMWISE_CONTROLS, "deduplication": SINGLE_ACTION_CONTROLS,
    "ai_screening": ITEMWISE_CONTROLS, "human_screening": frozenset(), "retrieval": ITEMWISE_CONTROLS,
    "ai_eligibility": ITEMWISE_CONTROLS, "human_eligibility": frozenset(), "extraction": ITEMWISE_CONTROLS,
    "risk_bias": ITEMWISE_CONTROLS, "synthesis": SINGLE_ACTION_CONTROLS, "prisma": SINGLE_ACTION_CONTROLS,
    "completion": frozenset(),
}
#: The actions a phase in a given status may take, before the phase's own
#: capabilities are applied. VIEW and OPEN_REVIEW are not executions.
ACTIONS_BY_STATUS: dict[str, tuple[str, ...]] = {
    "NOT_STARTED": (), "READY": ("RUN",), "RUNNING": ("PAUSE", "STOP"), "STOPPING": (),
    "PAUSED": ("RESUME", "STOP", "RERUN", "RESET"), "STOPPED": ("RESUME", "RERUN", "RESET"),
    "COMPLETED": ("VIEW", "RERUN", "RESET"), "AWAITING_HUMAN": ("OPEN_REVIEW",),
    "FAILED": ("RESUME", "RERUN", "RESET"), "BLOCKED": ("RESUME", "RERUN", "RESET"), "SKIPPED": (),
}
#: Phases whose tool runs several evaluators on one item. Their votes on a
#: record are one decision — a record holding two of three votes is not a state
#: the review can be in — so the controls act on the phase, between records,
#: never on one evaluator.
MULTI_AGENT_PHASES: dict[str, dict[str, Any]] = {
    "ai_screening": {"evaluators_per_item": 3, "controls": "phase",
                     "why": "the three AI screeners' votes on a record are one decision; the phase pauses between records"},
    "ai_eligibility": {"evaluators_per_item": 3, "controls": "phase",
                       "why": "the three AI assessors' votes on a report are one decision; the phase pauses between reports"},
}


def phase_actions(key: str, status: str) -> list[str]:
    """The valid actions for ``key`` in ``status`` — the same list the backend enforces."""
    allowed = PHASE_CONTROLS.get(key, frozenset())
    out = []
    for action in ACTIONS_BY_STATUS.get(status, ()):
        # RUN is the workflow step itself — for a phase without agents it means
        # resolving its gate — so every phase that is READY can be run.
        if action in {"VIEW", "OPEN_REVIEW", "RUN"} or action.lower() in allowed:
            out.append(action)
        elif action == "RESUME" and status in {"FAILED", "BLOCKED"}:
            out.append(action)   # resuming a blocked review is a review-level action, always offered
    return out

#: The completion gate each runnable phase ends at, and the checkpoint that says
#: whether a person must approve it. A step ends COMPLETED when the gate is not a
#: person's; AWAITING_HUMAN when it is.
PHASE_GATE: dict[str, tuple[str, str]] = {
    "criteria": (Gate.APPROVE_CRITERIA, "criteria"),
    "search": (Gate.SEARCH_COMPLETE, "search"),
    "ai_screening": (Gate.SCREENING_COMPLETE, "screening_approval"),
    "human_screening": (Gate.SCREENING_COMPLETE, "screening_approval"),
    "extraction": (Gate.FULLTEXT_EXTRACTION_COMPLETE, "extraction"),
    "risk_bias": (Gate.RISK_OF_BIAS_COMPLETE, "risk_bias"),
    "synthesis": (Gate.SYNTHESIS_COMPLETE, "synthesis"),
    "prisma": (Gate.REPORT_COMPLETE, "reporting"),
    "completion": (Gate.COMPLETE_REVIEW, "final"),
}

#: What a reset of a phase withdraws: the state collections it produced and the
#: flags it set, plus everything downstream — a rerun that left downstream results
#: standing on inputs that no longer exist would be a review that lies about
#: its own provenance.
PHASE_RESETS: dict[str, dict[str, list[str]]] = {
    # Search and deduplication resets re-open the phase without discarding the
    # evidence base: records are never withdrawn by a reset, and neither cascades.
    "search":         {"collections": [], "flags": [StateKey.SEARCH_APPROVED, StateKey.SEARCH_SUFFICIENT, "search_sufficiency_basis"]},
    "deduplication":  {"collections": [StateKey.DEDUPLICATION_CANDIDATES], "flags": [StateKey.DEDUPLICATED]},
    "ai_screening":   {"collections": [Phase.SCREENING.collection], "flags": [StateKey.SCREENING_COMPLETE, StateKey.NEXT_RECORD_INDEX]},
    "human_screening": {"collections": [], "flags": [StateKey.SCREENING_COMPLETE]},
    "retrieval":      {"collections": [Phase.RETRIEVAL.collection], "flags": []},
    "ai_eligibility": {"collections": [Phase.ELIGIBILITY.collection], "flags": [StateKey.FULLTEXT_COMPLETE]},
    "human_eligibility": {"collections": [], "flags": [StateKey.FULLTEXT_COMPLETE]},
    # ``report_study_links`` is deliberately not reset with the phase: a link is a
    # judgment about what the papers are, not an output of this run, and
    # re-running recomputes candidates and re-applies it.
    "extraction":     {"collections": [Phase.EXTRACTION.collection, StateKey.STUDY_LINK_CANDIDATES],
                       "flags": [StateKey.FULLTEXT_COMPLETE, StateKey.STUDIES_LINKED]},
    "risk_bias":      {"collections": [Phase.RISK_OF_BIAS.collection], "flags": [StateKey.RISK_BIAS_COMPLETE]},
    "synthesis":      {"collections": ["synthesis", "synthesis_groups"], "flags": [StateKey.SYNTHESIS_APPROVED]},
    # The agents' paragraphs go with the report they were written for: a paragraph left as the
    # code's because a model could not be reached would otherwise never be asked for again.
    "prisma":         {"collections": [StateKey.PRISMA_REPORT, StateKey.REPORT_NARRATIVE],
                       "flags": [StateKey.REPORT_APPROVED]},
}
PHASE_ORDER_KEYS = tuple(key for key, _, _ in PHASES)

#: Workflow stages that one step runs together. The full-text agent retrieves
#: every report, then assesses and extracts each; a boundary drawn between those
#: stages would end the step between them, so it is drawn around the three and
#: the step runs the phase. The panel still shows the rows separately, and a
#: human eligibility checkpoint still pauses the step at each record.
BOUNDARY_GROUPS: dict[str, str] = {"retrieval": "fulltext", "eligibility": "fulltext", "extraction": "fulltext"}


def boundary_group(stage: str | None) -> str | None:
    return BOUNDARY_GROUPS.get(stage or "", stage)


def downstream_of(key: str) -> list[str]:
    keys = list(PHASE_ORDER_KEYS)
    return keys[keys.index(key) + 1:] if key in keys else []


def _all_decided(state: dict[str, Any], collection: str) -> bool:
    return not _undecided(state, collection) and bool(state.get(collection))


NON_CASCADING_RESETS = frozenset({"search", "deduplication"})


def phase_model(state: dict[str, Any], key: str, fallback: str | None = None) -> str | None:
    """Which model(s) a phase runs on, from the run settings."""
    policy = ((state.get(StateKey.REVIEW_CONFIG) or {}).get("screening_policy") or {})
    slots = resolve_slots(policy)
    chosen: list[str] | None
    if key == "ai_screening":
        chosen = list(slots.screening) if slots.screening else None
    elif key == "ai_eligibility":
        chosen = list(slots.eligibility) if slots.eligibility else None
    elif key == "extraction":
        chosen = [slots.extraction] if slots.extraction else None
    elif key == "risk_bias":
        chosen = [slots.risk_bias] if slots.risk_bias else None
    else:
        return None
    if not chosen:
        return fallback
    return chosen[0] if len(set(chosen)) == 1 else " / ".join(chosen)


