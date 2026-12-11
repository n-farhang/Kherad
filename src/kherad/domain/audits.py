from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from kherad.domain.derivations.summary import gate_title, readable, status_label
from kherad.domain.state.document import assessments_by_framework
from kherad.domain.state.keys import Gate, Phase, StateKey

REQUIRED_PHASES = (
    "search",
    Phase.RETRIEVAL.collection,
    Phase.SCREENING.collection,
    Phase.ELIGIBILITY.collection,
    Phase.EXTRACTION.collection,
    Phase.RISK_OF_BIAS.collection,
    "synthesis",
    StateKey.PRISMA_REPORT,
)

HUMAN_STATES = {
    "awaiting_human", "awaiting_human_screening", "awaiting_human_eligibility",
    "awaiting_human_risk_bias", "awaiting_human_extraction_review",
    "awaiting_human_synthesis_approval",
}

STATE_TRANSITIONS = {
    "running": HUMAN_STATES | {"blocked", "completed"},
    # A human approval may complete the review directly from the final gate.
    **{state: {"running", "blocked", "completed"} for state in HUMAN_STATES},
    # Leaving ``blocked`` requires an explicit, provenance-recorded reviewer action.
    "blocked": {"running"},
    "completed": set(),
}


@dataclass
class CompletionValidation:
    complete: bool
    unresolved: list[str]
    errors: list[str]
    #: Checkpoints an unattended runner resolved. Not a blocker — signing the
    #: review off is the reviewer agreeing to them — but the audit reports them
    #: so no one has to read the ledger to find out the review ran itself.
    automated: list[str] = field(default_factory=list)


def unresolved_duplicates(state: dict[str, Any], policy: Any) -> list[str]:
    """Possible duplicates still waiting for the person the policy says calls them.

    The same question the deduplication tool asks before settling candidates by
    rule, so the two cannot disagree. Where nobody calls duplicates an
    unresolved candidate waits for nobody, and blocking on it would leave the
    review stuck at a question no one will answer.
    """
    from kherad.domain.execution import DUPLICATE_CHECKPOINT
    if not policy.requires_human(DUPLICATE_CHECKPOINT):
        return []
    return [f"unresolved possible duplicate: {candidate.get('record_key')}"
            for candidate in (state.get(StateKey.DEDUPLICATION_CANDIDATES) or []) if not candidate.get("resolved")]


def validate_completion(state: dict[str, Any], *, require_status: bool = True,
                        require_report: bool = True) -> CompletionValidation:
    unresolved: list[str] = []
    errors: list[str] = []
    automated: list[str] = []
    if require_status and state.get("status") != "completed":
        unresolved.append(f"the review is {status_label(state.get('status', 'unknown')).lower()}, not completed")
    required_flags = {
        StateKey.CRITERIA_APPROVED: "criteria are not approved",
        StateKey.SEARCH_SUFFICIENT: "search actions are incomplete",
        StateKey.DEDUPLICATED: "deduplication is incomplete",
        StateKey.SCREENING_COMPLETE: "screening is incomplete",
        StateKey.FULLTEXT_COMPLETE: "full-text review is incomplete",
        StateKey.RISK_BIAS_COMPLETE: "risk-of-bias review is incomplete",
        StateKey.SYNTHESIS_APPROVED: "synthesis is not approved",
    }
    if require_report:
        required_flags[StateKey.REPORT_APPROVED] = "PRISMA report is not approved"
    for flag, message in required_flags.items():
        if not state.get(flag):
            unresolved.append(message)
    for phase in REQUIRED_PHASES:
        if phase == "search" or (phase == StateKey.PRISMA_REPORT and not require_report):
            continue
        if phase not in state:
            unresolved.append(f"missing phase output: {readable(phase)}")
    # A review the protocol says runs without a reviewer is complete when every
    # record has the decision that protocol calls for. Demanding a human decision
    # regardless made "run unattended" a setting that could be chosen, honoured by
    # every phase, and then refused at the last step — the review ran to the end
    # and blocked on the one check that had not been told about it. What matters
    # is that every record is decided and that an automated decision is never
    # counted as a person's, and both remain true here.
    from kherad.domain.execution import ExecutionPolicy, decision_of_record, placeholder_decisions
    policy = ExecutionPolicy.from_state(state)
    screening_by = policy.decides_records("screening")
    eligibility_by = policy.decides_records("eligibility")
    for record_id, decision in (state.get(Phase.SCREENING.collection) or {}).items():
        if decision.get("withdrawn"):
            continue
        made = decision_of_record(decision, state, "screening")
        if not made:
            unresolved.append(f"screening {'human ' if screening_by == 'human' else ''}decision missing: {record_id}")
        elif made.get("decision") == "uncertain":
            unresolved.append(f"screening decision is still 'uncertain': {record_id}")
    for report_id, decision in (state.get(Phase.ELIGIBILITY.collection) or {}).items():
        if decision.get("withdrawn"):
            continue
        made = decision_of_record(decision, state, "eligibility")
        if not made:
            unresolved.append(f"eligibility {'human ' if eligibility_by == 'human' else ''}decision missing: {report_id}")
        elif made.get("decision") == "uncertain":
            # Full text is the final decision and no longer takes "uncertain"; one
            # recorded before that -- a person's, or the automated "awaiting
            # classification" -- is a decision still to make.
            unresolved.append(f"eligibility decision is still 'uncertain' (revise it to include or exclude): {report_id}")
    # A review whose decisions came from placeholder evaluators was not screened
    # by a model. It may complete only if its protocol says that is intended — a
    # demo, a dry run — and otherwise it is refused here rather than reported as
    # a finished systematic review that nothing ever read.
    placeholders = placeholder_decisions(state)
    if placeholders and not policy.allow_heuristic_evaluators:
        errors.append("decisions were produced by rule-based stand-ins, not an AI model: "
                      + ", ".join(f"{phase} ({n})" for phase, n in placeholders.items())
                      + "; set execution_policy.allow_heuristic_evaluators to complete a dry run")
    for item in state.get(StateKey.HUMAN_REVIEW_QUEUE, []):
        # The final-approval gate is the checkpoint being resolved; it is not a blocker.
        if item.get("status") == "open" and item.get("gate") != Gate.COMPLETE_REVIEW:
            unresolved.append(f"approval point still open: {gate_title(item.get('gate', 'unknown'))}")
        # An automated resolution does not block completion — the reviewer signing
        # off is agreeing to it — but it is recorded so the audit reports it.
        if item.get("automated") is True and item.get("status") == "resolved":
            automated.append(str(item.get("gate", "unknown")))
    unresolved.extend(unresolved_duplicates(state, policy))
    # The rule is that no report is assessed at full text unless a screening
    # decision put it there — the chain has to be unbroken. Which *kind* of
    # decision is the protocol's business: in an unattended review the deciding
    # authority is the automated rule, and demanding a human one here reported
    # every report in a correctly-run review as a broken chain.
    def included(item: dict[str, Any], phase: str = "eligibility") -> bool:
        return decision_of_record(item, state, phase).get("decision") == "include"

    from kherad.domain.study import unresolved_candidates
    if unresolved_candidates(state) and policy.requires_human("extraction"):
        unresolved.append(
            f"{len(unresolved_candidates(state))} pair(s) of included reports may describe the same study "
            "and have not been adjudicated; pooling them would count one study twice")
    eligible = {report_id for report_id, item in (state.get(Phase.ELIGIBILITY.collection) or {}).items()
                if included(item)}
    screened_in = {record_id for record_id, item in (state.get(Phase.SCREENING.collection) or {}).items()
                   if included(item, "screening")}
    authority = "human screening inclusion" if screening_by == "human" else "screening inclusion"
    # Withdrawn entries were superseded by a reset or a re-retrieval; they are
    # not assessments of this review and must not fail its audit.
    live_assessed = {report_id for report_id, item in (state.get(Phase.ELIGIBILITY.collection) or {}).items()
                     if not item.get("withdrawn")}
    for report_id in live_assessed - screened_in:
        if state.get(Phase.SCREENING.collection):
            errors.append(f"full-text assessment is not backed by a {authority}: {report_id}")
    extracted = set((state.get(Phase.EXTRACTION.collection) or {}))
    for report_id in extracted - eligible:
        errors.append(f"extraction is not backed by human-eligible report: {report_id}")
    for report_id, assessment in (state.get(Phase.RISK_OF_BIAS.collection) or {}).items():
        if report_id not in eligible:
            errors.append(f"risk-of-bias assessment is not backed by human-eligible report: {report_id}")
        elif policy.requires_human("risk_bias") and not assessment.get("final_adjudication") and any(
                item.get("judgment") in {"unclear", "high"} or item.get("uncertainty") != "low"
                for assessed in assessments_by_framework(assessment).values() for item in assessed.get("items", [])):
            # Only where the policy makes adjudication a person's. Where it does
            # not, the uncertainty stays recorded on the assessment — nobody
            # adjudicated it, and the review says so — but it is not a blocker.
            unresolved.append(f"risk-of-bias assessment has uncertain domains without human adjudication: {report_id}")
    synthesis_reports = set((state.get("synthesis") or {}).get("result", {}).get("source_reports", []))
    if synthesis_reports - eligible:
        errors.append("synthesis references reports outside the human-eligible set")
    from kherad.domain.derivations import reconcile_prisma
    errors.extend(reconcile_prisma(state))
    return CompletionValidation(not unresolved and not errors, unresolved, errors, automated)


def ledger_reconstruction_audit(events: list[dict[str, Any]], state: dict[str, Any]) -> list[str]:
    """The state document must be exactly what replaying the ledger produces.

    The ledger is the audit source of truth and the state is a materialized view
    of it.  If they disagree, some value in the review was written without being
    recorded, or recorded without being applied — either way a number the
    reviewer is reading cannot be traced to the event that produced it.
    """
    from kherad.domain.state import merge_state_update

    rebuilt: dict[str, Any] = {}
    for event in events:
        output = event.get("output_json", {})
        if isinstance(output, str):
            output = json.loads(output or "{}")
        merge_state_update(rebuilt, (output or {}).get("state_update") or {})
    return [f"'{readable(key)}' does not match the audit trail"
            for key in sorted(set(state) | set(rebuilt)) if state.get(key) != rebuilt.get(key)]


def provenance_audit(events: list[dict[str, Any]], state: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not events:
        return ["the audit trail is empty"]
    event_ids = {event["event_id"] for event in events}
    for event in events:
        parent = event.get("parent_event")
        if parent and parent not in event_ids:
            errors.append(f"broken link in the audit trail: {parent}")
    if state.get("synthesis") and not state["synthesis"].get("result"):
        errors.append("synthesis has no result")
    # Every human final decision must be backed by a recorded human decision event.
    decided = set()
    for event in events:
        if event.get("action") in {"human_decision_applied", "human_decision_revised"}:
            inputs = event.get("input_json")
            inputs = json.loads(inputs) if isinstance(inputs, str) else (inputs or {})
            if inputs.get("target_id"):
                decided.add((inputs.get("target"), inputs.get("target_id")))
    for phase in (Phase.SCREENING.collection, Phase.ELIGIBILITY.collection):
        for key, item in (state.get(phase) or {}).items():
            if item.get(StateKey.HUMAN_FINAL_DECISION) and (phase, key) not in decided:
                errors.append(f"{readable(phase)} decision for {key} has no human decision in the audit trail")
    errors.extend(ledger_reconstruction_audit(events, state))
    return errors


def state_transition_audit(events: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    previous = "running"
    for event in events:
        updates = event.get("output_json", {})
        if isinstance(updates, str):
            updates = json.loads(updates)
        current = updates.get("state_update", {}).get("status")
        if current and current != previous and current not in STATE_TRANSITIONS.get(previous, set()):
            errors.append(f"invalid state transition: {previous} -> {current}")
        if current:
            previous = current
    return errors
