"""The queue and the overview: what the reviewer is being asked, right now.

The overview is what the workspace polls; the queue is the list of open
checkpoints behind it. Both read the derived workflow rather than deriving
status a second way, because the panel and the stage view must never
disagree about where the review is."""
from __future__ import annotations

from typing import Any

from kherad.agents.risk_bias import FRAMEWORKS
from kherad.application.policy import (
    APPROVAL_GATES,
    EXCLUSION_REASONS,
    RECENT_EVENT_WINDOW,
    RISK_JUDGMENTS,
    pending_screening_items,
)
from kherad.domain.consensus import recorded_independence
from kherad.domain.derivations import (
    by_priority,
    derive_workflow,
    final_decision,
    pending_actions,
    prisma_counts,
    run_state,
    screening_priority,
)
from kherad.domain.state.keys import Gate, Phase, StateKey, decision_phase


def _own_checklist(state: dict[str, Any]) -> tuple[Any, ...]:
    """The review's own appraisal checklist as an instrument the page can offer; nothing where it wrote none."""
    from kherad.agents.risk_bias import review_checklist
    own = review_checklist(((state.get(StateKey.REVIEW_CONFIG) or {}).get("risk_of_bias_policy") or {}).get("checklist"))
    return (own,) if own else ()


def overview(service) -> dict[str, Any]:
    state = service._state()
    events = service.store.events(service.review_id, limit=RECENT_EVENT_WINDOW)
    workflow = derive_workflow(state, events, service._repository_counts(),
                               event_count=service.store.event_count(service.review_id))
    from kherad.application.service import reviewers as panel
    from kherad.application.service import running
    from kherad.application.service.views import recent_summaries
    attached = running.supervisor(service)
    workflow.update({
        "reviewer": service.reviewer,
        "reviewers": panel.names(service, state),
        # Who the protocol itself names, in order: Reviewer 1, then Reviewer 2.
        # Empty where it names nobody, which ``reviewers`` cannot say.
        "named_reviewers": panel.normalise_reviewers(
            (state.get(StateKey.REVIEW_CONFIG) or {}).get("reviewers"), limit=None),
        "reviewer_chosen": service.reviewer_chosen,
        "agent_running": service.agent_running,
        # A `kherad live` beside this server, advancing the review from its own process.
        "supervisor": attached,
        "run_state": run_state(workflow["status"], (state.get(StateKey.EXECUTION_CONTROL) or {}).get("state"),
                               service.agent_running or bool(attached and attached["working"])),
        "agent_run_error": service._run_error,
        "capabilities": {
            "orchestrator": service.orchestrator is not None,
            "metadata_search": bool(service.adapters),
            "model_version": getattr(service.orchestrator, "model_version", None),
            "prompt_version": getattr(service.orchestrator, "prompt_version", None),
            "sources": sorted(service.adapters) if service.adapters else [],
        },
        "config": service.configuration(),
        "recent_events": recent_summaries(service, events[-12:], state)[::-1],
        # The newest event, as the activity line shows it: also a vote to hide.
        "last_event": recent_summaries(service, events[-1:], state)[0] if events else workflow.get("last_event"),
        StateKey.CRITERIA_APPROVED: bool(state.get(StateKey.CRITERIA_APPROVED)),
        "exclusion_reasons": list(EXCLUSION_REASONS),
        "risk_judgments": list(RISK_JUDGMENTS),
        # The frameworks a reviewer may choose between. Named here rather than
        # in the derivation: they live in the agents layer, and the domain may
        # not import upwards.
        "risk_frameworks": [{"name": f.name, "designs": list(f.designs), "domains": list(f.domains),
                             "summary": f.summary, "citation": f.citation, "label": f.label,
                             "instrument": f.instrument, "adapted": f.adapted, "adaptation": f.adaptation}
                            for f in (*FRAMEWORKS, *_own_checklist(state))],
    })
    # A fact about this machine, not the review: a local model loaded on the CPU
    # answers, only many times slower, so a run looks stuck and nothing fails.
    # Present only when there is something to say, so a page without it is unchanged.
    prober = getattr(service, "models_on_cpu", None)
    on_cpu = prober() if prober else None
    if on_cpu:
        workflow["capabilities"]["local_models_on_cpu"] = on_cpu
    return workflow

def decision_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    """How the listed entries stand, by their decision of record.

    Counted here so the page never counts: "not retrieved" is neither an
    exclusion nor a decision still to make, and an "uncertain" full-text call
    is one still to make.
    """
    counts = {"include": 0, "exclude": 0, "not_retrieved": 0, "awaiting": 0}
    for item in items:
        decision = (item.get("decision_of_record") or {}).get("decision")
        counts[decision if decision in counts and decision != "awaiting" else "awaiting"] += 1
    return counts


def queue(service, phase: str | None = None) -> dict[str, Any]:
    """The decision queue for one phase.

    Defaults to the phase the review is working in. Naming a phase lets the
    workspace show title/abstract screening and full-text review as separate
    pages, the way a reviewer thinks about them, rather than only whichever
    one the orchestrator happens to be in.
    """
    state = service._state()
    phase = decision_phase(phase).stage if phase is not None else service._active_phase(state)
    from kherad.application.service import reviewers as panel
    screened = state.get(Phase.SCREENING.collection) or {}
    items = _prioritised(pending_screening_items(state, phase), screened)
    multi = panel.is_multi(service, state, phase)
    viewer = service.reviewer
    everyone = panel.names(service, state)
    if multi:
        # Another reviewer's vote is not shown until this reviewer has voted;
        # what is shown is how many votes are in and whether the record waits
        # on this reviewer, which is what a queue needs.
        for item in items:
            votes = item["review"].get(panel.VOTES) or {}
            item["your_vote"] = votes.get(viewer)
            item["in_conflict"] = bool(item["review"].get(panel.CONFLICT))
            item["waiting_for"] = [name for name in everyone if name not in votes]
            item["review"] = panel.redact(item["review"], viewer)
    source = state.get(decision_phase(phase).collection, {})
    # Only live entries: a withdrawn or reset entry was superseded by a reset or a
    # re-supplied document and is not this phase's outcome — listing it showed 49
    # reports on a review whose live set was 5.
    source = {k: v for k, v in (source or {}).items() if not (isinstance(v, dict) and (v.get('withdrawn') or v.get('reset')))}
    retrieval = (state.get(Phase.RETRIEVAL.collection) or {}) or {}
    all_items = []
    for record_id, review in source.items():
        of_record = final_decision(review, state, phase)
        item = {"record_id": record_id, "record": (state.get(StateKey.RECORDS) or {}).get(record_id, {}),
                "review": panel.redact(review, viewer) if multi else review,
                "status": "completed" if of_record else "pending",
                # What the decision counts as, as the derivations read it: the raw
                # fields of an entry stored before "not retrieved" existed say
                # "exclude" for a report nobody read, and the page shows this.
                "decision_of_record": of_record or None,
                "decided_by": ("human" if review.get(StateKey.HUMAN_FINAL_DECISION)
                               else "automated" if of_record else None),
                # Whether the three assessments are independent evidence, read from the
                # models that made them rather than from the label the entry was stored with.
                "independence": recorded_independence(review),
                "priority": screening_priority(screened.get(record_id))}
        if multi:
            votes = review.get(panel.VOTES) or {}
            item["your_vote"] = votes.get(viewer)
            item["in_conflict"] = bool(review.get(panel.CONFLICT)) and not of_record
            item["waiting_for"] = [] if of_record else [name for name in everyone if name not in votes]
        if phase == "eligibility":
            # The eligibility decision is made on the retrieved document, so
            # whether that document was confirmed to be this record's paper
            # travels with the item the reviewer is shown.
            entry = retrieval.get(record_id) or {}
            item["retrieval"] = {"available": bool(entry.get("available")),
                                 "verified": bool(entry.get("verified")),
                                 "verification": entry.get("verification"),
                                 "source": entry.get("source"),
                                 # What the document says it is, read from it, and
                                 # whether that is this record: the reviewer decides
                                 # on this document, so they see both.
                                 "identity": entry.get("identity"),
                                 "document_details": entry.get("document_details"),
                                 "details_reading": entry.get("details_reading")}
        all_items.append(item)
    criteria = state.get("criteria", state.get(StateKey.REVIEW_CONFIG, {}))
    if items and items[0]["review"].get("criteria_snapshot"):
        criteria = items[0]["review"]["criteria_snapshot"]
    workflow = derive_workflow(state, service.store.events(service.review_id, limit=RECENT_EVENT_WINDOW),
                               service._repository_counts(),
                               event_count=service.store.event_count(service.review_id))
    stage_labels = {stage["key"]: stage["label"] for stage in workflow["stages"]}
    actions = pending_actions(state)
    for action in actions:
        if action["kind"] == "adjudication":
            action["assessment"] = ((state.get(Phase.RISK_OF_BIAS.collection) or {}) or {}).get(action["target_id"])
        if action["kind"] == "selection":
            action["frameworks"] = [{"name": f.name, "designs": list(f.designs), "domains": list(f.domains)}
                                    for f in (*FRAMEWORKS, *_own_checklist(state))]
        if action["gate"] in APPROVAL_GATES:
            action["summary"] = service._gate_summary(state, action["gate"], workflow)
    return {
        "review_id": service.review_id,
        StateKey.WORKFLOW_VERSION: state.get(StateKey.WORKFLOW_VERSION, 1),
        "criteria": criteria,
        "items": items,
        "all_items": all_items,
        "actions": actions,
        "counts": {"pending": len(items), "completed": len(source) - len(items)},
        "decision_counts": decision_counts(all_items),
        "dashboard": {
            "screening": service._phase_counts(state, Phase.SCREENING.collection),
            "eligibility": service._phase_counts(state, Phase.ELIGIBILITY.collection),
            "extraction": service._phase_counts(state, Phase.EXTRACTION.collection),
            "risk_of_bias": service._phase_counts(state, Phase.RISK_OF_BIAS.collection),
            "synthesis": {"status": "complete" if state.get("synthesis") else "pending"},
        },
        "phase": phase,
        "phase_label": "Full-text eligibility" if phase == "eligibility" else "Title / abstract screening",
        # Who is screening. With several names every record needs each of
        # them, so the queue also says what waits on this reviewer alone.
        "reviewer": viewer,
        "reviewers": panel.names(service, state),
        "multi_reviewer": multi,
        "conflicts": panel.conflicts(state, decision_phase(phase).collection) if multi else [],
        "pending_for_you": [item["record_id"] for item in items if multi and not item.get("your_vote") and not item.get("in_conflict")],
        # Where the review actually is, which is not always the phase whose
        # records the queue lists: a risk-of-bias checkpoint is open long
        # after the last eligibility decision was made.
        "active_stage": workflow.get("active_stage"),
        "active_stage_label": stage_labels.get(workflow.get("active_stage")),
        "status": state.get("status"),
        StateKey.PENDING_GATE: state.get(StateKey.PENDING_GATE),
        "exclusion_reasons": list(EXCLUSION_REASONS),
    }

def _prioritised(items: list[dict[str, Any]], screened: dict[str, Any]) -> list[dict[str, Any]]:
    """The queue's items, likeliest includes first, each with its screening priority.

    How strongly the record's screening evidence points to inclusion
    (domain.derivations.priority). It orders the queue and is shown; it
    decides nothing. The full-text queue follows the same order, which is
    the order its reports were taken up in.
    """
    for item in items:
        item["priority"] = screening_priority(screened.get(item["record_id"]))
    rank = {key: n for n, key in enumerate(by_priority([item["record_id"] for item in items], screened))}
    return sorted(items, key=lambda item: rank[item["record_id"]])


def _gate_summary(service, state: dict[str, Any], gate: str,
                  workflow: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the reviewer is being asked to approve, from persisted state only."""
    if workflow is None:
        workflow = derive_workflow(state, service.store.events(service.review_id, limit=RECENT_EVENT_WINDOW),
                               service._repository_counts(),
                               event_count=service.store.event_count(service.review_id))
    stages = {stage["key"]: stage for stage in workflow["stages"]}
    config = state.get(StateKey.REVIEW_CONFIG) or {}
    mapping = {
        Gate.APPROVE_CRITERIA: ("planning", {"research_question": config.get("research_question"),
                                          "inclusion": state.get("inclusion_criteria", []),
                                          "exclusion": state.get("exclusion_criteria", []),
                                          "sources": config.get("search_sources", [])}),
        Gate.SEARCH_COMPLETE: ("search", stages["search"]["metrics"]),
        Gate.SEARCH_SUFFICIENCY_ESCALATION: ("search", stages["search"]["metrics"]),
        Gate.SCREENING_COMPLETE: ("screening", stages["screening"]["metrics"]),
        Gate.FULLTEXT_EXTRACTION_COMPLETE: ("extraction", {**stages["extraction"]["metrics"], "extraction": (state.get(Phase.EXTRACTION.collection) or {})}),
        Gate.RISK_OF_BIAS_COMPLETE: ("risk_of_bias", {**stages["risk_of_bias"]["metrics"], "assessments": (state.get(Phase.RISK_OF_BIAS.collection) or {})}),
        Gate.SYNTHESIS_COMPLETE: ("synthesis", {**stages["synthesis"]["metrics"], "synthesis": state.get("synthesis")}),
        Gate.REPORT_COMPLETE: ("reporting", {**stages["reporting"]["metrics"], "report": state.get(StateKey.PRISMA_REPORT)}),
        Gate.COMPLETE_REVIEW: ("completion", {"prisma": prisma_counts(state, service._repository_counts()),
                                           "warnings": workflow["warnings"]}),
    }
    if gate == Gate.PLANNER_ESCALATION:
        item = next((entry for entry in reversed(state.get(StateKey.HUMAN_REVIEW_QUEUE, []) or [])
                     if entry.get("status") == "open" and entry.get("gate") == gate), None)
        payload = (item or {}).get("input", {}) or {}
        stage = workflow.get("active_stage") or "planning"
        return {"stage": stage,
                "details": {"concern": payload.get("concern"),
                            "deferred_action": payload.get("deferred_action"),
                            "planner": payload.get("planner") or {}},
                "warnings": stages.get(stage, {}).get("warnings", [])}
    stage, details = mapping.get(gate, ("planning", {}))
    return {"stage": stage, "details": details, "warnings": stages.get(stage, {}).get("warnings", [])}

def _phase_counts(state: dict[str, Any], key: str) -> dict[str, Any]:
    values = state.get(key, {})
    pending = sum(1 for item in values.values()
                  if not item.get(StateKey.HUMAN_FINAL_DECISION) and key in {Phase.SCREENING.collection, Phase.ELIGIBILITY.collection})
    return {"total": len(values), "pending": pending}
