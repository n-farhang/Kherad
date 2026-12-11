"""One row of the control panel, derived for one phase.

``phase_table`` was 260 lines, and 185 of them were this: a chain of
per-phase branches working out a status, then eight passes over that status
-- the phase before it, what the orchestrator is running, an execution
control, a blocked stage, a signed-off review -- each of which may change it
again. Order matters throughout, which is why it reads as one function
rather than as rules.

Extracted whole. :class:`RowContext` is what the loop computed once and every
row reads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kherad.domain.execution import (
    MULTI_AGENT_PHASES,
    NON_CASCADING_RESETS,
    PHASE_CONTROLS,
    PHASE_GATE,
    PHASES,
    ExecutionPolicy,
    _all_decided,
    _undecided,
    downstream_of,
    included_keys,
    phase_actions,
    phase_model,
)
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Gate, Phase, StateKey


def assessed_all(context: "RowContext") -> bool:
    """Whether every record screening has to decide has been screened."""
    return all(key in context.screening for key in context.to_screen)


@dataclass(frozen=True)
class RowContext:
    """What the whole table shares: the state, the policy, and what is running."""

    state: dict[str, Any]
    policy: ExecutionPolicy
    #: The derived stages, keyed by stage key. The panel and the stage view
    #: must never disagree about where the review is, so the panel reads the
    #: stage view rather than deriving status a second way.
    stages: dict[str, Any] = field(default_factory=dict)
    status: str = "running"
    pending_gate: str | None = None
    #: What the open checkpoint is about -- screening or eligibility -- which
    #: decides which of the two rows for that phase is the one waiting.
    pending_target: str | None = None
    records: dict[str, Any] = field(default_factory=dict)
    #: The records screening has to decide: every record but a confirmed
    #: duplicate (``ReviewState.screening_candidates``), as the planner screens them.
    to_screen: list[str] = field(default_factory=list)
    screening: dict[str, Any] = field(default_factory=dict)
    eligibility: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] = field(default_factory=dict)
    screened_in: list[str] = field(default_factory=list)
    eligible: list[str] = field(default_factory=list)
    blocked_stage: str | None = None
    running: bool = False
    running_phase: str | None = None
    activity: dict[str, str] | None = None
    run_started: str | None = None


@dataclass(frozen=True)
class RowStatus:
    """A phase's status before the passes that may still change it."""

    status: str
    counts: dict[str, Any]
    note: str | None
    #: Set by the completion branch too: an automated sign-off the audit
    #: refuses becomes a person's after all.
    human_row: bool


def initial_status(context: RowContext, key: str, stage: dict[str, Any],
                   metrics: dict[str, Any]) -> RowStatus:
    """What the phase's own state says, before anything else is applied.

    One branch per phase row, each answering the same question from a
    different collection: is it done, is a person being asked, is it running,
    is it ready, or has it not started.
    """
    st = "NOT_STARTED"; counts: dict[str, Any] = {}; note = None
    human_row = key in {"human_screening", "human_eligibility"}
    if key == "criteria":
        done = bool(context.state.get(StateKey.CRITERIA_APPROVED))
        st = "COMPLETED" if done else ("AWAITING_HUMAN" if context.pending_gate == Gate.APPROVE_CRITERIA else "READY")
    elif key == "search":
        done = bool(context.state.get(StateKey.SEARCH_APPROVED))
        counts = {"input": len(context.state.get(StateKey.SEARCHED_SOURCES) or []), "output": len(context.records),
                  "pending": 0, "failed": len(context.state.get("search_failures") or [])}
        st = ("COMPLETED" if done else "AWAITING_HUMAN" if context.pending_gate in
              {Gate.SEARCH_COMPLETE, Gate.SEARCH_SUFFICIENCY_ESCALATION, Gate.APPROVE_SEARCH_REVISION}
              else "RUNNING" if stage.get("status") in {"active", "retrying"} and context.state.get("search_round")
              else "READY" if context.state.get(StateKey.CRITERIA_APPROVED) else "NOT_STARTED")
    elif key == "deduplication":
        done = bool(context.state.get(StateKey.DEDUPLICATED))
        counts = {"input": metrics.get("unique_records") or len(context.records), "output": len(context.records),
                  "pending": metrics.get("ambiguous_candidates") or 0, "failed": 0}
        st = "COMPLETED" if done else ("READY" if context.state.get(StateKey.SEARCH_APPROVED) and context.records else "NOT_STARTED")
    elif key == "ai_screening":
        total = len(context.to_screen); assessed = sum(1 for k in context.to_screen if k in context.screening)
        counts = {"input": total, "output": assessed, "pending": max(0, total - assessed), "failed": 0}
        st = ("COMPLETED" if total and assessed >= total
              else "RUNNING" if stage.get("status") in {"active", "retrying"} and assessed
              else "READY" if context.state.get(StateKey.DEDUPLICATED) and context.records else "NOT_STARTED")
    elif key == "human_screening":
        if not context.policy.requires_human("screening"):
            st = "SKIPPED"; note = "the protocol's automated rule decides"
        else:
            undecided = _undecided(context.state, Phase.SCREENING.collection)
            decided = len(context.screening) - len(undecided)
            counts = {"input": len(context.screening), "output": decided, "pending": len(undecided), "failed": 0}
            # All decided is READY, not done: two reviewers can vote every record
            # with no agent run to raise the confirmation retrieval waits for.
            st = ("COMPLETED" if context.state.get(StateKey.SCREENING_COMPLETE)
                  else "READY" if context.screening and not undecided
                  else "AWAITING_HUMAN" if undecided and (assessed_all(context) or context.pending_target == "screening")
                  else "NOT_STARTED")
    elif key == "retrieval":
        needed = context.screened_in
        counts = {"input": len(needed), "output": sum(1 for k in needed if context.retrieval.get(k, {}).get("available")),
                  "pending": sum(1 for k in needed if k not in context.retrieval),
                  "failed": sum(1 for k in needed if k in context.retrieval and not context.retrieval[k].get("available"))}
        st = ("COMPLETED" if needed and all(k in context.retrieval for k in needed)
              else "RUNNING" if stage.get("status") in {"active", "retrying"}
              else "READY" if context.state.get(StateKey.SCREENING_COMPLETE) else "NOT_STARTED")
    elif key == "ai_eligibility":
        needed = context.screened_in
        counts = {"input": len(needed), "output": sum(1 for k in needed if k in context.eligibility),
                  "pending": sum(1 for k in needed if k not in context.eligibility), "failed": 0}
        st = ("COMPLETED" if needed and all(k in context.eligibility for k in needed)
              else "RUNNING" if stage.get("status") in {"active", "retrying"}
              else "READY" if needed and all(k in context.retrieval for k in needed) else "NOT_STARTED")
    elif key == "human_eligibility":
        if not context.policy.requires_human("eligibility"):
            st = "SKIPPED"; note = "the protocol's automated rule decides"
        else:
            undecided = _undecided(context.state, Phase.ELIGIBILITY.collection)
            counts = {"input": len(context.eligibility), "output": len(context.eligibility) - len(undecided),
                      "pending": len(undecided), "failed": 0}
            st = ("COMPLETED" if context.state.get(StateKey.FULLTEXT_COMPLETE) or (context.eligibility and not undecided)
                  else "AWAITING_HUMAN" if undecided else "NOT_STARTED")
    elif key == "extraction":
        extraction = context.state.get(Phase.EXTRACTION.collection) or {}
        counts = {"input": len(context.eligible), "output": sum(1 for k in context.eligible if k in extraction),
                  "pending": sum(1 for k in context.eligible if k not in extraction),
                  "failed": sum(1 for k in context.eligible if extraction.get(k, {}).get("conflicts"))}
        st = ("COMPLETED" if context.state.get(StateKey.FULLTEXT_COMPLETE)
              else "AWAITING_HUMAN" if context.pending_gate == Gate.FULLTEXT_EXTRACTION_COMPLETE
              else "RUNNING" if stage.get("status") in {"active", "retrying"}
              else "READY" if context.eligibility and _all_decided(context.state, Phase.ELIGIBILITY.collection) else "NOT_STARTED")
    elif key == "risk_bias":
        rob = context.state.get(Phase.RISK_OF_BIAS.collection) or {}
        counts = {"input": len(context.eligible), "output": sum(1 for k in context.eligible if k in rob),
                  "pending": sum(1 for k in context.eligible if k not in rob),
                  "failed": sum(1 for k in context.eligible if any(i.get("judgment") in {"unclear", "high"}
                                                         for i in rob.get(k, {}).get("items", [])))}
        st = ("COMPLETED" if context.state.get(StateKey.RISK_BIAS_COMPLETE)
              else "AWAITING_HUMAN" if context.pending_gate in {Gate.RISK_BIAS_HUMAN_REVIEW, Gate.SELECT_RISK_FRAMEWORK, Gate.RISK_OF_BIAS_COMPLETE}
              else "RUNNING" if stage.get("status") in {"active", "retrying"}
              else "READY" if context.state.get(StateKey.FULLTEXT_COMPLETE) else "NOT_STARTED")
    elif key == "synthesis":
        st = ("COMPLETED" if context.state.get(StateKey.SYNTHESIS_APPROVED)
              else "AWAITING_HUMAN" if context.pending_gate == Gate.SYNTHESIS_COMPLETE
              else "RUNNING" if stage.get("status") in {"active", "retrying"}
              else "READY" if context.state.get(StateKey.RISK_BIAS_COMPLETE) else "NOT_STARTED")
        counts = {"input": len(context.eligible), "output": 1 if (context.state.get("synthesis") or {}).get("result") else 0,
                  "pending": 0, "failed": len(((context.state.get("synthesis") or {}).get("validation_issues") or []))}
    elif key == "prisma":
        st = ("COMPLETED" if context.state.get(StateKey.REPORT_APPROVED)
              else "AWAITING_HUMAN" if context.pending_gate == Gate.REPORT_COMPLETE
              else "RUNNING" if stage.get("status") in {"active", "retrying"}
              else "READY" if context.state.get(StateKey.SYNTHESIS_APPROVED) else "NOT_STARTED")
        counts = {"input": 1, "output": 1 if context.state.get(StateKey.PRISMA_REPORT) else 0, "pending": 0,
                  "failed": metrics.get("reconciliation_errors") or 0}
    elif key == "completion":
        st = ("COMPLETED" if context.status == "completed"
              else "AWAITING_HUMAN" if context.pending_gate == Gate.COMPLETE_REVIEW
              else "READY" if context.state.get(StateKey.REPORT_APPROVED) else "NOT_STARTED")
        if context.pending_gate == Gate.COMPLETE_REVIEW and not context.policy.requires_human("final"):
            # An automated sign-off is refused by the completion audit when the
            # review is not one to sign off; then the gate is a person's after
            # all, and the panel should say why rather than offer a Run that
            # would only raise the same refusal.
            from kherad.domain.audits import validate_completion
            audit = validate_completion(context.state, require_status=False)   # judged on content: the gate is open by construction
            if not audit.complete:
                reasons = list(getattr(audit, "errors", None) or []) + list(getattr(audit, "unresolved", None) or [])
                more = f" (+{len(reasons) - 3} more)" if len(reasons) > 3 else ""
                note = "the automated sign-off was refused: " + ("; ".join(str(r) for r in reasons[:3]) + more
                                                                 if reasons else "the completion audit failed")
                human_row = True
    return RowStatus(st, counts, note, human_row)


def phase_row(context: RowContext, key: str, label: str, stage_key: str,
              previous_done: bool) -> dict[str, Any]:
    """The row for one phase: its own status, then everything that overrides it.

    ``previous_done`` is carried by the loop: a phase is READY only when
    everything before it is put to bed, because the backend refuses to run it
    otherwise and the panel should say the same thing.

    Order matters in what follows. A gate makes a phase wait; a blocked review
    overrides that; an unfinished phase before it overrides that; what the
    orchestrator is running overrides that; an execution control overrides
    everything except a phase already finished.
    """
    stage = context.stages.get(stage_key) or {}
    metrics = stage.get("metrics") or {}
    derived = initial_status(context, key, stage, metrics)
    st, counts, note, human_row = derived.status, derived.counts, derived.note, derived.human_row
    gate, checkpoint = PHASE_GATE.get(key, (None, None))
    # This phase's own completion gate is open. If a person must answer it the
    # phase waits; if not, resolving it *is* the next step, so the phase is
    # runnable rather than parked on an approval nobody wants. The rule holds
    # for every gated phase; before it, screening confirmation in a review with
    # no human checkpoint there had nowhere to go.
    if gate and context.pending_gate == gate and st != "SKIPPED":
        if key == "human_screening" and not context.policy.requires_human("screening"):
            pass  # the gate belongs to the AI screening row in this review
        elif key == "ai_screening" and context.policy.requires_human("screening"):
            pass  # and to the human screening row in that one
        else:
            st = "AWAITING_HUMAN" if (context.policy.requires_human(checkpoint) or (key == "completion" and human_row)) else "READY"
            note = note or f"confirm: {gate.replace('_', ' ')}"
    if context.status == "blocked" and stage_key == context.blocked_stage and st not in {"COMPLETED", "SKIPPED"}:
        st = "BLOCKED"
    elif stage.get("status") == "failed" and st not in {"COMPLETED", "SKIPPED"}:
        st = "FAILED"
    # A phase is READY only when everything before it is put to bed; the
    # backend refuses to run it otherwise, and the panel should say the same.
    if st in {"READY", "RUNNING"} and not previous_done:
        st = "NOT_STARTED"
    # RUNNING is the agent in process on *this* phase — what the orchestrator
    # is executing now, not a count. A phase left part-way — the run stopped,
    # the workspace restarted — is READY: the next run resumes it.
    if context.running and context.running_phase == key and st not in {"COMPLETED", "SKIPPED", "AWAITING_HUMAN", "BLOCKED", "FAILED"}:
        st = "RUNNING"
    elif st == "RUNNING" and context.running_phase != key:
        # Not what the orchestrator is executing — a thread that is alive but
        # between actions, or a phase left part-way — is READY, not RUNNING.
        st = "READY"
        if counts.get("pending"):
            note = note or f"{counts['pending']} pending — run resumes where it stopped"
    # An execution control on this phase overrides the derivation: a paused
    # phase is paused however many items it has, until it is resumed.
    control = context.state.get(StateKey.EXECUTION_CONTROL) or {}
    if control.get("phase") == key and st not in {"COMPLETED", "SKIPPED"}:
        cstate = control.get("state")
        if cstate == "pause_requested":
            st = "RUNNING" if context.running else "PAUSED"
            note = "pausing after the current item" if context.running else note
        elif cstate == "paused":
            st = "PAUSED"; note = control.get("note") or note
        elif cstate == "stop_requested":
            # A request outlives the process that was to honour it. With nothing
            # running there is no current item to wait for: the workspace was
            # restarted mid-stop, and STOPPING offers no action, so the phase
            # would be a dead end that can be neither stopped nor resumed.
            st = "STOPPING" if context.running else "STOPPED"
            note = "stopping after the current item" if context.running else \
                "stopped: the workspace restarted before the stop was recorded; resume continues where it left off"
        elif cstate == "stopped":
            st = "STOPPED"; note = control.get("note") or note
    # A search run after the synthesis was produced changes the evidence base
    # it described. The phases that stand on the whole set say so; nothing is
    # regenerated behind the reviewer's back.
    changed = context.state.get(StateKey.EVIDENCE_BASE_CHANGED) or {}
    if changed and key in {"synthesis", "prisma", "completion"} and st not in {"COMPLETED", "SKIPPED"}:
        note = changed.get("note") or note
    actions = phase_actions(key, st)
    # A signed-off review is closed. Its counts have been reported, so the
    # service refuses to run, re-run or reset any phase of it — and the panel
    # must not offer what it would refuse. Reading it stays open.
    if context.status == "completed":
        actions = [a for a in actions if a in {"VIEW", "OPEN_REVIEW"}]
        note = note or "the review is complete; changes need a new configuration version"
    action = ("OPEN_REVIEW" if st == "AWAITING_HUMAN" else "RESUME" if st in {"BLOCKED", "PAUSED", "STOPPED"}
              else "RUN" if st == "READY" else "RERUN" if st == "COMPLETED" and "rerun" in PHASE_CONTROLS.get(key, ())
              else "VIEW" if st == "COMPLETED" else None)
    if action and action not in actions and action not in {"VIEW"}:
        action = actions[0] if actions else None
    details = {"model": phase_model(context.state, key),
               "last_activity": (context.activity or {}).get(stage_key),
               "started_at": context.run_started if st == "RUNNING" else None,
               "evaluators": MULTI_AGENT_PHASES.get(key)}
    return {"key": key, "label": label, "stage": stage_key, "status": st, "counts": counts,
            "action": action, "actions": actions, "controls": sorted(PHASE_CONTROLS.get(key, ())),
            "human": human_row or (checkpoint is not None and context.policy.requires_human(checkpoint)),
            "gate": gate, "note": note or (stage.get("warnings") or [None])[0], "details": details}


def phase_table(state: dict[str, Any], workflow: dict[str, Any] | None,
                policy: "ExecutionPolicy | None" = None, running: bool = False, running_phase: str | None = None,
                activity: dict[str, str] | None = None, run_started: str | None = None) -> dict[str, Any]:
    """The control panel: every phase with its status, counts and the one valid action.

    Status is derived, never stored, from the same state the stage view is
    derived from — the two must never disagree about where the review is.
    """
    policy = policy or ExecutionPolicy.from_state(state)
    stages = {stage["key"]: stage for stage in ((workflow or {}).get("stages") or [])}
    status = str(state.get("status") or "running")
    pending_gate = state.get(StateKey.PENDING_GATE)
    pending_target = None
    for item in reversed(state.get(StateKey.HUMAN_REVIEW_QUEUE) or []):
        if item.get("status") == "open" and item.get("gate") == pending_gate:
            pending_target = (item.get("input") or {}).get("target")
            break
    records = state.get(StateKey.RECORDS) or {}
    screening = {k: v for k, v in (state.get(Phase.SCREENING.collection) or {}).items() if not v.get("withdrawn") and not v.get("reset")}
    eligibility = {k: v for k, v in (state.get(Phase.ELIGIBILITY.collection) or {}).items() if not v.get("withdrawn") and not v.get("reset")}
    retrieval = {k: v for k, v in (state.get(Phase.RETRIEVAL.collection) or {}).items() if not v.get("withdrawn")}
    screened_in = included_keys(state, Phase.SCREENING.collection)
    eligible = included_keys(state, Phase.ELIGIBILITY.collection)
    blocked_stage = None
    if status == "blocked":
        blocked_stage = next((k for k, st in stages.items() if st.get("status") == "blocked"), None)

    rows: list[dict[str, Any]] = []
    previous_done = True
    row_context = RowContext(
        state=state, policy=policy, stages=stages, status=status, pending_gate=pending_gate,
        pending_target=pending_target, records=records, screening=screening,
        to_screen=ReviewState(state).screening_candidates(),
        eligibility=eligibility, retrieval=retrieval, screened_in=screened_in,
        eligible=eligible, blocked_stage=blocked_stage, running=running,
        running_phase=running_phase, activity=activity, run_started=run_started,
    )
    for key, label, stage_key in PHASES:
        row = phase_row(row_context, key, label, stage_key, previous_done)
        rows.append(row)
        previous_done = previous_done and row["status"] in {"COMPLETED", "SKIPPED"}
    # What a reset would withdraw, said before the button is pressed.
    by_key = {r["key"]: r for r in rows}
    for r in rows:
        if "RESET" in r["actions"] or "RERUN" in r["actions"]:
            cascade = r["key"] not in NON_CASCADING_RESETS
            # A re-run of the agents' assessments only invalidates what stood on
            # an automated decision; a reviewer's decision, and what stood on it,
            # survive. So the scope depends on who decided, not on the phase alone.
            if r["key"] in {"ai_screening", "ai_eligibility"}:
                collection = Phase.SCREENING.collection if r["key"] == "ai_screening" else Phase.ELIGIBILITY.collection
                automated = [k for k, v in (state.get(collection) or {}).items()
                             if not v.get("withdrawn") and not (v.get(StateKey.HUMAN_FINAL_DECISION) or {}).get("decision")]
                cascade = cascade and bool(automated)
            downstream = [by_key[k]["label"] for k in downstream_of(r["key"])
                          if cascade and k in by_key and by_key[k]["status"] not in {"NOT_STARTED", "SKIPPED"}
                          and PHASE_CONTROLS.get(k)]
            r["reset_scope"] = {"withdraws_downstream": downstream,
                                "keeps_human_decisions": r["key"] in {"ai_screening", "ai_eligibility"},
                                "keeps_records": r["key"] in NON_CASCADING_RESETS}
    current = next((r["key"] for r in rows if r["status"] in {"RUNNING", "STOPPING", "PAUSED", "STOPPED", "AWAITING_HUMAN", "BLOCKED", "FAILED"}), None) \
        or next((r["key"] for r in rows if r["status"] == "READY"), None)
    if status == "completed":
        for row in rows:
            if row["action"] not in {"VIEW", "OPEN_REVIEW"}:
                row["action"] = "VIEW" if row["status"] == "COMPLETED" else None
    next_action = next((r for r in rows if r["action"] in {"RUN", "OPEN_REVIEW", "RESUME"}), None)
    control = state.get(StateKey.EXECUTION_CONTROL) or None
    return {"execution_mode": policy.mode, "human_checkpoints": policy.to_dict()["human_checkpoints"],
            "status": status, "current_phase": current,
            "next_action": {"phase": next_action["key"], "action": next_action["action"]} if next_action else None,
            "execution_control": control, "running_phase": running_phase if running else None,
            "run_control": ({"state": control.get("state"), "scope": control.get("scope", "phase"),
                             "phase": control.get("phase"), "by": control.get("requested_by"),
                             "note": control.get("note"),
                             "settling": str(control.get("state", "")).endswith("_requested") and running,
                             "label": {"pause_requested": "pausing after the current item",
                                       "paused": "paused", "stop_requested": "stopping after the current item",
                                       "stopped": "stopped"}.get(str(control.get("state")), "")}
                            if control else None),
            "review_complete": status == "completed",
            "closed_reason": ("This review is signed off and its PRISMA counts have been reported. "
                              "Running, re-running or resetting a phase would change a result that has "
                              "been stated; that needs a new configuration version."
                              if status == "completed" else None),
            StateKey.EVIDENCE_BASE_CHANGED: state.get(StateKey.EVIDENCE_BASE_CHANGED),
            "phases": rows}
