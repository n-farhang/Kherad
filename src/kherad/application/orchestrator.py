from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Callable

from kherad.domain.contracts import Action, Agent, HumanDecision, Tool
from kherad.domain.derivations.summary import gate_title
from kherad.domain.state.keys import Gate, Phase, StateKey, evidence_gate, settled_by_a_person
from kherad.infrastructure.store import ReviewStateStore

logger = logging.getLogger(__name__)

#: How far back to look for retries. Retries are bounded by ``max_retries`` and
#: reset at every resume, so the answer is always near the tail.
_RETRY_SCAN_WINDOW = 500

HUMAN_STATES = {
    evidence_gate(Phase.SCREENING): "awaiting_human_screening",
    evidence_gate(Phase.ELIGIBILITY): "awaiting_human_eligibility",
    Gate.RISK_BIAS_HUMAN_REVIEW: "awaiting_human_risk_bias",
    Gate.RISK_OF_BIAS_COMPLETE: "awaiting_human_risk_bias",
    Gate.SELECT_RISK_FRAMEWORK: "awaiting_human_risk_bias",
    Gate.FULLTEXT_EXTRACTION_COMPLETE: "awaiting_human_extraction_review",
    Gate.SYNTHESIS_COMPLETE: "awaiting_human_synthesis_approval",
}

# Fields that are large document bodies; they are hashed elsewhere and must not be
# copied into every provenance event input.
_OMITTED_INPUT_FIELDS = ("document",)


def _event_input(action: Action) -> dict[str, Any]:
    payload = dict(action.input)
    payload.setdefault("action_name", action.name)
    for field in _OMITTED_INPUT_FIELDS:
        if isinstance(payload.get(field), str):
            payload[field] = {"omitted": True, "chars": len(payload[field])}
    return payload



def _is_record_decision(decision: str | None, target: str | None) -> bool:
    """Include or exclude; at title/abstract also uncertain, and at full text "not retrieved".

    Full text is the final decision, so it takes no "uncertain"
    (``policy.validate_screening_decision`` says why to the person).
    """
    if target == Phase.SCREENING.collection:
        return decision in {"include", "exclude", "uncertain"}
    return decision in {"include", "exclude", "not_retrieved"}

class Orchestrator:
    def __init__(
        self,
        review_id: str,
        store: ReviewStateStore,
        planner: Agent,
        tools: dict[str, Tool],
        *,
        max_steps: int = 50,
        max_retries: int = 2,
        model_version: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        self.review_id = review_id
        self.store = store
        self.planner = planner
        self.tools = tools
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.model_version = model_version
        self.prompt_version = prompt_version
        self.pending_human: Action | None = None
        self.last_event: str | None = None
        self._parent: str | None = None

    # ------------------------------------------------------------------ human
    def _human_state(self, gate_name: str, target: str | None) -> str:
        if not getattr(self.planner, "uses_phase_human_states", False):
            return "awaiting_human"
        key = f"{gate_name}:{target}" if gate_name == Gate.EVIDENCE_HUMAN_REVIEW else gate_name
        return HUMAN_STATES.get(key, "awaiting_human")

    def _open_gate(self, action: Action) -> dict[str, Any]:
        """Persist a durable human checkpoint and return the updated state."""
        # Read the queue inside the write transaction: appending to a queue read
        # before the lock was taken would drop a checkpoint another writer added.
        with self.store.transaction():
            queue = list(self.store.get_state(self.review_id).get(StateKey.HUMAN_REVIEW_QUEUE, []))
            if any(item.get("status") == "open" and item.get("gate") == action.name
                   and {k: v for k, v in item.get("input", {}).items() if k != "gate_id"} == action.input
                   for item in queue):
                raise RuntimeError("this approval point is already waiting for a decision")
            gate_id = str(uuid.uuid4())
            action.input["gate_id"] = gate_id
            queue.append({"gate": action.name, "gate_id": gate_id, "input": action.input, "status": "open",
                          "opened_at": None})
            self.pending_human = action
            queue_state = self._human_state(action.name, action.input.get("target"))
            logger.info("human checkpoint opened review_id=%s gate=%s gate_id=%s",
                        self.review_id, action.name, gate_id)
            update = {"status": queue_state, StateKey.PENDING_GATE: action.name, StateKey.HUMAN_REVIEW_QUEUE: queue}
            self.store.record_event(
                self.review_id, event_id=self._event_id(), action="human_review_requested",
                agent=self.planner.name, input={**action.input, "action_name": action.name},
                output={"state_update": update}, state_update=update, parent_event=self._parent,
            )
        return self.store.get_state(self.review_id)

    def approve_human(self, decision: HumanDecision) -> None:
        self._restore_pending_human()
        if self.pending_human is None:
            raise RuntimeError("no approval point is waiting for a decision")
        action = self.pending_human
        # One transaction for the whole decision, opened before the state is read:
        # the "is this checkpoint still open?" checks below are only meaningful
        # if nothing can resolve the gate between the check and the write.  Two
        # workspaces open on one review would otherwise both pass and both apply.
        with self.store.transaction():
            self._apply_human_decision(action, decision)

    def _closes_review(self, gate_name: str) -> bool:
        """Whether approving this gate completes the review; raises if completion is not earned.

        Decided by a capability, not the planner's name: a planner wrapping the
        production one (the supervisory LLM planner) must keep the completion
        audit and must not let a phase gate close the review. A phase agent run
        on its own as the planner ends its run at its phase's gate.
        """
        if not getattr(self.planner, "drives_whole_review", False):
            return gate_name in {Gate.COMPLETE_REVIEW, Gate.SEARCH_COMPLETE, Gate.SCREENING_COMPLETE,
                                 Gate.SYNTHESIS_COMPLETE, Gate.REPORT_COMPLETE}
        if gate_name != Gate.COMPLETE_REVIEW:
            return False
        from kherad.domain.audits import provenance_audit, validate_completion
        validation = validate_completion(self.store.get_state(self.review_id), require_status=False)
        if not validation.complete:
            raise RuntimeError("completion blocked: " + "; ".join(validation.unresolved + validation.errors))
        provenance_errors = provenance_audit(self.store.events(self.review_id), self.store.get_state(self.review_id))
        if provenance_errors:
            raise RuntimeError("completion blocked by the audit-trail check: " + "; ".join(provenance_errors))
        return True

    def _apply_human_decision(self, action: Action, decision: HumanDecision) -> None:
        current = self.store.get_state(self.review_id)
        if current.get(StateKey.PENDING_GATE) != action.name:
            raise RuntimeError("this decision is out of date: the waiting approval point has changed")
        if action.name == Gate.EVIDENCE_HUMAN_REVIEW:
            if not _is_record_decision(decision.decision, action.input.get("target")):
                raise ValueError("decision must be include or exclude, or not_retrieved at full text")
            if getattr(decision, "automated", False):
                # Whether a record enters the evidence base is the reviewer's call.
                # Refusing here, at the authoritative write, means no runner or
                # future caller can record one by claiming to be a reviewer.
                raise RuntimeError("an include / exclude decision cannot be resolved automatically")
        if getattr(decision, "workflow_version", None) is not None and decision.workflow_version != current.get(StateKey.WORKFLOW_VERSION, 1):
            raise RuntimeError("this decision is out of date: the review has moved on since it was opened")
        logger.info("human decision received review_id=%s gate=%s reviewer=%s decision=%s",
                    self.review_id, action.name, decision.reviewer,
                    getattr(decision, "decision", None))
        self.pending_human = None
        gate_update: dict[str, Any] = {"status": "running", StateKey.PENDING_GATE: None}
        if decision.approved:
            # A rejected checkpoint must not apply its own effects. Gates that carry a
            # state change, such as an approved query revision, would otherwise take
            # effect even as the reviewer refused them.
            gate_update.update(action.input.get("human_state_update", {}))
        queue = list(current.get(StateKey.HUMAN_REVIEW_QUEUE, []))
        for item in queue:
            if (item.get("status") == "open"
                    and item.get("gate") == action.name
                    and (not action.input.get("gate_id")
                         or item.get("gate_id") == action.input.get("gate_id"))):
                item["status"] = "resolved" if decision.approved else "rejected"
                item["reviewer"] = decision.reviewer
                item["decision"] = getattr(decision, "decision", None)
                item["note"] = decision.note
                item["automated"] = bool(getattr(decision, "automated", False))
        if queue:
            gate_update[StateKey.HUMAN_REVIEW_QUEUE] = [item for item in queue if not settled_by_a_person(item)]

        if action.name == Gate.EVIDENCE_HUMAN_REVIEW and decision.decision:
            key = action.input["target_id"]
            target = action.input["target"]
            existing = dict(current.get(target, {}).get(key) or action.input["automated_decision"])
            human_final = {
                "decision": decision.decision, "reviewer": decision.reviewer,
                "approved": decision.approved, "note": decision.note,
                "evidence_reference": decision.evidence_reference,
                "standardized_reason": getattr(decision, "standardized_reason", None),
                "free_text_reason": getattr(decision, "free_text_reason", None),
                "workflow_version": getattr(decision, "workflow_version", None),
                "gate_id": action.input.get("gate_id"),
            }
            existing[StateKey.HUMAN_FINAL_DECISION] = human_final
            gate_update[target] = {key: existing}
            from kherad.domain.derivations import stored_prisma_counters
            gate_update[StateKey.PRISMA] = {**(current.get(StateKey.PRISMA) or {}), **stored_prisma_counters(
                {**current, target: {**(current.get(target) or {}), key: existing}})}
        if action.name == Gate.APPROVE_CRITERIA and decision.approved:
            gate_update[StateKey.CRITERIA_APPROVED] = True
        if action.name == Gate.SELECT_RISK_FRAMEWORK and decision.approved and decision.decision:
            gate_update["risk_framework_overrides"] = {action.input.get("report_id"): decision.decision}
        if action.name == Gate.RISK_BIAS_HUMAN_REVIEW:
            gate_update.update(risk_of_bias_decided(current, decision, action))
        gate_flags = {
            Gate.SCREENING_COMPLETE: StateKey.SCREENING_COMPLETE,
            Gate.FULLTEXT_EXTRACTION_COMPLETE: StateKey.FULLTEXT_COMPLETE,
            Gate.RISK_OF_BIAS_COMPLETE: StateKey.RISK_BIAS_COMPLETE,
            Gate.SYNTHESIS_COMPLETE: StateKey.SYNTHESIS_APPROVED,
            Gate.REPORT_COMPLETE: StateKey.REPORT_APPROVED,
            Gate.SEARCH_COMPLETE: StateKey.SEARCH_SUFFICIENT,
            Gate.SEARCH_SUFFICIENCY_ESCALATION: StateKey.SEARCH_SUFFICIENT,
        }
        if action.name in gate_flags and decision.approved:
            gate_update[gate_flags[action.name]] = True
            if action.name in {Gate.SEARCH_COMPLETE, Gate.SEARCH_SUFFICIENCY_ESCALATION}:
                # `search_sufficient` can be set by a record-count threshold, which is
                # not a methodological judgement. Only a reviewer sets `search_approved`,
                # and only that lets the review leave the search stage.
                gate_update[StateKey.SEARCH_APPROVED] = True
                gate_update["search_sufficiency_basis"] = "human_approval"
        if decision.approved and self._closes_review(action.name):
            gate_update.update({StateKey.FINAL_APPROVAL: True, "status": "completed"})
        # Recording the gate, applying the decision, and (on a rejection)
        # blocking the workflow must not be separable: a crash between them
        # would leave a rejected checkpoint with the review still marked running.
        self.store.record_event(
            self.review_id, event_id=self._event_id(), action=action.name,
            agent=self.planner.name, input=action.input, output={"state_update": {}},
            decision={"approved": decision.approved, "decision": getattr(decision, "decision", None),
                      "standardized_reason": getattr(decision, "standardized_reason", None),
                      "free_text_reason": getattr(decision, "free_text_reason", None), "note": decision.note},
            human_review={"reviewer": decision.reviewer, "approved": decision.approved, "note": decision.note,
                          "automated": bool(getattr(decision, "automated", False))},
            parent_event=self._parent,
        )
        self.store.record_event(
            self.review_id, event_id=self._event_id(), action="human_decision_applied",
            agent="human", input={"gate": action.name, "gate_id": action.input.get("gate_id"),
                                  "target": action.input.get("target"),
                                  "target_id": action.input.get("target_id")},
            output={"state_update": gate_update},
            state_update=gate_update,
            decision={"approved": decision.approved, "decision": getattr(decision, "decision", None)},
            human_review={"reviewer": decision.reviewer, "approved": decision.approved, "note": decision.note,
                          "automated": bool(getattr(decision, "automated", False))},
            parent_event=self._parent,
        )
        if not decision.approved:
            update = {"status": "blocked", "last_error": f"a reviewer rejected \"{gate_title(action.name)}\""
                      + (f": {decision.note}" if decision.note else "")}
            self.store.record_event(
                self.review_id, event_id=self._event_id(), action="escalation_rejected",
                agent=self.planner.name, input={"gate": action.name, "target": action.input.get("target"),
                                                "target_id": action.input.get("target_id")},
                output={"state_update": update},
                state_update=update, decision={"approved": False}, parent_event=self._parent,
            )

    def resume_from_blocked(self, decision: HumanDecision) -> dict[str, Any]:
        """A reviewer-authorised transition out of ``blocked``.

        Bounded retries are reset for the failed action so the planner can try
        again; a rejected human gate will simply be re-opened by the planner.
        """
        with self.store.transaction():
            state = self.store.get_state(self.review_id)
            if state.get("status") != "blocked":
                raise RuntimeError("review is not blocked")
            if not decision.note.strip():
                raise ValueError("resuming a blocked review requires a reviewer note")
            update = {"status": "running", "last_error": None, "retry_counts": None,
                      "resumed_from_error": state.get("last_error")}
            self.store.record_event(
                self.review_id, event_id=self._event_id(), action="review_resumed", agent="human",
                input={"previous_error": state.get("last_error")}, output={"state_update": update},
                state_update=update, human_review={"reviewer": decision.reviewer, "note": decision.note},
                parent_event=self._parent,
            )
        self._resume_marker = self.last_event
        return self.store.get_state(self.review_id)

    # -------------------------------------------------------------------- run
    def run(self, *, until_phase_boundary: bool = False) -> dict[str, Any]:
        """Advance the review. ``current_action`` names the action in flight and
        is cleared on every way out, so nothing reads a stale one as "running"."""
        try:
            return self._run_loop(until_phase_boundary=until_phase_boundary)
        finally:
            self.current_action = None

    #: Called before each action, on the run's own thread, when no tool is in
    #: flight: where work a reviewer queued during the run is applied (a full
    #: text given to one report). Set by the service that launches the run.
    between_actions: Callable[[], None] | None = None

    #: What this run executes under (``infrastructure.environment``), set by
    #: composition. ``None`` records nothing: a hand-built orchestrator in a test
    #: has no deployment to describe.
    environment: dict[str, Any] | None = None
    #: Captures the environment afresh, where composition can: the weights a
    #: local model name means can change while the workspace runs.
    environment_source: Callable[[], dict[str, Any] | None] | None = None

    def _record_environment(self, state: dict[str, Any]) -> None:
        """Record the run's environment when a tool is about to run under one the ledger has not named.

        Immediately before a tool executes, never on entry to ``run()``: the
        supervisor calls ``run()`` on every tick, and a review waiting on a person
        would otherwise record an environment for every restart while nothing ran
        under it -- and the report would tell the reviewer to disclose it.
        """
        from kherad.domain.run_environment import RECORDED, environment_update
        environment = self.environment_source() if self.environment_source is not None else self.environment
        if environment_update(state, environment) is None:
            return
        with self.store.transaction():
            update = environment_update(self.store.get_state(self.review_id), environment)
            if update is not None:
                self.store.record_event(
                    self.review_id, event_id=self._event_id(), action=RECORDED, agent="system",
                    input={}, output={"state_update": update}, state_update=update, parent_event=self._parent)

    def _between_actions(self) -> None:
        """Apply what was queued for the run; a failure there is logged, never the run's end."""
        if self.between_actions is None:
            return
        try:
            self.between_actions()
        except Exception:
            logger.exception("queued work failed review_id=%s", self.review_id)

    def _run_loop(self, *, until_phase_boundary: bool = False) -> dict[str, Any]:
        """Advance the review.

        ``until_phase_boundary`` runs exactly one phase: the first tool action
        fixes the phase, and the loop returns *before* executing the first action
        that belongs to a different one. A gate ends the step as it always did.
        Step-by-step execution is therefore the same loop with one extra stop,
        not a second workflow — the planner, the tools and the ledger are shared.
        """
        self._restore_pending_human()
        started_stage: str | None = None
        self.current_action: str | None = None
        #: Whether the last run returned only because it used its step bound: the
        #: review is still running, and a caller that means "the whole phase" has
        #: to call again rather than read the return as the phase ending.
        self.paused_at_step_bound = False
        for _ in range(self.max_steps):
            self._between_actions()
            state = self.store.get_state(self.review_id)
            if state.get("status") in {"completed", "blocked"}:
                return state
            if state.get("status", "").startswith("awaiting_human"):
                return state
            # An execution control is honoured here, between actions: the action
            # in flight was committed whole, and nothing is started after it. The
            # review's own status is untouched — paused is a property of the
            # phase, not an outcome of the review.
            if (state.get(StateKey.EXECUTION_CONTROL) or {}).get("state") in {"pause_requested", "stop_requested", "paused", "stopped"}:
                self.current_action = None
                return state
            action = self.planner.choose_action(state)
            if action is None:
                raise RuntimeError("the supervising model returned no next step before completion")
            self.current_action = action.name
            if until_phase_boundary:
                from kherad.domain.derivations import ACTION_STAGES, GATE_STAGES
                from kherad.domain.execution import boundary_group
                group = boundary_group(ACTION_STAGES.get(action.name) or GATE_STAGES.get(action.name))
                if started_stage is not None and group not in {started_stage, None}:
                    # The next phase — a tool action or its gate: stop without touching it.
                    return state
            if action.requires_human:
                return self._open_gate(action)
            if until_phase_boundary and started_stage is None:
                from kherad.domain.derivations import ACTION_STAGES
                from kherad.domain.execution import boundary_group
                started_stage = boundary_group(ACTION_STAGES.get(action.name))
            if action.tool is None or action.tool not in self.tools:
                self._failure(action, "unknown step", retryable=False)
                continue
            self._record_environment(state)
            try:
                observation = self.tools[action.tool].execute(state, action)
            except Exception as exc:  # a crashing tool must not take the workflow down silently
                logger.exception("tool raised review_id=%s action=%s", self.review_id, action.name)
                self._failure(action, f"{type(exc).__name__}: {exc}", retryable=True)
                continue
            if not observation.success:
                self._failure(action, observation.message, observation.retryable)
                continue
            result = dict(observation.result)
            state_update = result.pop("state_update", {}) or {}
            if state.get("last_error"):
                # The failure this action was retried for is over. Left in place,
                # a review that had recovered kept reporting the error it recovered
                # from, and a reader could not tell a live fault from a past one.
                state_update = {**state_update, "last_error": None, "retry_counts": None}
            self.store.record_event(
                self.review_id, event_id=self._event_id(), action=action.name,
                agent=self.planner.name, tool=action.tool, input=_event_input(action),
                output={"result": result, "state_update": state_update},
                state_update=state_update,
                confidence=observation.confidence, uncertainty=observation.uncertainty,
                source_references=observation.source_references, parent_event=self._parent,
                model_version=self.model_version, prompt_version=self.prompt_version,
            )
            if result.get("needs_human"):
                decision = result.get("decision", {})
                if "record_key" in decision or "report_id" in decision:
                    target = "screening" if "record_key" in decision else "fulltext_eligibility"
                    target_id = decision.get("record_key", decision.get("report_id"))
                    gate = Action(Gate.EVIDENCE_HUMAN_REVIEW, requires_human=True, input={
                        "target": target, "target_id": target_id,
                        "automated_decision": decision,
                        "human_state_update": {"status": "running"},
                    })
                elif action.tool == "risk_of_bias_assessment":
                    gate = Action(Gate.RISK_BIAS_HUMAN_REVIEW, requires_human=True, input={
                        "target": "risk_of_bias", "target_id": action.input.get("report_id"),
                        "reason": observation.uncertainty or "assessment requires review",
                        "human_state_update": {"status": "running"},
                    })
                else:
                    # Extraction conflicts and synthesis validation issues are surfaced as
                    # warnings; they are adjudicated at the phase-completion gates.
                    continue
                return self._open_gate(gate)
        # The bound is per invocation, not per review. Screening a few thousand
        # records legitimately needs more steps than any one call should take, and
        # the caller — the supervisor, the launcher, the workspace's run button —
        # comes straight back. Raising here would turn ordinary progress into a
        # crash; a planner that genuinely cannot progress is caught by the retry
        # and failure path instead.
        logger.info("run paused at the step bound review_id=%s max_steps=%d", self.review_id, self.max_steps)
        self.paused_at_step_bound = True
        return self.store.get_state(self.review_id)

    def _restore_pending_human(self) -> None:
        if self.pending_human is not None:
            return
        state = self.store.get_state(self.review_id)
        if not state.get(StateKey.PENDING_GATE):
            return
        item = next(
            (entry for entry in reversed(state.get(StateKey.HUMAN_REVIEW_QUEUE, []))
             if entry.get("status") == "open" and entry.get("gate") == state[StateKey.PENDING_GATE]),
            None,
        )
        if item:
            self.pending_human = Action(
                item["gate"], input=item.get("input", {}), requires_human=True
            )

    def _failure(self, action: Action, message: str, retryable: bool = True) -> None:
        retries = self._failure_count(action.name, _event_input(action)) + 1
        terminal = not retryable or retries > self.max_retries
        logger.warning("phase failure review_id=%s action=%s retry=%s terminal=%s message=%s",
                       self.review_id, action.name, retries, terminal, message)
        update: dict[str, Any] = {"last_error": message, "retry_counts": {action.name: retries}}
        if terminal:
            update["status"] = "blocked"
        self.store.record_event(
            self.review_id, event_id=self._event_id(), action="tool_failed",
            agent=self.planner.name, tool=action.tool, input=_event_input(action),
            output={"state_update": update, "retryable": retryable, "terminal": terminal},
            uncertainty=message, parent_event=self._parent, state_update=update,
        )

    def _failure_count(self, action_name: str, inputs: dict[str, Any] | None = None) -> int:
        """Failures of this step that nothing has reset since (bounded retries).

        Two counts, and the larger is the answer. Failures of the action since
        it last succeeded: three records that each timed out once, with
        successes between them, are three faults retried once, not one step
        failing three times. And failures with these same ``inputs`` since they
        last succeeded: a success on another record says nothing about this
        one, and an agent that came back to a failing record after each success
        elsewhere would otherwise never reach the bound. A person resuming the
        review resets both. Read newest-first and stopped once both are
        settled, so this is proportional to the failures being counted.
        """
        wanted = None if inputs is None else json.loads(json.dumps(inputs, default=str))
        by_name, by_input = 0, 0
        name_open, input_open = True, wanted is not None
        for event in reversed(self.store.events(self.review_id, limit=_RETRY_SCAN_WINDOW)):
            if event["action"] == "review_resumed" or not (name_open or input_open):
                break
            failed = event["action"] == "tool_failed" and json_input(event) == action_name
            if not failed and event["action"] != action_name:
                continue
            same = input_open and json.loads(event["input_json"]) == wanted
            if failed:
                by_name += name_open
                by_input += same
            else:
                name_open, input_open = False, input_open and not same
        return max(by_name, by_input)

    def _event_id(self) -> str:
        """Mint the next event's id; ``self._parent`` is then the event before it.

        Every call site passes ``event_id=self._event_id()`` before
        ``parent_event=self._parent``, and keyword arguments are evaluated left
        to right. Reading ``self.last_event`` there instead, as every site once
        did, read it *after* this had overwritten it, and each event named
        itself as its own parent -- nine in ten events of a live ledger.
        """
        self._parent = self.last_event
        event_id = str(uuid.uuid4())
        self.last_event = event_id
        return event_id




def json_input(event: dict[str, Any]) -> str | None:
    return json.loads(event["input_json"]).get("action_name")


def risk_of_bias_decided(current: dict[str, Any], decision: Any, action: Action) -> dict[str, Any]:
    """The state update a reviewer's answer about one report's risk of bias makes.

    Approved, the adjudication is written to each instrument. Rejected, the
    assessment is one the reviewer says is wrong, and it is reset, so once the
    review resumes it is assessed again and asked about again; left live, the
    agent skipped it and it reached the phase gate with nobody's judgement on it.
    """
    report_id = action.input.get("target_id")
    entry = (current.get(Phase.RISK_OF_BIAS.collection) or {}).get(report_id)
    if decision.approved:
        return {Phase.RISK_OF_BIAS.collection: {report_id: adjudicated_risk_of_bias(dict(entry or {}), decision, action)}}
    if not entry:
        return {}
    reason = f"rejected by {decision.reviewer}" + (f": {decision.note}" if decision.note else "")
    return {Phase.RISK_OF_BIAS.collection: {report_id: {**entry, "reset": True, "reset_reason": reason}}}


def adjudicated_risk_of_bias(assessment: dict[str, Any], decision: Any, action: Action) -> dict[str, Any]:
    """A report's risk-of-bias entry with the adjudication written to each instrument it was assessed under.

    Each instrument is judged on its own: ``payload["by_framework"]`` carries
    an overall judgement and domain judgements per instrument. The entry's own
    ``final_adjudication`` is the first instrument's, as its other fields are,
    and falls back to the decision's own judgement where the payload names
    none -- the form an adjudication took before a report had several.
    """
    from kherad.domain.state.document import assessments_by_framework
    payload = decision.payload or {}
    given = payload.get("by_framework") or {}
    common = {"reviewer": decision.reviewer, "note": decision.note, "gate_id": action.input.get("gate_id"),
              "automated": bool(getattr(decision, "automated", False))}
    each = assessments_by_framework(assessment)
    first = next(iter(each), None)
    judged = {name: {"overall_judgment": (given.get(name) or {}).get("overall_judgment")
                     or (decision.decision if name == first else None),
                     "domain_judgments": (given.get(name) or {}).get("domain_judgments")
                     or (payload.get("domain_judgments") if name == first else None)} for name in each}
    if isinstance(assessment.get("assessments"), dict):
        assessment["assessments"] = {name: {**one, "final_adjudication": {**common, **judged[name]}}
                                     for name, one in each.items()}
    assessment["final_adjudication"] = {**common, **(judged.get(first) if first else
                                                    {"overall_judgment": decision.decision,
                                                     "domain_judgments": payload.get("domain_judgments")})}
    return assessment
