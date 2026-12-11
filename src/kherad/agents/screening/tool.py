from __future__ import annotations

import json
from typing import Any, Callable

from kherad.agents.screening.deliberation import (
    needs_deliberation,
    peer_briefs,
    position_change,
    summarize_deliberation,
)
from kherad.agents.screening.lookahead import Halted, Lookahead
from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.panel import ask_all, describe_failures, failed_evaluators, first_failure
from kherad.agents.screening.planner import pending_records
from kherad.agents.screening.protocol import core_texts, fulltext_only_texts, screening_protocol
from kherad.agents.screening.verification import ground_judgements, verify_decision
from kherad.domain.consensus import automated_decision, evaluator_model, independence_of, summarize_votes
from kherad.domain.contracts import Action, Observation
from kherad.domain.state import updates
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.llm import LLMRefusedError

Evaluator = Callable[[dict[str, Any], dict[str, Any]], ScreeningDecision]






class ScreeningTool:
    """Run three title/abstract evaluators and persist an advisory recommendation.

    The tool never decides inclusion.  It records three assessments, verifies
    that quoted evidence exists in the immutable record, summarises agreement
    deterministically, and asks for a human decision.
    """

    name = "title_abstract_screening"

    def __init__(self, evaluator: Evaluator | list[Evaluator], *, model_version: str = "mock-screening-v1",
                 gate_each_record: bool = False, human_required: bool = True,
                 deliberate: bool = True) -> None:
        #: False only when the protocol says screening decisions are not the
        #: reviewer's. The consensus is then written to its own field, never to
        #: ``human_final_decision``, so nothing downstream can read an automated
        #: decision as a person's.
        self.human_required = human_required
        #: When true the workflow stops for a decision after every record, which is
        #: how this ran originally. It makes the reviewer wait for the evaluators
        #: between every decision, and over a few thousand records that is most of
        #: the elapsed time. The default is to assess the whole corpus first and
        #: put the reviewer in front of a full queue.
        self.gate_each_record = gate_each_record
        #: Whether disagreeing screeners are made to read each other before the
        #: reviewer sees the record. Off unless the evaluators can actually argue —
        #: a mock or heuristic evaluator has no deliberate() and silently skips it.
        self.deliberate = deliberate
        #: Answers asked for ahead of their step, when more than one record runs at once.
        self.lookahead = Lookahead()
        if isinstance(evaluator, list):
            if len(evaluator) != 3:
                raise ValueError("exactly three AI screeners are required")
            self.evaluators = list(evaluator)
            self.independence = independence_of([evaluator_model(item) for item in evaluator])
        else:
            self.evaluators = [evaluator, evaluator, evaluator]
            self.independence = "replicated_single_evaluator"
        self.model_version = model_version

    def _deliberate(self, record: dict[str, Any], state: dict[str, Any],
                    independent: list[dict[str, Any]]) -> dict[str, Any] | None:
        """One round of argument. Returns ``None`` when it could not happen at all.

        A failure here is not a screening failure. The independent round already
        stands and the reviewer can act on it, so a model that times out or returns
        malformed output during deliberation costs the conversation, not the record.
        Each screener that could not answer is recorded as holding its position,
        which is what it did.
        """
        if not all(hasattr(evaluator, "deliberate") for evaluator in self.evaluators):
            return None
        focuses = [item.get("focus", "") for item in independent]
        protocol = screening_protocol(state)
        after: list[dict[str, Any]] = []
        errors: list[str] = []
        outcomes = ask_all(self.evaluators, lambda evaluator, position: evaluator.deliberate(
            record, state, independent[position], peer_briefs(independent, position)))
        for position, (revised, exc) in enumerate(outcomes):
            try:
                if exc is not None:
                    raise exc
                revised = ground_judgements(record, revised, protocol)
                entry = revised.__dict__.copy()
                verification = verify_decision(record, revised)
                entry["verification"] = verification.__dict__
                if not verification.valid:
                    # Same rule as the independent round: a quote that is not in the
                    # record does not become grounded by being said in an argument.
                    entry["uncertainty"] = "ungrounded evidence"
                entry["focus"] = focuses[position]
                entry["position"] = position_change(independent[position], entry)
            except Exception as exc:
                errors.append(f"{focuses[position] or position}: {type(exc).__name__}: {exc}")
                entry = dict(independent[position])
                entry["position"] = "held"
                entry["deliberation_error"] = f"{type(exc).__name__}: {exc}"
            after.append(entry)
        summary = summarize_deliberation(independent, after)
        summary["independent"] = self.independence == "independent_evaluators"
        if errors:
            summary["errors"] = errors
        return {"independent_positions": [dict(item) for item in independent],
                "positions": after, "summary": summary}

    def set_aside(self, state: dict[str, Any], action: Action, reason: str) -> Observation:
        """Leave the record to the reviewer, with the reason, when no model the agent can reach screens it.

        As full-text eligibility does. The entry carries no votes and no
        recommendation -- nothing was judged -- and the screening-complete gate
        refuses while it has no decision, so it cannot leave the review
        uncounted. Screening goes on with the next record meanwhile: one record
        a free model would not answer blocked a review whole.
        """
        record_key = action.input["record_key"]
        payload = {"record_key": record_key, "record_snapshot": dict(action.input["record"]),
                   "criteria_snapshot": {"inclusion": state.get("inclusion_criteria", []),
                                         "exclusion": state.get("exclusion_criteria", []),
                                         "fulltext_only": fulltext_only_texts(state), "core": core_texts(state)},
                   "agent_decision_a": None, "agent_decision_b": None, "agent_decision_c": None,
                   "automated_consensus": {"recommendation": "no consensus", "agreement": None,
                                           "note": f"not assessed by the agents: {reason}; a reviewer decides"},
                   "evaluator_independence": self.independence, "assessment_set_aside": reason,
                   StateKey.HUMAN_FINAL_DECISION: None}
        existing = ReviewState(state).entry(Phase.SCREENING, record_key)
        if existing and not existing.withdrawn:
            for field in (StateKey.HUMAN_FINAL_DECISION, "decision_history", "assessment_history"):
                if existing.get(field):
                    payload[field] = existing.get(field)
        update = updates.combine(updates.record_entry(Phase.SCREENING, record_key, payload),
                                 updates.advance_record_index(state))
        return Observation(True, result={"state_update": update, "decision": payload,
                                         "needs_human": self.gate_each_record},
                           uncertainty=payload["automated_consensus"]["note"])

    def halt(self, forget: bool = False) -> None:
        """A pause, a stop or a reset: start no more work ahead (``lookahead``)."""
        self.lookahead.halt(forget)

    def resume(self) -> None:
        self.lookahead.resume()

    def _assess(self, record_key: str, record: dict[str, Any], state: dict[str, Any],
                go_on: Callable[[], bool] = lambda: True) -> dict[str, Any]:
        """Everything a step records about a record that comes from the models.

        The three screeners asked at once, their quotes checked, their votes
        summarised and, where they disagree, their round of argument. Nothing
        here depends on when the record is written, which is what lets
        ``lookahead`` do all of it for the next records while this one is
        recorded. Returns ``{"failure": Observation}`` or the assessment.
        ``go_on`` is checked before each round of calls; work done ahead of its
        step stops there when the run is paused or stopped.
        """
        if not go_on():
            raise Halted(record_key)
        # All three at once. Independence is unchanged: none sees another's answer.
        outcomes = ask_all(self.evaluators, lambda evaluator, _: evaluator(record, state))
        # One screener's refusal leaves the whole record to a person: asking again
        # would retry around the classifier, and two votes are not the panel's.
        refused = [str(exc) for _, exc in outcomes if isinstance(exc, LLMRefusedError)]
        if refused:
            return {"refused": "; ".join(dict.fromkeys(refused))}
        failed = first_failure(outcomes)
        if failed is not None:  # malformed model output, transport error, ...
            # A model the endpoint does not serve fails the same way on every try.
            which = failed_evaluators(outcomes, self.evaluators)
            return {"failure": Observation(False, result={"failed_evaluators": which},
                                           message=f"AI screener failed: {describe_failures(which, 'screener')}",
                                           retryable=getattr(failed, "retryable", True))}
        decisions: list[ScreeningDecision] = [decision for decision, _ in outcomes if decision is not None]
        if len(decisions) != 3 or any(decision.record_key != record_key for decision in decisions):
            return {"failure": Observation(False, retryable=False, message="three AI screeners are "
                                           "required and must return the correct record")}
        agent_payloads = []
        focuses = [getattr(getattr(item, "settings", None), "persona", "") for item in self.evaluators]
        protocol = screening_protocol(state)
        for position, decision in enumerate(decisions):
            # A per-criterion vote is derived again from the judgements whose
            # quotes are in the record; an unfound quote counts for nothing.
            decision = ground_judgements(record, decision, protocol)
            verification = verify_decision(record, decision)
            payload = decision.__dict__.copy()
            # Which reading of the protocol produced this. Recorded whether or not
            # they argue: a reviewer reading three assessments should be able to see
            # that they came from three different vantage points, not three tries.
            payload["focus"] = focuses[position]
            payload["verification"] = verification.__dict__
            if not verification.valid:
                payload["uncertainty"] = "ungrounded evidence"
            agent_payloads.append(payload)
        consensus = summarize_votes([item["decision"] for item in agent_payloads])
        consensus["independent"] = self.independence == "independent_evaluators"
        if not consensus["independent"]:
            consensus["note"] = ("One model made all three assessments (three viewpoints from one model); "
                                 "agreement is not independent evidence.")
        # The screeners disagreed, so let them read each other before the reviewer
        # sees it. The independent round is the evidence and is not touched by
        # what follows; the argument is recorded beside it.
        argue = self.deliberate and needs_deliberation(consensus)
        if argue and not go_on():
            raise Halted(record_key)
        deliberation = self._deliberate(record, state, agent_payloads) if argue else None
        return {"decisions": decisions, "agent_payloads": agent_payloads, "consensus": consensus,
                "deliberation": deliberation}

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        record_key = action.input["record_key"]
        record = action.input["record"]
        # With more than one record at a time (``lookahead``) this record may have
        # been assessed -- asked, checked and argued -- while an earlier one was
        # being written; what is recorded, and when, is the same.
        assessment = self.lookahead.outcomes(
            record_key, record, json.dumps(screening_protocol(state), sort_keys=True, default=str),
            lambda key, item, go_on: self._assess(key, item, state, go_on),
            lambda: [pair for pair in pending_records(state) if pair[0] != record_key])
        if "failure" in assessment:
            return assessment["failure"]
        if "refused" in assessment:
            return self.set_aside(state, action, assessment["refused"])
        decisions, agent_payloads = assessment["decisions"], assessment["agent_payloads"]
        consensus, deliberation = assessment["consensus"], assessment["deliberation"]
        payload = {"record_key": record_key, "record_snapshot": dict(record),
                   "criteria_snapshot": {"inclusion": state.get("inclusion_criteria", []),
                                         "exclusion": state.get("exclusion_criteria", []),
                                         # Asked of the full text, not of this record's abstract.
                                         "fulltext_only": fulltext_only_texts(state),
                                         # Excluded when the abstract never mentions them.
                                         "core": core_texts(state)},
                   "agent_decision_a": agent_payloads[0], "agent_decision_b": agent_payloads[1],
                   "agent_decision_c": agent_payloads[2],
                   "automated_consensus": consensus,
                   "evaluator_independence": self.independence,
                   # Said once on the entry, not only inside each vote, so a list
                   # and a report can count records decided on the title alone.
                   "title_only": any(getattr(decision, "title_only", False) for decision in decisions),
                   StateKey.HUMAN_FINAL_DECISION: None}
        if deliberation is not None:
            payload["deliberation"] = deliberation
            payload["deliberated_consensus"] = deliberation["summary"]
        if not self.human_required:
            payload[StateKey.AUTOMATED_FINAL_DECISION] = automated_decision(consensus, self.model_version, agent_payloads,
                                                                     deliberation=deliberation)
        existing = ReviewState(state).entry(Phase.SCREENING, record_key)
        if existing and not existing.withdrawn:
            # A re-assessment replaces the evaluators' votes, not the reviewer's
            # decision, which was made on the record and stands until revised.
            for field in (StateKey.HUMAN_FINAL_DECISION, "decision_history", "assessment_history"):
                if existing.get(field):
                    payload[field] = existing.get(field)
        update = updates.combine(updates.record_entry(Phase.SCREENING, record_key, payload),
                                 updates.advance_record_index(state))
        ungrounded = any(not item["verification"]["valid"] for item in agent_payloads)
        confident = consensus["unanimous"] and consensus["independent"] and not ungrounded
        uncertainty = consensus["agreement"] + ("; ungrounded evidence" if ungrounded else "")
        return Observation(True, result={"state_update": update, "decision": payload,
                                         "needs_human": self.gate_each_record},
                           confidence=0.9 if confident else 0.5, uncertainty=uncertainty,
                           source_references=sum((decision.provenance_references for decision in decisions), []))


class AutomatedScreeningDecisionTool:
    """Give an automated decision to records screened before the review became unattended.

    The screening tool writes an automated decision at assessment time when the
    protocol says there is no reviewer. Records assessed *before* that setting was
    chosen have none, and nothing else would ever give them one: the planner used
    to skip them, the completion gate opened anyway, and they left the review
    without being included, excluded or counted.

    This applies the protocol's own rule to the consensus already stored, so the
    decision is the one those records would have received had the policy been in
    force when they were screened — not a new judgement, and not a human's.
    """

    name = "automated_screening_decision"

    def __init__(self, *, model_version: str = "automated-screening-v1") -> None:
        self.model_version = model_version

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        screening = ReviewState(state).entries(Phase.SCREENING)
        keys = [key for key in (action.input.get("record_keys") or [])
                if key in screening and not screening[key].withdrawn
                and not (screening[key].human_final_decision
                         or screening[key].automated_final_decision)
                # Set aside: no model assessed it, so there is no consensus to apply a rule to.
                and not screening[key].get("assessment_set_aside")]
        if not keys:
            return Observation(True, result={"state_update": {}, "applied": 0},
                               uncertainty="no screened record was missing a decision")
        update = {}
        for key in keys:
            item = screening[key].raw
            consensus = item.get("automated_consensus") or {}
            decision = automated_decision(consensus, self.model_version,
                                          [item.get(k) for k in ("agent_decision_a", "agent_decision_b", "agent_decision_c")],
                                          deliberation=item.get("deliberation"))
            # Said on the decision itself, because a reader looking at this record
            # should see that the policy changed after it was assessed rather than
            # having to reconstruct it from timestamps.
            decision["applied_retrospectively"] = True
            decision["note"] = ("screened while the review required a reviewer, decided by the "
                                "protocol's automated rule after it was set to run unattended")
            update[key] = {**item, StateKey.AUTOMATED_FINAL_DECISION: decision}
        # The stored PRISMA counters are maintained per decision everywhere else, so
        # writing decisions without them leaves the stored flow describing a review
        # of two records while the recorded decisions describe fifty-two.
        decided = {**{key: entry.raw for key, entry in screening.items()}, **update}
        finals = [(item.get(StateKey.HUMAN_FINAL_DECISION) or item.get(StateKey.AUTOMATED_FINAL_DECISION) or {}).get("decision")
                  for item in decided.values() if not item.get("withdrawn")]
        prisma = {"records_screened": sum(1 for d in finals if d in {"include", "exclude"}),
                  "title_abstract_excluded": finals.count("exclude"),
                  "records_requiring_full_text": finals.count("include")}
        return Observation(
            True, result={"state_update": updates.combine(updates.record_entries(Phase.SCREENING, update),
                                                          updates.prisma(prisma)),
                          "applied": len(keys)},
            confidence=0.5, uncertainty=f"{len(keys)} record(s) decided by rule, not by a reviewer")
