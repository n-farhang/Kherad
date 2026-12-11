"""Composition layer for the complete state-driven review workflow.

``ProductionReviewAgent`` is deliberately a *fixed methodological sequence*:
PRISMA phases must happen in order, so the top-level planner is a state
machine over persisted phase flags, not a free-form planner.  Agentic
behaviour (retrying, replanning, escalating, choosing among tools) lives in
the phase delegates it dispatches to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

from kherad.domain.contracts import Action, Agent
from kherad.domain.state.keys import Gate, StateKey

PHASE_ORDER = ("search", "deduplication", "screening", "fulltext", "risk_bias", "synthesis", "reporting")






@dataclass
class ProductionReviewAgent:
    #: Phase-specific ``awaiting_human_*`` statuses apply to this planner. Checked as
    #: a capability, not by name, so a planner that wraps this one keeps them.
    uses_phase_human_states: ClassVar[bool] = True
    #: This planner runs the whole review, so a phase's gate is not the end of it
    #: and closing the review has to pass the completion audit. A phase agent run
    #: on its own as the planner (a test, the mock review) has neither property.
    drives_whole_review: ClassVar[bool] = True

    delegates: dict[str, Agent]
    name: str = "production_review_orchestrator"
    _phase_order: tuple[str, ...] = field(default=PHASE_ORDER, init=False)

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
            return None
        if not state.get(StateKey.CRITERIA_APPROVED):
            return Action(Gate.APPROVE_CRITERIA, requires_human=True,
                          input={"gate": "criteria_approval"})
        if not state.get(StateKey.SEARCH_APPROVED):
            if "search" in self.delegates:
                return self.delegates["search"].choose_action(state)
            if state.get(StateKey.RECORDS):
                # Records were imported manually (UI metadata search); the reviewer
                # must confirm the search strategy before screening starts.
                return Action(Gate.SEARCH_COMPLETE, requires_human=True, input={"gate": "search_approval"})
            return Action(Gate.SEARCH_COMPLETE, requires_human=True,
                          input={"gate": "search_approval", "reason": "no records imported yet"})
        if state.get(StateKey.RECORDS) and not state.get(StateKey.DEDUPLICATED):
            if "deduplication" not in self.delegates:
                raise RuntimeError("production workflow requires a deduplication delegate")
            return self.delegates["deduplication"].choose_action(state)
        if not state.get(StateKey.SCREENING_COMPLETE) and "screening" in self.delegates:
            return self.delegates["screening"].choose_action(state)
        if not state.get(StateKey.FULLTEXT_COMPLETE) and "fulltext" in self.delegates:
            return self.delegates["fulltext"].choose_action(state)
        if not state.get(StateKey.RISK_BIAS_COMPLETE) and "risk_bias" in self.delegates:
            return self.delegates["risk_bias"].choose_action(state)
        if not state.get(StateKey.SYNTHESIS_APPROVED) and "synthesis" in self.delegates:
            return self.delegates["synthesis"].choose_action(state)
        if not state.get(StateKey.REPORT_APPROVED) and "reporting" in self.delegates:
            return self.delegates["reporting"].choose_action(state)
        if not state.get(StateKey.FINAL_APPROVAL):
            return Action(Gate.COMPLETE_REVIEW, requires_human=True,
                          input={"gate": "final_review_approval"})
        return None


