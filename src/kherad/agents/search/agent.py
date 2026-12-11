"""A search agent that observes its own results and replans.

The loop is genuine: it searches, observes what each database returned, asks a
strategist to reason about the shortfall, probes a proposed revision against the
database before committing to it, and takes the revision to a human gate. It
stops when the databases stop yielding, when the reviewer rejects a change, or
when its revision budget is spent.

Routing is deterministic on purpose. Which database to search next, and when to
stop, follow from the observation; a model is used where judgement is actually
required, which is reformulating a query and judging whether more searching is
worthwhile. That keeps the expensive, fallible step small, auditable, and
human-gated, and leaves the rest reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.agents.search.diagnostics import build_diagnostics
from kherad.agents.search.models import SearchPlan
from kherad.domain.contracts import Action
from kherad.domain.state.keys import Gate, StateKey


@dataclass
class AgenticSearchAgent:
    """Plan, search, observe, revise, and stop, over persisted state."""

    plan: SearchPlan
    name: str = "search_agent"
    minimum_unique_records: int = 0
    maximum_rounds: int = 12
    saturation_threshold: int = 1

    # ------------------------------------------------------------- helpers
    def effective_queries(self, state: dict[str, Any]) -> dict[str, str]:
        """The query in force per database: an approved revision, else the protocol's."""
        active = state.get("active_queries") or {}
        return {source: (active.get(source) or self.plan.query_for(source))
                for source in self.plan.selected_sources}

    def _search(self, source: str, query: str, round_number: int, rationale: str) -> Action:
        return Action("search", "scholarly_search", {
            "action_name": "search", "source": source, "query": query,
            "query_version": self.plan.query_version + round_number,
            "rationale": rationale,
        }, rationale=rationale)

    def _revision_gate(self, state: dict[str, Any], pending: dict[str, Any],
                       queries: dict[str, str]) -> Action:
        source = pending.get("source")
        revisions = list(state.get("query_revisions", []) or [])
        applied = {**pending, "previous_query": queries.get(source), "approved": True}
        return Action(
            Gate.APPROVE_SEARCH_REVISION, requires_human=True,
            input={
                "gate": "search_revision",
                "source": source,
                "previous_query": queries.get(source),
                "proposed_query": pending.get("proposed_query"),
                "concept_block": pending.get("concept_block"),
                "change": pending.get("change"),
                "rationale": pending.get("rationale"),
                "expected_effect": pending.get("expected_effect"),
                "probe": pending.get("probe"),
                "model_version": pending.get("model_version"),
                # A phase agent's comparison: every query it tested before choosing this one.
                "agent_probes": pending.get("agent_probes"),
                # Applied only if the reviewer approves.
                "human_state_update": {
                    "active_queries": {source: pending.get("proposed_query")},
                    "pending_revision": None,
                    "query_revisions": revisions + [applied],
                },
            },
            rationale=str(pending.get("rationale") or ""),
        )

    # -------------------------------------------------------------- routing
    def choose_action(self, state: dict[str, Any]) -> Action | None:
        status = str(state.get("status", ""))
        if status in {"completed", "blocked"} or status.startswith("awaiting_human"):
            return None
        queries = self.effective_queries(state)
        sources = self.plan.selected_sources
        diagnostics = build_diagnostics(
            state, sources,
            minimum_unique_records=self.minimum_unique_records,
            saturation_threshold=self.saturation_threshold,
        )
        # A record-count threshold can be met by the first database alone. That
        # is not a sufficient search — it is one database — and proposing
        # completion here let an automated review approve itself with the other
        # protocol sources never run. Sufficiency is only proposed once every
        # selected source has been searched with its current query.
        if state.get(StateKey.SEARCH_SUFFICIENT) and not diagnostics.unsearched:
            return Action(Gate.SEARCH_COMPLETE, requires_human=True, input={"gate": "search_approval"})
        diagnostics = build_diagnostics(
            state, sources,
            minimum_unique_records=self.minimum_unique_records,
            saturation_threshold=self.saturation_threshold,
        )

        # A proposal in flight: check it against the database, then take it to the reviewer.
        pending = state.get("pending_revision")
        if pending and pending.get("proposed_query"):
            if pending.get("probe") is None:
                return Action("probe_search_revision", "scholarly_search", {
                    "action_name": "probe_search_revision",
                    "source": pending.get("source"),
                    "query": pending.get("proposed_query"),
                    "probe": True,
                }, rationale="Check how many records the proposed query returns before asking for approval.")
            return self._revision_gate(state, pending, queries)

        if diagnostics.rounds >= self.maximum_rounds:
            return Action(Gate.SEARCH_SUFFICIENCY_ESCALATION, requires_human=True,
                          input={"gate": "search_sufficiency",
                                 "reason": f"the search reached its limit of {self.maximum_rounds} rounds",
                                 "diagnostics": diagnostics.to_dict()})

        # A database whose query changed since it was last run must be run again.
        stale = [source for source in sources
                 if diagnostics.sources[source].searched
                 and diagnostics.sources[source].last_query != queries[source]]
        if stale:
            return self._search(stale[0], queries[stale[0]], diagnostics.rounds,
                                "Re-running this database with the query the reviewer approved.")

        if diagnostics.unsearched:
            source = diagnostics.unsearched[0]
            return self._search(source, queries[source], diagnostics.rounds,
                                self.plan.rationale or "Searching a database named in the protocol.")

        # Everything has been searched with its current query: reason about what to do next.
        if not state.get("search_strategy_conclusion"):
            return Action("plan_search_revision", "search_strategy", {
                "action_name": "plan_search_revision",
                "sources": list(sources),
                "queries": queries,
            }, rationale="Every database has been searched; decide whether a query revision is justified.")

        return Action(Gate.SEARCH_COMPLETE, requires_human=True,
                      input={"gate": "search_approval",
                             "conclusion": state.get("search_strategy_conclusion"),
                             "diagnostics": diagnostics.to_dict()})
