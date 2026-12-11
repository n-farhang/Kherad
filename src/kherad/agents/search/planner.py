from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.agents.search.models import SearchPlan
from kherad.domain.contracts import Action
from kherad.domain.services import SearchSource
from kherad.domain.state.keys import Gate, StateKey


@dataclass
class SearchAgent:
    """A bounded search planner. It chooses sources from observed yield, not a pipeline order."""

    plan: SearchPlan
    name: str = "search_agent"
    minimum_unique_records: int = 3
    maximum_rounds: int = 3
    minimum_marginal_yield: int = 1

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
            return None
        searched_so_far = set(state.get(StateKey.SEARCHED_SOURCES, []))
        unsearched = [source for source in self.plan.selected_sources if source not in searched_so_far]
        if state.get(StateKey.SEARCH_SUFFICIENT) and not unsearched:
            return Action(Gate.SEARCH_COMPLETE, requires_human=True, input={"gate": "search_approval"})
        round_number = int(state.get("search_round", 0))
        if round_number >= self.maximum_rounds:
            return Action(Gate.SEARCH_SUFFICIENCY_ESCALATION, requires_human=True, input={"gate": "search_sufficiency"})
        searched = set(state.get(StateKey.SEARCHED_SOURCES, []))
        candidates = [source for source in self.plan.selected_sources if source not in searched]
        if not candidates:
            candidates = list(self.plan.selected_sources)
        source = candidates[0]
        query_version = self.plan.query_version
        if state.get("unique_records", 0) and not state.get(StateKey.SEARCH_SUFFICIENT):
            query_version += 1
            crossref = SearchSource.CROSSREF.value
            source = crossref if crossref in self.plan.database_queries and crossref not in searched else source
            action_name = "revise_search"
        else:
            action_name = "search"
        return Action(
            action_name,
            tool="scholarly_search",
            input={
                "action_name": action_name,
                "source": source,
                "query": self.plan.query_for(source),
                "query_version": query_version,
                "rationale": self.plan.rationale if action_name == "search" else "observed yield below the approved sufficiency threshold",
            },
            rationale=self.plan.rationale,
        )


def build_search_plan(review_question: str, criteria: dict[str, Any], sources: list[str]) -> SearchPlan:
    """Create a transparent plan from the approved protocol.

    A protocol may supply a verbatim query per database under
    ``database_queries``; each database has its own syntax, so those strings are
    used exactly as the reviewer wrote them. Sources without an explicit query
    fall back to a query built from the declared concepts.
    """
    explicit = {key: value.strip() for key, value in (criteria.get("database_queries") or {}).items()
                if isinstance(value, str) and value.strip()}
    concepts = criteria.get("concepts") or ({} if explicit else {"question": [review_question]})
    fallback = " AND ".join(f"({' OR '.join(terms)})" for terms in concepts.values() if terms) or review_question
    queries = {source: explicit.get(source) or fallback for source in sources}
    if explicit:
        rationale = "Per-database queries were supplied verbatim by the approved review protocol."
    else:
        rationale = "Sources and concepts were supplied by the approved review configuration."
    return SearchPlan(
        query_version=1,
        concepts=concepts,
        database_queries=queries,
        selected_sources=list(sources),
        rationale=rationale,
        citation_chasing=criteria.get("citation_chasing", []),
    )
