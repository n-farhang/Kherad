"""What the search agent can observe about its own progress.

Pure functions over persisted state. The agent reasons about *these* facts, so
the reasoning is reproducible from the review record and can be replayed and
argued with. Nothing here calls a model or mutates state. How the facts are
worded for the strategist is in ``search_strategy.prompt.yaml`` beside this module.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from kherad.domain.services import SearchSource
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Gate, StateKey
from kherad.infrastructure.prompts import prompts

PROMPTS = prompts("search_strategy")


@dataclass
class SourceProgress:
    source: str
    rounds: int = 0
    retrieved: int = 0
    new_records: int = 0
    last_new_records: int | None = None
    total_available: int | None = None
    truncated: bool = False
    searched: bool = False
    last_query: str | None = None
    error: str | None = None

    @property
    def zero_yield(self) -> bool:
        return self.searched and self.retrieved == 0

    @property
    def exhausted(self) -> bool:
        """The last round added nothing new, so this source has stopped contributing."""
        return self.rounds > 0 and self.last_new_records == 0


@dataclass
class SearchDiagnostics:
    """The observation the search agent acts on."""

    unique_records: int = 0
    total_occurrences: int = 0
    rounds: int = 0
    sources: dict[str, SourceProgress] = field(default_factory=dict)
    unsearched: list[str] = field(default_factory=list)
    zero_yield_sources: list[str] = field(default_factory=list)
    truncated_sources: list[str] = field(default_factory=list)
    marginal_yield: int | None = None
    saturated: bool = False
    minimum_unique_records: int = 0
    below_minimum: bool = False
    rejected_revisions: list[dict[str, Any]] = field(default_factory=list)
    revisions_applied: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["sources"] = {name: asdict(item) for name, item in self.sources.items()}
        return payload

    def summary(self) -> str:
        """A compact, model-readable statement of the observed situation."""
        text = PROMPTS.text
        marginal = text("no_round_yet") if self.marginal_yield is None else str(self.marginal_yield)
        lines = [
            text("unique_records", count=str(self.unique_records)),
            text("rounds", count=str(self.rounds)),
            text("marginal_yield", count=marginal),
        ]
        for name, item in sorted(self.sources.items()):
            if not item.searched:
                lines.append(text("source_not_searched", source=name))
                continue
            available = text("available_unknown") if item.total_available is None else str(item.total_available)
            notes = [text("source_progress", source=name, rounds=str(item.rounds), retrieved=str(item.retrieved),
                          new=str(item.new_records), available=available)]
            if item.truncated:
                notes.append(text("source_truncated"))
            if item.last_new_records is not None:
                notes.append(text("source_last_round", count=str(item.last_new_records)))
            if item.error:
                notes.append(text("source_error", error=str(item.error)))
            lines.append(", ".join(notes))
        if self.unsearched:
            lines.append(text("not_yet_searched", sources=", ".join(self.unsearched)))
        if self.zero_yield_sources:
            lines.append(text("returned_nothing", sources=", ".join(self.zero_yield_sources)))
        for item in self.rejected_revisions:
            lines.append(text("revision_rejected", source=str(item.get("source")),
                              note=str(item.get("note") or text("no_reason_given"))))
        return "\n".join(lines)


def build_diagnostics(state: dict[str, Any], sources: list[str], *,
                      minimum_unique_records: int | None = None,
                      saturation_threshold: int = 1) -> SearchDiagnostics:
    history = list(state.get(StateKey.SEARCH_HISTORY, []) or [])
    progress: dict[str, SourceProgress] = {name: SourceProgress(name) for name in sources}
    for entry in history:
        name = entry.get("source")
        if name not in progress:
            progress[name] = SourceProgress(name)
        item = progress[name]
        item.searched = True
        item.rounds += 1
        item.retrieved += int(entry.get("retrieved") or 0)
        new = int(entry.get("new_records") or 0)
        item.new_records += new
        item.last_new_records = new
        item.truncated = bool(entry.get("truncated")) or item.truncated
        item.last_query = entry.get("query")
        if entry.get("total_available") is not None:
            item.total_available = entry.get("total_available")
    for failure in state.get("search_failures", []) or []:
        name = failure.get("source")
        if name in progress:
            progress[name].error = failure.get("error")

    rounds = len(history)
    marginal = int(history[-1].get("new_records") or 0) if history else None
    minimum = int(minimum_unique_records if minimum_unique_records is not None
                  else state.get("minimum_unique_records", 0) or 0)
    unique = int(state.get("unique_records", 0) or 0) or len(ReviewState(state).records())

    rejected = [
        {"source": (item.get("input") or {}).get("source"),
         "proposed_query": (item.get("input") or {}).get("proposed_query"),
         "note": item.get("note")}
        for item in state.get(StateKey.HUMAN_REVIEW_QUEUE, []) or []
        if item.get("gate") == Gate.APPROVE_SEARCH_REVISION and item.get("status") == "rejected"
    ]

    unsearched = [name for name in sources if not progress[name].searched]
    saturated = bool(history) and not unsearched and marginal is not None and marginal < saturation_threshold
    return SearchDiagnostics(
        unique_records=unique,
        total_occurrences=int(state.get(StateKey.PRISMA, {}).get("records_identified") or 0),
        rounds=rounds,
        sources=progress,
        unsearched=unsearched,
        zero_yield_sources=[name for name, item in progress.items() if item.zero_yield],
        truncated_sources=[name for name, item in progress.items() if item.truncated],
        marginal_yield=marginal,
        saturated=saturated,
        minimum_unique_records=minimum,
        below_minimum=bool(minimum) and unique < minimum,
        rejected_revisions=rejected,
        revisions_applied=len(state.get("query_revisions", []) or []),
    )


# --------------------------------------------------------------- query checks
#: Each database's own field-tag syntax: how a query names the field a term is
#: searched in. Knowledge of the database's query language, so it is code.
_FIELD_TAGS = {
    SearchSource.PUBMED: re.compile(r"\[[^\]]+\]"),
    SearchSource.SCOPUS: re.compile(r"\b(TITLE-ABS-KEY|TITLE-ABS|TITLE|ABS|KEY|AUTH)\s*\(", re.I),
    SearchSource.WEB_OF_SCIENCE: re.compile(r"\b(TS|TI|AB|AK|ALL)\s*=", re.I),
    SearchSource.ACM_DL: re.compile(r"\b(Title|Abstract|Keyword)\s*:", re.I),
}


def balanced(query: str) -> bool:
    depth = 0
    for char in query:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and query.count('"') % 2 == 0


def validate_query(source: str, query: str, *, previous: str | None = None,
                   max_length: int = 8000) -> list[str]:
    """Reject a proposed query that is malformed or has lost the protocol's shape.

    These are mechanical checks only. They cannot tell whether a query is a good
    one, which is why an approved revision still requires a human decision.
    """
    problems: list[str] = []
    query = (query or "").strip()
    if not query:
        return ["the proposed query is empty"]
    if len(query) > max_length:
        problems.append(f"the proposed query is longer than {max_length} characters")
    if not balanced(query):
        problems.append("unbalanced parentheses or quotes")
    if re.search(r"[“”‘’]", query):
        problems.append("contains typographic quotes, which databases do not accept")
    tag = _FIELD_TAGS.get(source)
    if tag and previous and tag.search(previous) and not tag.search(query):
        problems.append(f"the {source} field tags present in the approved query are missing from the proposal")
    if previous:
        blocks_before = previous.count(" AND ")
        blocks_after = query.count(" AND ")
        if blocks_after < blocks_before:
            problems.append(
                f"the proposal joins fewer concept blocks with AND than the approved query "
                f"({blocks_after} vs {blocks_before}), which silently widens the question")
    return problems
