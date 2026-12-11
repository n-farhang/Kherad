from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BibliographicRecord:
    title: str
    source: str
    authors: list[str] = field(default_factory=list)
    journal: str | None = None
    publication_date: str | None = None
    doi: str | None = None
    pmid: str | None = None
    abstract: str | None = None
    url: str | None = None
    identifiers: dict[str, str] = field(default_factory=dict)


@dataclass
class DatabaseOccurrence:
    record_key: str
    source: str
    query: str
    searched_at: str
    rank: int
    raw_identifier: str | None = None


@dataclass
class SearchPage:
    records: list[BibliographicRecord]
    total_available: int | None
    page: int
    page_size: int
    next_page: int | None = None


@dataclass
class SearchPlan:
    query_version: int
    concepts: dict[str, list[str]]
    database_queries: dict[str, str]
    selected_sources: list[str]
    rationale: str
    citation_chasing: list[str] = field(default_factory=list)

    def query_for(self, source: str) -> str:
        if source not in self.database_queries:
            raise KeyError(f"no query planned for source: {source}")
        return self.database_queries[source]
