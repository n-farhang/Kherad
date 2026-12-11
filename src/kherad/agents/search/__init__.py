"""Scholarly search, normalization, occurrence tracking, and deduplication."""

from kherad.agents.search.adapters import (
    AcmDigitalLibraryAdapter,
    CochraneLibraryAdapter,
    CrossrefAdapter,
    EmbaseAdapter,
    EuropePmcAdapter,
    IeeeXploreAdapter,
    OpenAlexAdapter,
    PubMedAdapter,
    ScopusAdapter,
    SemanticScholarAdapter,
    WebOfScienceAdapter,
)
from kherad.agents.search.citations import OpenAlexCitations
from kherad.agents.search.models import BibliographicRecord, DatabaseOccurrence, SearchPage, SearchPlan
from kherad.agents.search.repository import SearchRepository

__all__ = [
    "AcmDigitalLibraryAdapter", "BibliographicRecord", "CochraneLibraryAdapter", "CrossrefAdapter", "EmbaseAdapter",
    "DatabaseOccurrence", "EuropePmcAdapter", "IeeeXploreAdapter",
    "OpenAlexAdapter", "OpenAlexCitations", "PubMedAdapter", "ScopusAdapter",
    "SearchPage", "SearchPlan", "SearchRepository",
    "SemanticScholarAdapter", "WebOfScienceAdapter",
]
