"""The protocol as the title/abstract screeners are shown it.

The same criteria, numbered the same way, as the full-text assessors see
(``domain.eligibility.structure_criteria``), so that "I3" names one criterion
at both stages. What differs is which of them are asked: the ones the protocol
leaves to the full text are listed as such and not judged here, and the
ones it names as core carry the terms that confirm an abstract never
mentions them.
"""
from __future__ import annotations

from typing import Any

from kherad.domain.eligibility import core_criteria, deferred_criteria, structure_criteria
from kherad.domain.state.keys import StateKey


def screening_protocol(state: dict[str, Any]) -> dict[str, Any]:
    """``{"research_question", "inclusion", "exclusion", "notes", "glossary", "deferred", "core"}`` from the review state.

    ``deferred`` holds criterion ids (``I1``, ``E2``) in protocol order;
    ``core`` maps an inclusion criterion's id to the terms that confirm an
    abstract never mentions it, and the exclusion reason to report when so. Read from
    the review configuration first and the state's own lists after it, as the
    full-text tool reads them, so an older review with no configuration still
    screens against its criteria.
    """
    config = state.get(StateKey.REVIEW_CONFIG) or {}
    criteria = state.get("criteria") or {}
    inclusion = config.get("inclusion_criteria") or state.get("inclusion_criteria") or criteria.get("inclusion") or []
    exclusion = config.get("exclusion_criteria") or state.get("exclusion_criteria") or criteria.get("exclusion") or []
    structured = structure_criteria(inclusion, exclusion)
    return {"research_question": config.get("research_question") or "", **structured,
            "glossary": list(config.get("glossary") or []),
            # The review's own wording for the pieces it may replace (domain.config).
            "prompt_overrides": dict(config.get("prompt_overrides") or {}),
            "deferred": deferred_criteria(structured, config.get("fulltext_only_criteria")),
            "core": core_criteria(structured, config.get("core_criteria"))}


def fulltext_only_texts(state: dict[str, Any]) -> list[str]:
    """The criterion texts screening left to the full text, for the entry's criteria snapshot."""
    return list((state.get(StateKey.REVIEW_CONFIG) or {}).get("fulltext_only_criteria") or [])


def core_texts(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The protocol's core concepts, for the entry's criteria snapshot."""
    return list((state.get(StateKey.REVIEW_CONFIG) or {}).get("core_criteria") or [])
