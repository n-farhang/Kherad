"""Deduplication: one record per study, and what was merged to get there.

An identifier match is a fact; a title match is a guess. The two are
recorded apart so a reviewer can be asked about the guesses and only the
guesses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.agents.search.repository import SearchRepository, normalize_text
from kherad.domain.contracts import Action, Observation
from kherad.domain.derivations.prisma import identification_counts
from kherad.domain.state.keys import StateKey


def _identified(record: dict[str, Any]) -> bool:
    return bool(record.get("doi") or record.get("pmid") or (record.get("identifiers") or {}).get("pmcid"))


def _keep_decided(found: list[dict[str, Any]], previous: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """This run's candidates, with every pair already decided kept as it was decided.

    Deduplication runs again whenever a record joins the review -- a hand-searched
    paper, a full text the reviewer uploaded -- because the new record has not been
    compared with anything. Rebuilding the candidates from scratch threw away
    every decision already taken on them: a reviewer's "duplicate" or "distinct",
    a revision of an automated one. A pair is the same pair whichever of its
    records is named first; a decided pair this run no longer finds is kept too,
    since a decision is not undone by the records' titles changing.
    """
    pair = lambda c: frozenset((c.get("record_key"), c.get("matched_key")))  # noqa: E731
    decided = {pair(c): c for c in previous if c.get("resolved")}
    kept = [decided.pop(pair(c), c) for c in found]
    return kept + list(decided.values())


def _title_candidate(key: str, record: dict[str, Any], match: str, other: dict[str, Any]) -> dict[str, Any]:
    """A same-title pair, the copy to drop first.

    Two records with one title and *different* identifiers are often two
    records -- an erratum, a preprint -- and are for a person to call. A record
    with no identifier at all beside one that has the same title is the same
    paper entered twice, typically from a reference list: the identified record
    is the one kept, so the other is named as the duplicate.
    """
    if _identified(record) != _identified(other):
        drop, keep = (key, match) if not _identified(record) else (match, key)
        return {"record_key": drop, "matched_key": keep, "method": "normalized_title_unidentified",
                "confidence": 0.95, "ambiguous": False, "human_required": True,
                "reason": "identical normalised title; this copy has no identifier", "resolved": False}
    return {"record_key": key, "matched_key": match, "method": "normalized_title",
            "confidence": 0.85, "ambiguous": True, "human_required": True,
            "reason": "identical normalised title with different identifiers", "resolved": False}

@dataclass
class DeduplicationAgent:
    name: str = "deduplication_agent"

    def choose_action(self, state: dict[str, Any]) -> Action:
        return Action("deduplicate_records", "deduplication", {"record_count": len((state.get(StateKey.RECORDS) or {}))})


@dataclass
class DeduplicationTool:
    """Identifier-based deduplication with transparent PRISMA accounting.

    Identifier matches (DOI/PMID/PMCID) are already collapsed by the search
    repository, so this tool never re-keys or removes records.  It reports the
    identified/unique/duplicate counts from the repository when available and
    flags *possible* title duplicates for a human decision instead of merging
    them silently.
    """

    name: str = "deduplication"
    repository: SearchRepository | None = None

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        records = (state.get(StateKey.RECORDS) or {}) or {}
        if self.repository is not None:
            occurrences = self.repository.count_occurrences()
            unique = self.repository.count_records()
            method = "repository_identifier_occurrences"
        else:
            # No occurrence table: the identifier duplicates are whatever the
            # stored figure holds beyond the title pairs already merged, which
            # identification_counts adds again below. Counted from the records
            # each run, so one added since is identified too.
            unique = len(records)
            held = len({c.get("record_key") for c in state.get(StateKey.DEDUPLICATION_CANDIDATES) or []
                        if c.get("resolved") == "duplicate"})
            stored = int((state.get(StateKey.PRISMA) or {}).get("duplicate_occurrences", 0) or 0)
            occurrences = unique + max(0, stored - held)
            method = "state_records_only"
        candidates = []
        seen: dict[str, str] = {}
        for key, record in records.items():
            title = normalize_text(record.get("title"))
            if len(title) < 20:
                continue
            match = seen.get(title)
            if match and match != key:
                candidates.append(_title_candidate(key, record, match, records[match]))
            else:
                seen[title] = key
        candidates = _keep_decided(candidates, state.get(StateKey.DEDUPLICATION_CANDIDATES) or [])
        from kherad.domain.execution import DUPLICATE_CHECKPOINT, ExecutionPolicy
        if candidates and not ExecutionPolicy.from_state(state).requires_human(DUPLICATE_CHECKPOINT):
            # No reviewer will adjudicate these. Two records with one normalised
            # title and different identifiers are usually two records — an erratum,
            # a preprint, a re-indexing — so the conservative automated reading
            # keeps both, screened separately, and says so on the candidate rather
            # than leaving a checkpoint nobody will answer to block completion.
            for candidate in candidates:
                if candidate.get("resolved"):
                    continue          # decided on an earlier run, by a reviewer or by this rule
                if candidate["method"] == "normalized_title_unidentified":
                    candidate.update({"resolved": "duplicate", "automated": True,
                                      "note": "one copy has no identifier at all and the same title as one that "
                                              "has; kept the identified record"})
                    continue
                candidate.update({"resolved": "distinct", "automated": True,
                                  "note": "kept as distinct records by the automated policy; "
                                          "identical title with different identifiers was not "
                                          "adjudicated by a reviewer"})
        # A title pair resolved as one paper is a duplicate removed, whoever
        # resolved it: counting from the repository alone took a reviewer's
        # merges back out on every later run and never counted this rule's.
        prisma = identification_counts(occurrences, unique, candidates)
        update = {StateKey.DEDUPLICATED: True, "deduplication_method": method, StateKey.PRISMA: prisma,
                  StateKey.DEDUPLICATION_CANDIDATES: candidates}
        return Observation(True, result={"state_update": update, "candidates": len(candidates)},
                           uncertainty=f"{len(candidates)} possible title duplicate(s) need review" if candidates else None,
                           source_references=[f"records://{len(records)}"])
