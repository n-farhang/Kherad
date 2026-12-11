"""Studies and the reports that describe them.

A systematic review counts *studies*; a search returns *references*. One trial
is often published several times — a preprint and the journal article, a primary
paper and a secondary analysis, the same cohort reported at two follow-ups — and
a review that treats each of those as a separate study inflates its headline
number and, if it pools them, invents precision it does not have.

The distinction was half-built here: :func:`~kherad.workflow.derive_prisma_counts`
counts distinct studies through ``report_study_links``, and the synthesis refuses
to pool reports that share a study. Nothing ever wrote a link, so a guard against
the classic meta-analysis error stood permanently unreachable. This module is
what feeds it.

Two properties matter as much as the linking itself. A link is **evidence**, not
a merge: both reports stay in the review, keep their own decisions and their own
provenance, and the link says which study they describe. And it is **reversible**
— a link recorded automatically on a shared registration number can be undone by
a reviewer who knows the two papers report different trials, and the ledger keeps
both statements.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.domain.state.keys import Phase, StateKey
from kherad.domain.study import merged_links, studies_of, study_of, unresolved_candidates  # noqa: F401

#: Trial and review registries whose identifiers uniquely name a study. Two
#: reports carrying the same one are the same study by the registry's own
#: definition, which is the strongest evidence available short of reading them.
REGISTRATION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("clinicaltrials.gov", r"\bNCT\d{8}\b"),
    ("isrctn", r"\bISRCTN\d{8}\b"),
    ("anzctr", r"\bACTRN\d{14}\b"),
    ("chictr", r"\bChiCTR[-\w]{0,12}\d{6,}\b"),
    ("drks", r"\bDRKS\d{8}\b"),
    ("umin", r"\bUMIN\d{9}\b"),
    ("irct", r"\bIRCT\d{11,}N\d+\b"),
    ("pactr", r"\bPACTR\d{12,}\b"),
    ("ctri", r"\bCTRI/\d{4}/\d{2,3}/\d{6}\b"),
    ("euctr", r"\b\d{4}-\d{6}-\d{2}\b"),
    ("prospero", r"\bCRD4\d{10,}\b"),
)

#: How much of a document is scanned for a registration number. They are quoted
#: in the abstract, the methods and the declarations, not scattered throughout.
DOCUMENT_SCAN_CHARS = 400_000

STRONG, WEAK = "registration_identifier", "bibliographic_similarity"






def _text_for(state: dict[str, Any], report_id: str) -> str:
    """Everything known about a report that could carry a registration number."""
    record = (state.get(StateKey.RECORDS) or {}).get(report_id) or {}
    parts = [str(record.get("title") or ""), str(record.get("abstract") or ""),
             " ".join(str(v) for v in (record.get("identifiers") or {}).values())]
    for field in ((state.get(Phase.EXTRACTION.collection) or {}).get(report_id) or {}).get("fields", []) or []:
        parts.append(f"{field.get('value')} {field.get('evidence_span', '')}")
    retrieval = (state.get(Phase.RETRIEVAL.collection) or {}).get(report_id) or {}
    path = retrieval.get("text_path") if not retrieval.get("withdrawn") else None
    if path:
        try:
            from pathlib import Path
            parts.append(Path(path).read_text(encoding="utf-8", errors="replace")[:DOCUMENT_SCAN_CHARS])
        except OSError:
            pass    # the document is gone; the metadata still counts
    return "\n".join(parts)


def registrations_in(text: str) -> set[str]:
    found: set[str] = set()
    for registry, pattern in REGISTRATION_PATTERNS:
        for match in re.findall(pattern, text, flags=re.I):
            found.add(f"{registry}:{match.upper()}")
    return found


def _normalise(value: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(value or "").lower())).strip()


def link_candidates(state: dict[str, Any], report_ids: list[str]) -> list[dict[str, Any]]:
    """Pairs of reports that may describe one study, with the evidence for it.

    Strong evidence is a shared registration number. Weak evidence is
    bibliographic: the same normalised title, or the same first author and year
    with the same sample size. The two are kept apart because they justify
    different actions — one can be acted on without a reviewer, the other cannot.
    """
    registrations: dict[str, set[str]] = {}
    fingerprints: dict[str, tuple[str, str, str]] = {}
    for report_id in report_ids:
        registrations[report_id] = registrations_in(_text_for(state, report_id))
        record = (state.get(StateKey.RECORDS) or {}).get(report_id) or {}
        authors = record.get("authors") or []
        values = {f.get("field"): f.get("value")
                  for f in (((state.get(Phase.EXTRACTION.collection) or {}).get(report_id) or {}).get("fields") or [])}
        fingerprints[report_id] = (
            _normalise(record.get("title")),
            f"{_normalise(authors[0] if authors else '')}|{str(record.get('publication_date') or '')[:4]}",
            _normalise(values.get("sample_size") or values.get("participants") or ""),
        )

    candidates: list[dict[str, Any]] = []
    ordered = sorted(report_ids)
    for index, report_id in enumerate(ordered):
        for other in ordered[index + 1:]:
            shared = registrations[report_id] & registrations[other]
            if shared:
                candidates.append({
                    "report_id": report_id, "matched_report": other, "method": STRONG,
                    "confidence": 0.99, "human_required": False,
                    "evidence": sorted(shared),
                    "reason": f"both reports quote {', '.join(sorted(shared))}", "resolved": False})
                continue
            title, byline, sample = fingerprints[report_id]
            other_title, other_byline, other_sample = fingerprints[other]
            if title and title == other_title:
                reason = "identical normalised title with different identifiers"
            elif byline.strip("|") and byline == other_byline and sample and sample == other_sample:
                reason = f"same first author and year, and the same reported sample ({sample})"
            else:
                continue
            candidates.append({
                "report_id": report_id, "matched_report": other, "method": WEAK,
                "confidence": 0.6, "human_required": True, "evidence": [],
                "reason": reason, "resolved": False})
    return candidates






class StudyLinkingTool:
    """Decide which included reports describe one study, and record why.

    The asymmetry of the two errors sets the policy. Linking two reports that
    are separate studies undercounts the review; failing to link two reports of
    one study lets a meta-analysis count it twice, which fabricates precision
    and is the more damaging of the two. So a registration identifier — the
    registry's own statement that this is one study — is acted on without a
    reviewer, and bibliographic similarity never is: where a person decides at
    extraction it waits for them, and where nobody does the automated policy
    keeps the reports as separate studies and says on the candidate that it did.
    """

    name = "study_linking"

    def __init__(self, model_version: str = "study-linking-v1") -> None:
        self.model_version = model_version

    def execute(self, state: dict[str, Any], action: Any) -> Any:
        from kherad.domain.contracts import Observation
        from kherad.domain.execution import ExecutionPolicy
        reports = list(action.input.get("reports") or [])
        candidates = link_candidates(state, reports)
        human_decides = ExecutionPolicy.from_state(state).requires_human("extraction")
        pairs: list[tuple[str, str]] = []
        for candidate in candidates:
            if candidate["method"] == STRONG:
                candidate.update({"resolved": "same_study", "automated": True,
                                  "note": "linked automatically: a registration identifier names one study"})
                pairs.append((candidate["report_id"], candidate["matched_report"]))
            elif not human_decides:
                candidate.update({"resolved": "distinct", "automated": True,
                                  "note": "kept as separate studies by the automated policy; bibliographic "
                                          "similarity alone was not adjudicated by a reviewer"})
        update: dict[str, Any] = {StateKey.STUDY_LINK_CANDIDATES: candidates, StateKey.STUDIES_LINKED: True}
        links = merged_links(state, pairs)
        if links:
            update[StateKey.REPORT_STUDY_LINKS] = links
        waiting = [c for c in candidates if not c.get("resolved")]
        return Observation(
            True,
            result={"state_update": update, "candidates": len(candidates),
                    "linked": len(pairs), "awaiting_review": len(waiting),
                    "studies": len(studies_of({**state, **update}, reports))},
            confidence=1.0 if not waiting else 0.6,
            uncertainty=(f"{len(waiting)} report pair(s) may describe one study and need a reviewer"
                         if waiting else None),
            source_references=[f"report://{r}" for r in reports[:20]],
        )
