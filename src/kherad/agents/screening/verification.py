from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.agents.screening.models import ScreeningDecision
from kherad.domain.grounding import EXACT, span_grounding


@dataclass
class VerificationResult:
    valid: bool
    reason: str
    requires_human: bool = False


def record_text(record: dict) -> str:
    """What a screener's quotes must come from: the title and the abstract."""
    return " ".join(filter(None, [record.get("title"), record.get("abstract")])).strip()


def ground_judgements(record: dict, decision: ScreeningDecision, protocol: dict[str, Any]) -> ScreeningDecision:
    """Check every per-criterion claim against the record and derive the vote again.

    A judgement whose quote is not in the title or abstract observed nothing:
    it becomes ``unclear`` and can neither include nor exclude, and the rest of
    the vote stands. A core criterion judged ``absent`` is checked the other
    way round, by searching the record for the concept's terms: the absence is
    confirmed only when there is an abstract and none of them is in it, and a
    term found is recorded on the judgement. The decision, the criterion it
    rests on and the quote shown for it are then what the checked judgements
    support, not what the screener said. A holistic decision is returned
    unchanged; :func:`verify_decision` checks its one quote.
    """
    if decision.criterion_judgements is None:
        return decision
    from kherad.domain.eligibility import aggregate_screening, criterion_ids
    text = record_text(record)
    core = protocol.get("core") or {}
    checked = [_checked(item, text, core, bool(str(record.get("abstract") or "").strip()))
               for item in decision.criterion_judgements]
    outcome = aggregate_screening(checked, protocol, protocol.get("deferred") or [], core)
    decision.criterion_judgements = checked
    decision.deciding_criterion = outcome["deciding_criterion"]
    decision.not_established, decision.absent = outcome["not_established"], outcome["absent"]
    decision.absence_exclusion = outcome["unmentioned"]
    wording = criterion_ids(protocol).get(outcome["deciding_criterion"] or "")
    if outcome["unmentioned"]:
        # Named for what it is: the record is not about the review's core
        # concept. The protocol's reason for such records when it gives one.
        decision.exclusion_reason = core[outcome["deciding_criterion"]].get("reason") or "other"
        decision.free_text_reason = f"never mentions: {wording}"
    elif outcome["decision"] == "exclude" and decision.decision != "exclude":
        decision.exclusion_reason, decision.free_text_reason = "other", wording
    elif outcome["decision"] != "exclude":
        decision.exclusion_reason = decision.free_text_reason = None
    decision.decision = outcome["decision"]
    decision.evidence_span = shown_quote(checked, outcome)
    if decision.decision != "exclude" and not decision.evidence_span:
        decision.uncertainty = "insufficient evidence"
    return decision


def _checked(item: dict[str, Any], text: str, core: dict[str, Any], has_abstract: bool) -> dict[str, Any]:
    """One judgement with what the record shows about it: its quote found, or its absence confirmed."""
    from kherad.domain.grounding import terms_present
    checked = {**item, "grounded": (span_grounding(item["quote"], text) is not None) if item.get("quote") else None}
    concept = core.get(str(item.get("id") or "").upper())
    if concept and item.get("judgement") == "absent":
        found = terms_present(concept["terms"], text)
        # A title alone is too little to call a concept missing from the record.
        checked["absence_confirmed"] = has_abstract and not found
        checked["terms_found"] = found
    return checked


def shown_quote(checked: list[dict[str, Any]], outcome: dict[str, Any]) -> str | None:
    """The one quote a vote is summarised by: what it excludes on, else the first found.

    None for an exclusion on a concept the record never mentions: there is no
    passage to show, and any other quote would read as its evidence.
    """
    if outcome.get("unmentioned"):
        return None
    grounded = [item for item in checked if item.get("grounded") and item.get("quote")]
    deciding = next((item for item in grounded if str(item.get("id")).upper() == outcome["deciding_criterion"]), None)
    return str((deciding or (grounded[0] if grounded else {})).get("quote") or "") or None


def verify_decision(record: dict, decision: ScreeningDecision) -> VerificationResult:
    text = record_text(record)
    if decision.evidence_span:
        grounding = span_grounding(decision.evidence_span, text)
        if grounding is None:
            return VerificationResult(False, "evidence span is not present in the original title/abstract", True)
        if grounding != EXACT:
            # Grounded, but say so differently: the reviewer can see the quote was
            # reformatted rather than reproduced, without it being treated as suspect.
            return VerificationResult(
                True, "evidence span is grounded in the immutable record "
                      "(matched after normalising quotation marks, spacing and punctuation)")
    if decision.decision == "exclude" and not decision.evidence_span:
        if decision.absence_exclusion:
            # Nothing to quote: the evidence is what the record lacks, and the
            # tool looked for it (ground_judgements) rather than taking the
            # screener's word.
            return VerificationResult(True, "exclusion rests on a core concept the abstract never mentions; "
                                            "none of its terms were found in the title or abstract")
        return VerificationResult(False, "exclusion has no source evidence", True)
    if decision.criterion_judgements is not None and any(
            item.get("grounded") is False for item in decision.criterion_judgements):
        # The vote stands on what was found; say that some of it was not.
        return VerificationResult(True, "decision rests on the quotes found in the record; "
                                        "one or more quotes were not found and were not counted")
    return VerificationResult(True, "evidence span is grounded in the immutable record")
