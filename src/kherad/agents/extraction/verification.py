from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.domain.grounding import CITES_ANOTHER_STUDY, cites_another_study, is_grounded
from kherad.infrastructure.documents import read_for_extraction


@dataclass
class VerificationResult:
    valid: bool
    issues: list[str]
    requires_human: bool = False


def verify_extraction(document_path: str, fields: list[dict]) -> VerificationResult:
    # The same text extraction read, so a value quoted from a table is checked where it was found.
    text = read_for_extraction(document_path)
    # A field carrying no span at all passed before this and still does: turning
    # silence into a failure is a tightening, not the false-positive repair, and
    # belongs in its own change.
    issues = [field["field"] for field in fields
              if field.get("evidence_span") and not is_grounded(field["evidence_span"], text)]
    return VerificationResult(not issues, issues, bool(issues))



def check_relational_quotes(structured: dict[str, Any], text: str) -> tuple[dict[str, Any], list[str]]:
    """``(verification, conflicts)`` for a relational extraction's quotes.

    Two questions of every quote: is it in the paper, and -- for a result --
    is it this study's. One function for a new extraction and for re-checking a
    stored one, so the two can never answer differently.
    """
    from kherad.agents.extraction.relational import evidence_spans
    spans = evidence_spans(structured)
    ungrounded = [where for where, span in spans if not is_grounded(span, text)]
    cited = [where for where, span in spans if where.startswith("result ") and cites_another_study(span)]
    conflicts = [f"{where}: evidence span not found in document" for where in ungrounded]
    conflicts += [f"{where}: {CITES_ANOTHER_STUDY}" for where in cited]
    verification = {"spans": len(spans), "ungrounded": ungrounded, "valid": not ungrounded}
    if cited:
        verification["cites_other_study"] = cited
    return verification, conflicts


def recheck_entry(entry: dict[str, Any], text: str, layer: str | None = None) -> dict[str, Any] | None:
    """A stored extraction with its quotes checked again under today's rule; ``None`` if nothing changes.

    Only verdicts move. Values, spans and the model's record of its own run are
    left as extracted: this re-reads the evidence, it does not re-extract. A
    flat field that now passes gains ``verification.rechecked``; one that still
    fails is left failing. ``layer`` is the PDF's own text without a vision
    transcription, so a quote found only in the transcription stays marked so.
    """
    import copy
    updated = copy.deepcopy(entry)
    conflicts = [str(c) for c in updated.get("conflicts") or []]
    fixed: list[str] = []
    for field in updated.get("fields") or []:
        check = field.get("verification") or {}
        span = field.get("evidence_span")
        if check.get("valid") is False and span and is_grounded(span, text):
            field["verification"] = {**check, "valid": True, "rechecked": True,
                                     **({"source": "vision"} if layer is not None and not is_grounded(span, layer) else {})}
            fixed.append(f"{field.get('field')}: evidence span not found in document")
    conflicts = [c for c in conflicts if c not in fixed]
    structured = updated.get("structured")
    if isinstance(structured, dict) and structured:
        verification, quote_conflicts = check_relational_quotes(structured, text)
        # A verdict only moves up. The rule only ever grew more able to find a
        # quote, so a quote that passed and now fails means the document was
        # read differently this time -- a vision transcription not loaded, say
        # -- and that is no reason to take a verdict back.
        before = set((structured.get("verification") or {}).get("ungrounded") or [])
        kept = [where for where in verification["ungrounded"] if where in before]
        dropped = set(verification["ungrounded"]) - set(kept)
        verification = {**verification, "ungrounded": kept, "valid": not kept}
        quote_conflicts = [c for c in quote_conflicts if c.split(":", 1)[0] not in dropped]
        prefixes = ("arm ", "outcome ", "result ")
        stale = {c for c in conflicts if c.startswith(prefixes) and
                 (c.endswith(": evidence span not found in document") or c.endswith(f": {CITES_ANOTHER_STUDY}"))}
        conflicts = [c for c in conflicts if c not in stale] + quote_conflicts
        structured["verification"] = {**(structured.get("verification") or {}), **verification}
        if not verification.get("cites_other_study"):
            structured["verification"].pop("cites_other_study", None)
    if "conflicts" in updated or conflicts:
        updated["conflicts"] = conflicts
    return None if updated == entry else updated


def option_of(value: Any, options: list[str]) -> str | None:
    """The option an answer names, as the protocol writes it; None when it names none.

    Case and spacing are presentation: "general population" is "General population".
    Anything further is a different answer, and is refused rather than guessed at.
    """
    wanted = " ".join(str(value).split()).casefold() if isinstance(value, (str, int, float)) else ""
    return next((option for option in options if option.casefold() == wanted), None) if wanted else None


def check_row_quotes(rows: dict[str, list[dict[str, Any]]], text: str) -> list[str]:
    """Mark each value of each row with whether its quote is in the paper; the conflicts for those that are not.

    The same check a flat field's quote gets, so a row is never trusted more than a field.
    A coded value is a choice from the protocol's list, not a quotation: it was checked
    against that list when it was read, and has no quote to look for.
    """
    conflicts = []
    for group, entries in rows.items():
        for number, row in enumerate(entries, start=1):
            for name, cell in row.items():
                if cell.get("coded"):
                    continue
                grounded = is_grounded(cell.get("evidence_span"), text)
                cell["verification"] = {"valid": grounded}
                if not grounded:
                    conflicts.append(f"{group} row {number}, {name}: evidence span not found in document")
    return conflicts
