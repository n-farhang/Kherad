"""Full-text retrieval: which reports were obtained, and which were not."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage


def build(context: StageContext) -> dict[str, Any]:
    if context.included_for_fulltext:
        if context.awaiting_read:
            # A full text the reviewer supplied and nothing has read is work
            # outstanding, whatever the other reports' state.
            retrieval_status = "active"
        elif len(context.retrieval) >= len(context.included_for_fulltext):
            retrieval_status = "completed_with_warnings" if context.missing else "completed"
        elif context.failed_stage == "retrieval":
            retrieval_status = "blocked" if context.status == "blocked" else "retrying"
        elif context.retrieval:
            retrieval_status = "active"
        else:
            retrieval_status = "pending"
    else:
        retrieval_status = "pending"
    # Obtained but not confirmed to be this record's paper: the eligibility agents
    # will read it and a reviewer will decide on it either way, so it is worth a
    # warning rather than silence. A copy whose own DOI or title names another
    # paper is worse than one that could not be checked, and is said separately.
    held = [item for item in context.retrieval.values() if item.get("available") and not item.get("withdrawn")]
    mismatched = sum(1 for item in held if (item.get("identity") or {}).get("status") == "mismatch")
    unverified = sum(1 for item in held if not item.get("verified")) - mismatched
    no_details = sum(1 for item in held if (item.get("document_details") or {}).get("missing"))
    retrieve = stage("retrieval", "Full-text retrieval", retrieval_status, metrics={
        "required": len(context.included_for_fulltext), "attempted": len(context.retrieval),
        "awaiting_read": len(context.awaiting_read), "awaiting_screening": len(context.awaiting_screening),
        "obtained": context.obtained, "missing": context.missing, "unverified": unverified,
        "mismatched": mismatched, "details_missing": no_details,
    })
    if context.missing:
        retrieve["warnings"].append(f"{context.missing} full text(s) could not be obtained; these reports are counted as not retrieved in PRISMA.")
    # What the reviewer uploaded and nothing has read yet. The workspace does not
    # run the agents by itself, so say which control reads it.
    if context.awaiting_read:
        retrieve["warnings"].append(
            f"{len(context.awaiting_read)} full text(s) you supplied have not been read yet; "
            "run Full-text retrieval to read, assess and extract them.")
    if context.awaiting_screening:
        retrieve["warnings"].append(
            f"{len(context.awaiting_screening)} record(s) added from full texts you uploaded wait for "
            "title/abstract screening; run Deduplication and Title/abstract screening, then Full-text retrieval.")
    if mismatched:
        retrieve["warnings"].append(
            f"{mismatched} full text(s) print a DOI or title that is not their record's. They are assessed "
            "anyway; check each one is the paper the record describes before deciding on it.")
    if no_details:
        retrieve["warnings"].append(
            f"{no_details} full text(s) do not state their DOI, title or abstract where they could be read; "
            "the assessors are told which is missing.")
    if unverified:
        retrieve["warnings"].append(
            f"{unverified} full text(s) could not be confirmed to be the record they are filed under; "
            "check the document before deciding eligibility on it.")
    return retrieve
