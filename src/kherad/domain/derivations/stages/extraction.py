"""Data extraction: the fields taken from each report, and where they conflict."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.derivations.records import row_count
from kherad.domain.state.keys import StateKey


def build(context: StageContext) -> dict[str, Any]:
    if context.state.get(StateKey.FULLTEXT_COMPLETE) and not context.extraction_conflicts:
        extraction_status = "completed"
    elif context.state.get(StateKey.FULLTEXT_COMPLETE):
        extraction_status = "completed_with_warnings"
    elif "extraction" in context.pending_stages:
        extraction_status = "awaiting_human"
    elif context.failed_stage == "extraction":
        extraction_status = "blocked" if context.status == "blocked" else "retrying"
    elif context.extraction_conflicts:
        extraction_status = "needs_verification"
    elif context.extraction:
        extraction_status = "active"
    else:
        extraction_status = "pending"
    extract = stage("extraction", "Data extraction", extraction_status, metrics={
        "eligible_reports": len(context.eligible), "extracted": len(context.extraction),
        "with_conflicts": context.extraction_conflicts,
        "fields": sum(len(item.get("fields", [])) for item in context.extraction.values()),
        "rows": sum(row_count(item) for item in context.extraction.values()),
        "reports_with_rows": sum(1 for item in context.extraction.values() if row_count(item)),
    })
    if context.extraction_conflicts:
        extract["warnings"].append(f"{context.extraction_conflicts} extraction(s) have unresolved conflicts or failed numeric validation.")
    # An extraction that returns no fields at all is not a quiet success. It
    # reads as one everywhere else -- the phase completes, the count of
    # extracted reports is right, and the synthesis downstream has nothing to
    # group, reports `n = 0` and calls itself narrative. Nothing said so. The
    # usual cause is a protocol with no `extraction_schema`: the agent was asked
    # for nothing and returned nothing, exactly as instructed.
    if context.extraction and not extract["metrics"]["fields"]:
        schema = (context.state.get(StateKey.REVIEW_CONFIG) or {}).get("extraction_schema") or {}
        # The schema is {"fields": [...]}; counting the wrapper said "the
        # protocol asks for 1" however many fields it named.
        asked = schema.get("fields", []) if isinstance(schema, dict) else list(schema)
        reports = len(context.extraction)
        if not asked:
            extract["warnings"].append(
                f"No fields were extracted from {reports} report(s): the protocol's "
                "extraction schema is empty, so nothing was asked for. Add the fields to extract and re-run "
                "this phase; synthesis over these reports can only be empty until you do.")
        else:
            extract["warnings"].append(
                f"No fields were extracted from {reports} report(s), although the protocol asks for "
                f"{len(asked)}. Check that the full texts were retrieved and that the extraction "
                "model is configured.")
    # The same for the rows. A form whose fields repeat together asks for a row per
    # instance, and a review that gets none from any report still completes.
    form = (context.state.get(StateKey.REVIEW_CONFIG) or {}).get("extraction_schema") or {}
    groups = form.get("groups") if isinstance(form, dict) else None
    if groups and context.extraction and not extract["metrics"]["rows"]:
        extract["warnings"].append(
            f"No rows were extracted from {len(context.extraction)} report(s), although the form has "
            f"{len(groups)} group(s) of fields that repeat ({', '.join(sorted(groups))}). Each report gave "
            "at most one value per field. Check the extraction conflicts on a report for why its rows were not read.")
    return extract
