from __future__ import annotations

from typing import Any, Callable

from kherad.domain.audits import validate_completion
from kherad.domain.contracts import Action, Observation
from kherad.domain.state.keys import Phase, StateKey


def automation_summary(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per (agent, tool, model, prompt) combination that produced evidence."""
    rows: dict[tuple, dict[str, Any]] = {}
    for event in events:
        if not event.get("tool") or event.get("agent") == "human":
            continue
        key = (event.get("agent"), event.get("tool"), event.get("model_version"), event.get("prompt_version"))
        row = rows.setdefault(key, {"agent": key[0], "tool": key[1], "model_version": key[2],
                                    "prompt_version": key[3], "actions": 0, "first": event.get("timestamp"),
                                    "last": event.get("timestamp")})
        row["actions"] += 1
        row["last"] = event.get("timestamp")
    return list(rows.values())


def build_prisma_report(state: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    from kherad.domain.derivations import _live_phase_items, derive_prisma_counts, final_decision, reconcile_prisma

    counts = derive_prisma_counts(state)
    exclusion_reasons: dict[str, int] = {}
    for item in _live_phase_items(state, Phase.ELIGIBILITY.collection):
        human = final_decision(item, state)
        if human.get("decision") == "exclude":
            reason = human.get("standardized_reason") or "unspecified"
            exclusion_reasons[reason] = exclusion_reasons.get(reason, 0) + 1
    from kherad.domain.derivations import automated_approvals

    automation = automation_summary(events)
    # PRISMA 2020 asks reviewers to report what automation did. A checkpoint a
    # runner resolved is automation acting in the reviewer's place, so it belongs
    # in the disclosure rather than only in the ledger.
    auto_approvals = automated_approvals(state)
    from kherad.domain.recall import validate_recall

    recall = validate_recall(state)
    search = {
        "sources": state.get(StateKey.SEARCHED_SOURCES, []),
        "dates": state.get("search_dates"),
        "history": state.get(StateKey.SEARCH_HISTORY, []),
        "last_query": state.get("last_query"),
        "sufficiency_basis": state.get("search_sufficiency_basis"),
        "truncated": bool(state.get("search_truncated")),
    }
    missing_fields = []
    if not search["sources"] or not (search["history"] or search["last_query"]):
        missing_fields.append("search dates/queries")
    if not automation:
        missing_fields.append("automation model and prompt versions")
    if counts["reports_excluded"] and not exclusion_reasons:
        missing_fields.append("reports excluded reasons")
    if any(row.get("model_version") is None for row in automation):
        missing_fields.append("model version for at least one automated step")
    if counts["reports_included"] and not (state.get(StateKey.REPORT_STUDY_LINKS) or {}):
        missing_fields.append(
            f"report-to-study grouping: {counts['reports_included']} included report(s) are each counted as one "
            "study; record links if any study is described by more than one report")
    if not recall["measured"]:
        # Reporting nothing is the honest option: the alternative is a recall
        # figure computed over an empty reference set, which reads as perfect.
        missing_fields.append(
            "recall validation: no known-relevant records were declared, so this review cannot "
            "state what its search and screening missed")
    elif recall["misses"]:
        missing_fields.append(
            f"recall validation: {len(recall['misses'])} of {recall['seeds']} known-relevant record(s) "
            "did not reach the included set; report them and why")
    from kherad.domain.run_environment import disclosure_gaps, environments_used

    environments = environments_used(events)
    missing_fields.extend(disclosure_gaps(events))
    if auto_approvals:
        missing_fields.append(
            f"{len(auto_approvals)} approval point(s) were resolved by the automatic run rather than a "
            "reviewer; report this as automation in the methods")
    # A review screened without a person is a different scientific object, and the
    # count of included studies means something different in it. Say so where the
    # numbers are, not only in the ledger.
    automated_screen = [item for item in _live_phase_items(state, Phase.SCREENING.collection)
                        if not item.get(StateKey.HUMAN_FINAL_DECISION) and item.get(StateKey.AUTOMATED_FINAL_DECISION)]
    if automated_screen:
        missing_fields.append(
            f"{len(automated_screen)} record(s) were screened to a decision by the automated consensus with no "
            "reviewer; this review reports an unvalidated automated screen and the included set has not been "
            "confirmed by a person")
    # A decision made on a title alone rests on thinner evidence than one made
    # on an abstract. PRISMA asks for the screening process to be described,
    # and this is part of it.
    title_only = [item for item in _live_phase_items(state, Phase.SCREENING.collection) if item.get("title_only")]
    if title_only:
        missing_fields.append(
            f"{len(title_only)} record(s) had no abstract and were assessed on the title alone; "
            "say so in the methods")
    report = {
        "counts": counts,
        # Counters only: the list of records identified by other methods is an input
        # to the counts, and in a large review a list the size of the review.
        "stored_counts": {k: v for k, v in (state.get(StateKey.PRISMA, {}) or {}).items() if k != "other_method_records"},
        "title_only_screened": len(title_only),
        "search": search,
        "automation": automation,
        # The code and model settings each stretch of the review ran under.
        "environments": environments,
        "human_decisions": {
            "screening": sum(1 for i in _live_phase_items(state, Phase.SCREENING.collection) if i.get(StateKey.HUMAN_FINAL_DECISION)),
            "eligibility": sum(1 for i in _live_phase_items(state, Phase.ELIGIBILITY.collection) if i.get(StateKey.HUMAN_FINAL_DECISION)),
        },
        "full_text_exclusion_reasons": exclusion_reasons,
        "automated_approvals": auto_approvals,
        "recall_validation": recall,
        "synthesis": state.get("synthesis"),
        "evidence_tables": build_evidence_table(state),
        "missing_fields": missing_fields,
        "reconciliation_errors": reconcile_prisma(state),
    }
    if report["reconciliation_errors"]:
        raise ValueError("PRISMA accounting is inconsistent: " + "; ".join(report["reconciliation_errors"]))
    return report


def build_evidence_table(state: dict[str, Any]) -> list[dict[str, Any]]:
    extraction = (state.get(Phase.EXTRACTION.collection) or {}) or {}
    rows = []
    for report_id, item in extraction.items():
        rows.append({"report_id": report_id, "fields": item.get("fields", []), "risk_of_bias": (state.get(Phase.RISK_OF_BIAS.collection) or {}).get(report_id), "synthesis_group": next((group["group_id"] for group in (state.get("synthesis_groups") or []) if report_id in group.get("report_ids", [])), None)})
    return rows


def structured_narrative(state: dict[str, Any]) -> dict[str, Any]:
    synthesis = state.get("synthesis", {})
    return {"claims": [{"claim": f"{synthesis.get('method', 'narrative')} synthesis included {synthesis.get('result', {}).get('n', synthesis.get('result', {}).get('n_studies', 0))} evidence units.", "supporting_reports": synthesis.get("result", {}).get("source_reports", [])}], "human_approval_required": True}




class ReportingTool:
    name = "prisma_reporting"

    def __init__(self, events_provider: Callable[[], list[dict[str, Any]]] | None = None) -> None:
        self.events_provider = events_provider

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        completion = validate_completion(state, require_status=False, require_report=False)
        if completion.unresolved:
            return Observation(False, message="reporting prerequisites unresolved: " + "; ".join(completion.unresolved), retryable=False)
        events = action.input.get("events") or (self.events_provider() if self.events_provider else [])
        try:
            report = build_prisma_report(state, events)
        except ValueError as exc:
            return Observation(False, message=str(exc), retryable=False)
        return Observation(True, result={"state_update": {StateKey.PRISMA_REPORT: report}, "report": report}, source_references=["provenance_events"])
