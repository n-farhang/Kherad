from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.domain.contracts import Action
from kherad.domain.declared_outcomes import asked_groups, sought
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Gate, Phase, StateKey


def human_included(state: dict[str, Any], phase: str) -> list[str]:
    """Record/report IDs whose decision of record in ``phase`` is include.

    The name is historical. The decision of record is a person's where the policy
    says a person decides, and the automated rule's where it does not; this used
    to accept an automated decision unconditionally, which let an unattended
    screen carry records forward in a review whose protocol said a reviewer must.
    """
    return ReviewState(state).included(Phase.by_collection(phase))


@dataclass
class FullTextAgent:
    """Retrieve, assess, and extract the reports a human included at screening.

    ``reports`` may be ``None`` to derive the report list from human screening
    decisions in persisted state (the authoritative source).
    """

    reports: list[str] | None
    criteria: list[str]
    extraction_schema: list[str]
    name: str = "fulltext_review_agent"
    #: Whether a model can be asked for a DOI, title or abstract the rules did
    #: not find in a retrieved paper. Without one the details stay missing.
    read_details: bool = False

    def _reports(self, state: dict[str, Any]) -> list[str]:
        """The reports to take up, the likeliest includes first.

        The screening priority orders them and nothing more: every report is
        still taken up. Every report is retrieved first; a run stopped part-way
        through assessment has then assessed the ones most likely to be in the
        review.
        """
        if self.reports is not None:
            return self.reports
        from kherad.domain.derivations.priority import by_priority
        return by_priority(human_included(state, "screening"), state.get(Phase.SCREENING.collection) or {})

    def _prepare(self, state: dict[str, Any], waiting: list[str], retrievals: dict[str, Any]) -> Action | None:
        """Retrieve, and read the details of, every report before any is assessed.

        Retrieval takes seconds and assessment minutes. Taking each report
        through eligibility and extraction before the next was even retrieved
        meant a reviewer watching the run saw one full text obtained after
        several minutes, and learned which papers were missing -- the ones they
        would need to supply -- only at the end.
        """
        for report_id in waiting:
            retrieval = retrievals.get(report_id)
            if retrieval is None or retrieval.withdrawn:
                return Action("retrieve_full_text", "fulltext_retriever",
                              {"record_key": report_id, "record": (state.get(StateKey.RECORDS) or {}).get(report_id, {})})
            # The paper is prepared before it is assessed: what it says it is,
            # read once, so the assessors and the reviewer both see it.
            if self.read_details and retrieval.get("available") and not retrieval.get("details_reading") \
                    and (retrieval.get("document_details") or {}).get("missing"):
                return Action("read_document_details", "document_details", {"report_id": report_id})
        return None

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
            return None
        document = ReviewState(state)
        eligibility = document.entries(Phase.ELIGIBILITY)
        extraction = document.entries(Phase.EXTRACTION)
        retrievals = document.entries(Phase.RETRIEVAL)
        reports = self._reports(state)
        waiting = [r for r in reports if eligibility.get(r) is None or not eligibility[r].live]
        prepare = self._prepare(state, waiting, retrievals)
        if prepare is not None:
            return prepare
        unassessed = set(waiting)
        for report_id in reports:
            # A reset entry that kept the reviewer's decision is still re-assessed.
            if report_id in unassessed:
                # A failed retrieval is still assessed so the report gets an explicit
                # "not retrieved" entry and a human decision rather than vanishing.
                return Action("assess_fulltext_eligibility", "fulltext_eligibility",
                              {"report_id": report_id, "criteria": self.criteria})
            # The decision of record, not the reviewer's field alone. Reading only
            # human_final_decision here meant an unattended review — whose
            # eligibility decisions are automated by policy — never extracted a
            # single report: the phase "completed" over nothing.
            decision = document.final_decision(report_id, Phase.ELIGIBILITY)
            # A withdrawn extraction — reset, or superseded when the document was
            # re-supplied — is not an extraction: the report is extracted again.
            done = extraction.get(report_id) or {}
            if decision.get("decision") == "include" and (not done or done.get("withdrawn") or done.get("reset")):
                path = (retrievals.get(report_id) or {}).get("artifact_path")
                request = {"report_id": report_id, "artifact_path": path,
                           "document_hash": eligibility[report_id].get("document_hash", ""),
                           "schema": self.extraction_schema}
                # What the synthesis will pool, so the extractor looks past the paper's headline.
                config = state.get(StateKey.REVIEW_CONFIG) or {}
                outcomes = sought(config.get("synthesis_strategy"))
                if outcomes:
                    request["outcomes"] = outcomes
                # What a field means where its name alone does not say.
                form = config.get("extraction_schema")
                definitions = form.get("definitions") if isinstance(form, dict) else None
                # Which fields repeat together, so a paper with several of them gives a row for each.
                groups = form.get("groups") if isinstance(form, dict) else None
                if groups:
                    request["groups"] = {group: kept for group, members in groups.items()
                                         if (kept := [name for name in members if name in self.extraction_schema])}
                if definitions:      # ... of a field, or of what one row of a group is
                    request["definitions"] = {name: text for name, text in definitions.items()
                                              if name in self.extraction_schema or name in request.get("groups", {})}
                # Which fields are picked from a list, and the list.
                choices = form.get("choices") if isinstance(form, dict) else None
                if choices:
                    request["choices"] = {name: list(options) for name, options in choices.items()
                                          if name in self.extraction_schema}
                # A targeted extraction asks the report for each declared analysis group in turn.
                if str((config.get("screening_policy") or {}).get("extraction_form") or "").lower() == "targeted":
                    request["targets"] = asked_groups(config.get("synthesis_strategy"))
                return Action("extract_evidence", "structured_extraction", request)
        # Which reports describe one study is a question about the included set,
        # so it is answered once the set is extracted and before the phase is
        # signed off — the synthesis and the PRISMA study count both stand on it.
        included = human_included(state, Phase.ELIGIBILITY.collection)
        if included and not state.get(StateKey.STUDIES_LINKED):
            return Action("link_studies", "study_linking", {"reports": included})
        return Action(Gate.FULLTEXT_EXTRACTION_COMPLETE, requires_human=True, input={"gate": "extraction_approval"})
