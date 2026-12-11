from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kherad.agents.fulltext.reading import FULL_TEXT_MARKER
from kherad.agents.screening.deliberation import (
    needs_deliberation,
    peer_briefs,
    position_change,
    summarize_deliberation,
)
from kherad.agents.screening.panel import ask_all, describe_failures, failed_evaluators, first_failure
from kherad.domain.consensus import automated_decision, evaluator_model, independence_of, summarize_votes
from kherad.domain.contracts import Action, Observation
from kherad.domain.grounding import EXACT, span_grounding
from kherad.domain.state import updates
from kherad.domain.state.document import NOT_RETRIEVED, ReviewState
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.documents import DocumentTextUnavailable, read_document
from kherad.infrastructure.llm import LLMRefusedError


@dataclass
class Evidence:
    criterion: str
    value: Any
    span: str
    location: str | None = None
    units: str | None = None


@dataclass
class EligibilityDecision:
    report_id: str
    decision: str
    criteria_evaluated: list[str]
    evidence: list[Evidence]
    rationale: str
    uncertainty: str
    exclusion_reason: str | None = None
    document_hash: str | None = None
    agent: str = "fulltext_eligibility_agent"
    model_version: str = "fulltext-v1"
    free_text_reason: str | None = None   #: the evaluator's own wording, kept beside the taxonomy term
    #: ``[{"id", "judgement", "quote", "location"}]`` from an assessor that judges
    #: each criterion; the decision is then derived from these, not asked for.
    criterion_judgements: list[dict[str, Any]] | None = None
    deciding_criterion: str | None = None
    not_established: list[str] | None = None

    def __post_init__(self) -> None:
        if self.decision not in {"include", "exclude", "uncertain"}:
            raise ValueError("decision must be include, exclude, or uncertain")
        if self.decision == "exclude" and not self.exclusion_reason:
            raise ValueError("full-text exclusions require a controlled exclusion reason")


def verify_evidence_spans(document: str, evidence: list[Evidence]) -> dict[str, Any]:
    """Every quoted span must literally occur in the reviewed document."""
    grounding = {item.criterion: span_grounding(item.span, document) for item in evidence}
    missing = [criterion for criterion, how in grounding.items() if how is None]
    reformatted = [criterion for criterion, how in grounding.items() if how is not None and how != EXACT]
    reason = ("evidence span(s) not found in the document: " + ", ".join(missing) if missing
              else "all evidence spans occur in the document" if not reformatted
              else "all evidence spans occur in the document; "
                   + ", ".join(reformatted) + " matched after normalising quotation marks and spacing")
    return {"valid": not missing, "ungrounded_criteria": missing,
            "normalised_criteria": reformatted, "reason": reason}


class FullTextEligibilityTool:
    name = "fulltext_eligibility"

    def __init__(self, evaluator: Any | list, *, model_version: str = "fulltext-v1",
                 human_required: bool = True, deliberate: bool = True) -> None:
        #: Whether disagreeing assessors read each other before the reviewer
        #: sees the report. Same rules as screening: the independent round is
        #: never overwritten, and an evaluator without deliberate() is left alone.
        self.deliberate = deliberate
        #: Whether each eligibility call is the reviewer's. False is a review run
        #: without one: the consensus is written to automated_final_decision, never
        #: to human_final_decision, so nothing downstream and no reader can mistake
        #: a machine's call for a person's. Screening already worked this way; full
        #: text did not, so a review set to run unattended still stopped here.
        self.human_required = human_required
        if isinstance(evaluator, list):
            if len(evaluator) != 3:
                raise ValueError("exactly three AI assessors are required")
            self.evaluators = list(evaluator)
            self.independence = independence_of([evaluator_model(e) for e in evaluator])
        else:
            self.evaluators = [evaluator, evaluator, evaluator]
            self.independence = "replicated_single_evaluator"
        self.model_version = model_version

    @staticmethod
    def _verified(document: str, decision: EligibilityDecision, focus: str) -> dict[str, Any]:
        return _verified_vote(document, decision, focus)

    def _deliberate(self, reading: str, criteria: Any, report_id: str, digest: str,
                    independent: list[dict[str, Any]], document: str) -> dict[str, Any] | None:
        """One round of argument over the paper; ``None`` when the assessors cannot argue.

        A failure here costs the conversation, not the report: an assessor that
        could not answer is recorded as holding its independent position.
        """
        if not all(hasattr(evaluator, "deliberate") for evaluator in self.evaluators):
            return None
        after: list[dict[str, Any]] = []
        errors: list[str] = []
        outcomes = ask_all(self.evaluators, lambda evaluator, position: evaluator.deliberate(
            reading, criteria, report_id, digest, independent[position], peer_briefs(independent, position)))
        for position, (revised, exc) in enumerate(outcomes):
            focus = independent[position].get("focus", "")
            if exc is not None or revised is None:
                errors.append(f"{focus or position}: {type(exc).__name__}: {exc}")
                entry = dict(independent[position])
                entry["position"] = "held"
                entry["deliberation_error"] = f"{type(exc).__name__}: {exc}"
            else:
                # Same rule as the independent round: a quote invented during the
                # argument does not become grounded by being said in an argument.
                entry = _verified_vote(document, revised, focus, criteria if isinstance(criteria, dict) else None)
                entry["position"] = position_change(independent[position], entry)
            after.append(entry)
        summary = summarize_deliberation(independent, after)
        summary["independent"] = self.independence == "independent_evaluators"
        if errors:
            summary["errors"] = errors
        return {"independent_positions": [dict(item) for item in independent],
                "positions": after, "summary": summary}

    def set_aside(self, state: dict[str, Any], action: Action, reason: str) -> Observation:
        """Leave the report to the reviewer, with the reason, when no model the agent can reach assesses it.

        Chosen by the phase agent, or taken when an assessor refuses the report:
        never as a fallback for a model that failed. The entry carries no votes
        and no recommendation -- nothing was judged -- so the report is decided
        by a person, and the review goes on with the others meanwhile.
        """
        report_id = action.input["report_id"]
        retrieval = ReviewState(state).entry(Phase.RETRIEVAL, report_id)
        payload = {"report_id": report_id, "full_text_available": True,
                   "document_hash": retrieval.get("artifact_hash") if retrieval else None,
                   "criteria_snapshot": {"inclusion": state.get("inclusion_criteria", []),
                                         "exclusion": state.get("exclusion_criteria", [])},
                   "agent_decision_a": None, "agent_decision_b": None, "agent_decision_c": None,
                   "automated_consensus": {"recommendation": "no consensus", "agreement": None,
                                           "note": f"not assessed by the agents: {reason}; a reviewer decides"},
                   "evaluator_independence": self.independence, "assessment_set_aside": reason,
                   StateKey.HUMAN_FINAL_DECISION: None}
        existing = ReviewState(state).entry(Phase.ELIGIBILITY, report_id)
        if existing and not existing.withdrawn:
            # As a re-assessment does: the reviewer's decision, made on the paper, stands.
            for field in (StateKey.HUMAN_FINAL_DECISION, "decision_history", "assessment_history"):
                if existing.get(field):
                    payload[field] = existing.get(field)
        from kherad.domain.derivations import stored_prisma_counters
        prisma = stored_prisma_counters({**state, Phase.ELIGIBILITY.collection: {
            **(state.get(Phase.ELIGIBILITY.collection) or {}), report_id: payload}})
        return Observation(True, result={"state_update": updates.combine(
                                             updates.record_entry(Phase.ELIGIBILITY, report_id, payload),
                                             updates.prisma(prisma)),
                                         # A person's checkpoint whatever the policy: with no
                                         # votes there is no automated decision to fall back
                                         # on, and nothing else could ever decide it.
                                         "decision": payload, "needs_human": True, "report_id": report_id},
                           uncertainty=payload["automated_consensus"]["note"])

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        report_id = action.input["report_id"]
        retrieval = ReviewState(state).entry(Phase.RETRIEVAL, report_id)
        path = retrieval.artifact_path if retrieval else None
        document = None; unreadable = None
        identity = (retrieval.get("identity") or {}) if retrieval else {}
        if path and identity.get("status") == "mismatch" and names_another_paper(identity):
            # The file names a different paper: its own DOI, or its own title, is
            # another's. Assessing it judges that other paper and files the verdict
            # under this record -- on one review seven reports were excluded that
            # way. For the review it is a full text not obtained: the reviewer
            # supplies the right copy. A copy that merely does not show the
            # record's DOI or title is still assessed, with the warning.
            unreadable = f"the stored copy is a different paper ({identity.get('reason') or 'identity mismatch'})"
            path = None
        if path and Path(path).is_file():
            try:
                document = read_document(path)   # a PDF is converted to Markdown, never decoded as bytes
            except DocumentTextUnavailable as exc:
                # A file the agents cannot read is, for the review, a full text not
                # obtained: recorded as such with the reason, so the reviewer can
                # supply a readable copy, rather than assessed on noise.
                unreadable = str(exc); path = None
        if not path or not Path(path).is_file():
            # The report is recorded as not retrieved.  It is *not* excluded, and it
            # cannot be: nobody has read it. The entry carries no recommendation; a
            # reviewer records it as not retrieved or supplies a readable copy.
            payload = {"report_id": report_id, "document_hash": None,
                       "full_text_available": False,
                       "criteria_snapshot": {"inclusion": state.get("inclusion_criteria", []),
                                             "exclusion": state.get("exclusion_criteria", [])},
                       "agent_decision_a": None, "agent_decision_b": None, "agent_decision_c": None,
                       "automated_consensus": {"recommendation": "no consensus", "agreement": None,
                                               "note": (unreadable or "full text unavailable") + "; no AI assessment was made"},
                       "unreadable_reason": unreadable,
                       StateKey.HUMAN_FINAL_DECISION: None}
            if not self.human_required:
                # No document and no reviewer. PRISMA's category for this is a report
                # not retrieved -- not one excluded, which would claim a judgment of
                # a paper nobody read -- and recording it as that is more honest than
                # parking it forever on a gate nobody will answer.
                payload[StateKey.AUTOMATED_FINAL_DECISION] = {
                    "decision": NOT_RETRIEVED, "automated": True, "reviewer": None,
                    "source": "retrieval_failure", "standardized_reason": "full_text_unavailable",
                    "resolution_rule": "no full text was obtained, so eligibility could not be assessed",
                    "model_version": self.model_version}
            from kherad.domain.derivations import stored_prisma_counters
            prisma = stored_prisma_counters({**state, Phase.ELIGIBILITY.collection: {**(state.get(Phase.ELIGIBILITY.collection) or {}), report_id: payload}})
            return Observation(True, result={"state_update": updates.combine(
                                                 updates.record_entry(Phase.ELIGIBILITY, report_id, payload),
                                                 updates.prisma(prisma)),
                                             "decision": payload, "needs_human": self.human_required,
                                             "report_id": report_id},
                               uncertainty="full text unavailable")
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        protocol = eligibility_protocol(state, action.input.get("criteria"))
        from kherad.agents.fulltext.reading import for_eligibility
        body, coverage = for_eligibility(document)
        # What the assessors read: the paper, headed by what it says it is. Their
        # quotes are still checked against the paper alone, below.
        reading = prepared_for_review(body, retrieval.get("document_details") if retrieval else None)
        criteria: Any = protocol
        if not all(getattr(evaluator, "accepts_protocol", False) for evaluator in self.evaluators):
            criteria = list(protocol["inclusion"])   # an older evaluator takes the inclusion list
        # All three at once; see agents.screening.panel.
        outcomes = ask_all(self.evaluators, lambda evaluator, _: evaluator(reading, criteria, report_id, digest))
        # One assessor's refusal leaves the report to a person, as at screening:
        # asking again would retry around the classifier, and two votes are not the panel's.
        refused = [str(exc) for _, exc in outcomes if isinstance(exc, LLMRefusedError)]
        if refused:
            return self.set_aside(state, action, "; ".join(dict.fromkeys(refused)))
        failed = first_failure(outcomes)
        if failed is not None:
            # A model the endpoint does not serve fails the same way on every try.
            which = failed_evaluators(outcomes, self.evaluators)
            return Observation(False, result={"failed_evaluators": which},
                               message=f"AI assessor failed: {describe_failures(which)}",
                               retryable=getattr(failed, "retryable", True))
        decisions = [decision for decision, _ in outcomes if decision is not None]
        if len(decisions) != 3:
            return Observation(False, message="three AI assessors are required", retryable=False)
        focuses = [getattr(getattr(item, "settings", None), "persona", "") for item in self.evaluators]
        agent_payloads = [_verified_vote(document, decision, focus, protocol)
                          for decision, focus in zip(decisions, focuses)]
        consensus = summarize_votes([item["decision"] for item in agent_payloads])
        consensus["independent"] = self.independence == "independent_evaluators"
        if not consensus["independent"]:
            consensus["note"] = ("One model made all three assessments (three viewpoints from one model); "
                                 "agreement is not independent evidence.")
        payload = {"report_id": report_id, "full_text_available": True,
                   "criteria_snapshot": {"inclusion": state.get("inclusion_criteria", []),
                                         "exclusion": state.get("exclusion_criteria", [])},
                   # What the assessors were given: the criteria as numbered for
                   # them, and how much of the paper they read.
                   "protocol_presented": protocol, "text_coverage": coverage,
                   "agent_decision_a": agent_payloads[0], "agent_decision_b": agent_payloads[1],
                   "agent_decision_c": agent_payloads[2],
                   "automated_consensus": consensus,
                   "evaluator_independence": self.independence,
                   StateKey.HUMAN_FINAL_DECISION: None, "document_hash": digest,
                   # Whether the paper assessed is the record's: a mismatch is
                   # assessed, and carried here so the decision shows it.
                   "document_identity": (retrieval.get("identity") if retrieval else None)}
        # The assessors disagreed, so let them read each other before the reviewer
        # sees it. The independent round above is written as it stands.
        if self.deliberate and needs_deliberation(consensus):
            deliberation = self._deliberate(reading, criteria, report_id, digest, agent_payloads, document)
            if deliberation is not None:
                payload["deliberation"] = deliberation
                payload["deliberated_consensus"] = deliberation["summary"]
        existing = ReviewState(state).entry(Phase.ELIGIBILITY, report_id)
        if existing and not existing.withdrawn:
            for field in (StateKey.HUMAN_FINAL_DECISION, "decision_history", "assessment_history"):
                if existing.get(field):
                    payload[field] = existing.get(field)
        update: dict[str, Any] = updates.record_entry(Phase.ELIGIBILITY, report_id, payload)
        if not self.human_required:
            payload[StateKey.AUTOMATED_FINAL_DECISION] = automated_decision(consensus, self.model_version, agent_payloads,
                                                                     phase="eligibility",
                                                                     deliberation=payload.get("deliberation"))
            from kherad.domain.derivations import stored_prisma_counters
            update[StateKey.PRISMA] = stored_prisma_counters({**state, Phase.ELIGIBILITY.collection: {**(state.get(Phase.ELIGIBILITY.collection) or {}), report_id: payload}})
        return Observation(True, result={"state_update": update,
                                         "decision": payload, "needs_human": self.human_required},
                           uncertainty=consensus["agreement"], source_references=[path])


class DocumentDetailsTool:
    """Ask a model for the DOI, title or abstract the rules could not find.

    Its own step, so the model's reading is its own provenance event with the
    model version on it. What it answers is kept only where it is found in the
    document's front matter; the identity check is then run again on the
    completed details, since a title found now can show the paper is another.
    """

    name = "document_details"

    def __init__(self, reader: Any | None) -> None:
        self.reader = reader

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        from kherad.agents.fulltext.details import head_of, identity, normalise_doi
        report_id = action.input["report_id"]
        entry = dict((state.get(Phase.RETRIEVAL.collection) or {}).get(report_id) or {})
        details = dict(entry.get("document_details") or {})
        missing = list(details.get("missing") or [])
        path = entry.get("artifact_path")
        model_version = getattr(self.reader, "model_version", "unknown")

        def skipped(reason: str) -> Observation:
            # Recorded, so the planner moves on: an optional reading that failed
            # must not hold the paper back from being assessed.
            reading = {"model_version": model_version, "asked": missing, "skipped": reason}
            return Observation(True, result={"state_update": {Phase.RETRIEVAL.collection: {
                report_id: {**entry, "details_reading": reading}}}, "report_id": report_id, **reading},
                uncertainty=reason)

        if self.reader is None or not missing or not path or not Path(path).is_file():
            return skipped("nothing to read: no reader, no missing detail, or no stored copy")
        data = Path(path).read_bytes()
        text_path = entry.get("text_path")
        text = Path(text_path).read_text(encoding="utf-8", errors="replace") if text_path and Path(text_path).is_file() else ""
        front = head_of(data, text)
        try:
            proposed = self.reader(front, missing)
        except Exception as exc:
            return skipped(f"the model could not be read: {type(exc).__name__}: {exc}"[:300])
        kept, rejected = {}, {}
        for field in missing:
            value = proposed.get(field)
            if not value:
                continue
            if field == "doi":
                value = normalise_doi(value)
            if field == "authors":
                # Each name on its own: one the model supplied is dropped, the
                # printed ones stay.
                names = value if isinstance(value, list) else re.split(r";", str(value))
                value = [n.strip() for n in names if n.strip() and span_grounding(n.strip(), front) is not None] or None
            if value and (field == "authors" or span_grounding(str(value), front) is not None):
                kept[field] = value
            else:
                rejected[field] = "not found in the document's first pages"
        details.update(kept)
        details["found_in"] = {**(details.get("found_in") or {}), **{f: "read by a model, found in the text" for f in kept}}
        details["missing"] = [field for field in missing if field not in kept]
        record = (state.get(StateKey.RECORDS) or {}).get(report_id) or {}
        match = identity(details, record, data, text)
        reading = {"model_version": model_version, "asked": missing, "filled": sorted(kept), "rejected": rejected}
        updated = {**entry, "document_details": details, "identity": match, "details_reading": reading,
                   "verified": bool(entry.get("verified")) and match["status"] != "mismatch"}
        return Observation(True, result={"state_update": {Phase.RETRIEVAL.collection: {report_id: updated}},
                                         "report_id": report_id, **reading},
                           source_references=[path],
                           uncertainty=f"still missing: {', '.join(details['missing'])}" if details["missing"] else None)



def prepared_for_review(document: str, details: dict[str, Any] | None) -> str:
    """The paper as the assessors receive it: its own DOI, title and abstract first.

    Each is what the document prints, read at retrieval; one it does not state
    is said to be missing rather than filled in from the record, so an assessor
    is never told the paper is something it does not say it is.
    """
    if not details:
        return document
    lines = ["Document details, as printed in this document:"]
    for field, label in (("doi", "DOI"), ("title", "Title"), ("authors", "Authors"), ("year", "Year"),
                         ("journal", "Journal"), ("abstract", "Abstract")):
        value = details.get(field)
        value = "; ".join(value) if isinstance(value, list) else value
        lines.append(f"{label}: {value or 'not found in the document'}")
    return "\n".join(lines) + FULL_TEXT_MARKER + document


def _verified_vote(document: str, decision: EligibilityDecision, focus: str,
                   protocol: dict[str, Any] | None = None) -> dict[str, Any]:
    """The vote as recorded: its quotes checked against the paper.

    An assessor that judged each criterion has its decision derived again from
    the judgements whose quotes are in the document (domain.eligibility): an
    unfound quote turns that one judgement into "not reported", so it can
    neither include nor exclude, and the rest of the vote stands.

    An older, holistic vote is voided when it cites nothing that is in the
    document, or when most of what it cites is not there.

    No vote is recorded as "uncertain": full text decides include or exclude,
    and a vote that showed nothing -- criteria the paper did not settle, a
    holistic "uncertain", a voided vote -- cannot exclude, so it is recorded as
    include with the criteria it did not establish. The consensus then keeps
    the report and flags it for a person (``consensus._fulltext_outcome``).
    """
    verification = verify_evidence_spans(document, decision.evidence)
    total = len(decision.evidence); grounded = total - len(verification["ungrounded_criteria"])
    verification["grounded"], verification["total"] = grounded, total
    if decision.criterion_judgements is not None and protocol is not None:
        from kherad.domain.eligibility import aggregate, criterion_ids
        checked = [{**item, "grounded": (span_grounding(item["quote"], document) is not None) if item.get("quote") else None}
                   for item in decision.criterion_judgements]
        outcome = aggregate(checked, protocol)
        decision.criterion_judgements = checked
        decision.deciding_criterion, decision.not_established = outcome["deciding_criterion"], outcome["not_established"]
        if outcome["decision"] == "exclude" and decision.decision != "exclude":
            decision.exclusion_reason = "other"
            decision.free_text_reason = criterion_ids(protocol).get(outcome["deciding_criterion"] or "")
        elif outcome["decision"] != "exclude":
            decision.exclusion_reason = decision.free_text_reason = None
        decision.decision = outcome["decision"]
    elif decision.decision != "uncertain" and (total == 0 or grounded == 0 or grounded * 2 < total):
        decision.decision, decision.uncertainty = "uncertain", (
            "required evidence not found" if total == 0 else "ungrounded evidence")
    if decision.decision == "uncertain":
        from kherad.domain.eligibility import criterion_ids
        inclusion = [key for key in criterion_ids(protocol) if key.startswith("I")] if protocol else []
        decision.decision, decision.exclusion_reason, decision.free_text_reason = "include", None, None
        # Never empty: an empty list would read as a clean include, and this one is not.
        decision.not_established = (decision.not_established or inclusion or list(decision.criteria_evaluated)
                                    or ["eligibility (not shown by this assessment)"])
    payload = decision.__dict__.copy()
    payload["evidence"] = [item.__dict__ for item in decision.evidence]
    payload["verification"] = verification
    payload["focus"] = focus
    return payload


def names_another_paper(identity: dict[str, Any]) -> bool:
    """Whether the identity check found the document naming a different paper.

    Entries written before the check said so carry only the reason.
    """
    return bool(identity.get("names_another_paper")) or str(identity.get("reason") or "").startswith(
        ("the document's DOI is ", "the document's title is "))


def eligibility_protocol(state: dict[str, Any], inclusion: Any = None) -> dict[str, Any]:
    """The question and the criteria the full-text assessors judge, as numbered for them.

    From the protocol's own lists -- both of them. Only the inclusion criteria
    used to reach the assessors, so no full-text vote ever saw an exclusion
    criterion or the review question.
    """
    from kherad.domain.eligibility import structure_criteria
    config = state.get(StateKey.REVIEW_CONFIG) or {}
    included = config.get("inclusion_criteria") or state.get("inclusion_criteria") or list(inclusion or [])
    excluded = config.get("exclusion_criteria") or state.get("exclusion_criteria") or []
    structured = structure_criteria(included, excluded)
    return {"research_question": config.get("research_question") or "", **structured,
            "glossary": list(config.get("glossary") or []),
            "prompt_overrides": dict(config.get("prompt_overrides") or {})}


def conservative_eligibility_evaluator(document: str, criteria: list[str], report_id: str, digest: str) -> EligibilityDecision:
    document = document.split(FULL_TEXT_MARKER, 1)[-1]   # quotes come from the paper, not its header
    lowered = document.lower()
    if "animal-only" in lowered:
        span = re.search(r".{0,40}animal-only.{0,80}", document, re.IGNORECASE)
        evidence = [Evidence("population", span.group(0) if span else "animal-only", span.group(0) if span else "animal-only", "full text")]
        return EligibilityDecision(report_id, "exclude", criteria, evidence, "The report states an animal-only population.", "low", "wrong_population", digest)
    if not document.strip() or "insufficient evidence" in lowered:
        # Not shown eligible, and not shown ineligible: kept, for a person to check.
        return EligibilityDecision(report_id, "include", criteria, [], "Required eligibility information was not located.",
                                   "high", document_hash=digest, not_established=list(criteria))
    span = document[:200]
    return EligibilityDecision(report_id, "include", criteria, [Evidence("eligibility", span, span, "document start")], "Eligibility evidence is present in the full text.", "low", document_hash=digest)
