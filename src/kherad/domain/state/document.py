"""A read-only view over the state document.

``state_json`` is one untyped dictionary that twenty modules read. That is
what makes it the package's largest source of coupling: to know whether a
record was included you have to know which collection holds it, that a
person's decision lives in one field and an agent's in another, that an
entry may be withdrawn or reset, and that an agent's decision only counts
where the policy says the phase is automated. Every reader that knows all of
that is a reader that can get one part of it wrong.

:class:`ReviewState` answers those questions once. It wraps the dictionary
rather than replacing it -- the persisted format is frozen, and every
accessor here reads exactly the keys that are already on disk.

Read-only on purpose. Writes stay where they are, in the tools that emit a
``state_update`` and in ``merge_state_update``; a wrapper that could write
would invite the read-modify-write this store deliberately holds a lock
across.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from kherad.domain.state.keys import Phase, StateKey
from kherad.domain.state.policy import ExecutionPolicy


@dataclass(frozen=True)
class RecordEntry:
    """One record's entry in one phase collection.

    Fields are properties over ``raw`` rather than copies of it, so an entry
    cannot drift from the payload it describes, and anything not modelled
    here is still reachable with :meth:`get`.
    """

    record_id: str
    phase: Phase
    raw: Mapping[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def withdrawn(self) -> bool:
        """Superseded by a later decision; excluded from counts and gates."""
        return bool(self.raw.get("withdrawn"))

    @property
    def reset(self) -> bool:
        """Cleared by a phase reset, and waiting to be assessed again."""
        return bool(self.raw.get("reset"))

    @property
    def live(self) -> bool:
        return not self.withdrawn and not self.reset

    @property
    def human_final_decision(self) -> dict[str, Any]:
        return self.raw.get(StateKey.HUMAN_FINAL_DECISION) or {}

    @property
    def automated_final_decision(self) -> dict[str, Any]:
        return self.raw.get(StateKey.AUTOMATED_FINAL_DECISION) or {}


@dataclass(frozen=True)
class ScreeningEntry(RecordEntry):
    @property
    def agents(self) -> list[dict[str, Any]]:
        return list(self.raw.get("agents") or [])

    @property
    def consensus(self) -> dict[str, Any]:
        return self.raw.get("consensus") or {}


@dataclass(frozen=True)
class EligibilityEntry(RecordEntry):
    @property
    def report_id(self) -> str | None:
        return self.raw.get("report_id")

    @property
    def document_hash(self) -> str | None:
        return self.raw.get("document_hash")


@dataclass(frozen=True)
class RetrievalEntry(RecordEntry):
    @property
    def available(self) -> bool:
        return bool(self.raw.get("available"))

    @property
    def artifact_path(self) -> str | None:
        return self.raw.get("artifact_path")

    @property
    def text_path(self) -> str | None:
        return self.raw.get("text_path")

    @property
    def failure_reason(self) -> str | None:
        return self.raw.get("failure_reason")


@dataclass(frozen=True)
class ExtractionEntry(RecordEntry):
    @property
    def fields(self) -> list[dict[str, Any]]:
        return list(self.raw.get("fields") or [])

    @property
    def conflicts(self) -> list[dict[str, Any]]:
        return list(self.raw.get("conflicts") or [])


def assessments_by_framework(raw: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each instrument's assessment of one report, by instrument name, in the order assessed.

    A report is assessed under every instrument the protocol selected that fits
    its design, each kept whole under ``assessments``; the entry's own fields
    repeat the first of them, so a reader that knows one instrument still reads
    one. An entry written before that holds only its own fields, and is read as
    the one assessment it is.
    """
    assessments = raw.get("assessments")
    if isinstance(assessments, Mapping) and assessments:
        return {str(name): dict(value) for name, value in assessments.items() if isinstance(value, Mapping)}
    name = raw.get("framework")
    return {str(name): dict(raw)} if name else {}


@dataclass(frozen=True)
class RiskOfBiasEntry(RecordEntry):
    @property
    def items(self) -> list[dict[str, Any]]:
        return list(self.raw.get("items") or [])

    @property
    def final_adjudication(self) -> dict[str, Any]:
        return self.raw.get("final_adjudication") or {}

    @property
    def by_framework(self) -> dict[str, dict[str, Any]]:
        """Each instrument's assessment of this report (see :func:`assessments_by_framework`)."""
        return assessments_by_framework(self.raw)

    @property
    def not_applicable(self) -> list[str]:
        """Instruments the protocol selected that do not fit this report's design."""
        return [str(name) for name in self.raw.get("not_applicable") or []]


#: The fallback in :meth:`ReviewState._decision_phase`. Spelled out rather
#: than read off Phase.ELIGIBILITY.checkpoint, which is typed as optional;
#: test_review_state asserts the two are the same string.
DEFAULT_DECISION_PHASE = "eligibility"

ENTRY_TYPES: dict[Phase, type[RecordEntry]] = {
    Phase.SCREENING: ScreeningEntry,
    Phase.ELIGIBILITY: EligibilityEntry,
    Phase.RETRIEVAL: RetrievalEntry,
    Phase.EXTRACTION: ExtractionEntry,
    Phase.RISK_OF_BIAS: RiskOfBiasEntry,
}


@dataclass(frozen=True)
class Flags:
    """The review's boolean progress, gathered rather than scattered."""

    criteria_approved: bool
    search_approved: bool
    search_sufficient: bool
    deduplicated: bool
    screening_complete: bool
    fulltext_complete: bool
    studies_linked: bool
    risk_bias_complete: bool
    synthesis_approved: bool
    report_approved: bool
    final_approval: bool
    evidence_base_changed: bool


#: The outcome of a report whose full text was never obtained. Not an eligibility
#: decision: PRISMA counts it as a report not retrieved, never as one excluded.
NOT_RETRIEVED = "not_retrieved"


def not_retrieved(item: Mapping[str, Any], made: dict[str, Any]) -> dict[str, Any]:
    """``made``, unless it judges a report nobody could read, which it then cannot.

    An eligibility entry recorded without a full text used to carry "exclude:
    full text unavailable", from the automated path and from reviewers offered
    it, and every reading but the PRISMA count took that for an exclusion. Read
    here, once, so an entry stored either way reads the same, and the ledger
    keeps what was actually written, under ``recorded_as``.
    """
    if not made or item.get("full_text_available") is not False or made.get("decision") == NOT_RETRIEVED:
        return made
    return {**made, "decision": NOT_RETRIEVED, "standardized_reason": "full_text_unavailable",
            "recorded_as": made.get("decision")}


@dataclass(frozen=True)
class ReviewState:
    """Everything a reader needs to ask of ``state_json``, asked once."""

    raw: Mapping[str, Any]

    # ------------------------------------------------------------- entries

    def entries(self, phase: Phase) -> dict[str, RecordEntry]:
        """Every entry in a phase's collection, including withdrawn ones."""
        if not phase.collection:
            return {}
        entry_type = ENTRY_TYPES[phase]
        return {key: entry_type(key, phase, value)
                for key, value in sorted((self.raw.get(phase.collection) or {}).items())}

    def entry(self, phase: Phase, record_id: str) -> RecordEntry | None:
        """The entry, or ``None`` when the record has none in this phase.

        An entry that exists and is empty is still an entry: a record queued
        for screening and not yet assessed has ``{}`` there, and it is not the
        same as a record the phase has never seen.
        """
        collection = (self.raw.get(phase.collection) or {}) if phase.collection else {}
        if record_id not in collection:
            return None
        return ENTRY_TYPES[phase](record_id, phase, collection[record_id])

    def screening_entry(self, record_id: str) -> ScreeningEntry | None:
        entry = self.entry(Phase.SCREENING, record_id)
        return entry if isinstance(entry, ScreeningEntry) else None

    def live_entries(self, phase: Phase) -> dict[str, RecordEntry]:
        """Entries that still stand: not withdrawn, not waiting to be redone."""
        return {key: entry for key, entry in self.entries(phase).items() if entry.live}

    # ----------------------------------------------------------- decisions

    def decision_for(self, item: Mapping[str, Any], phase: str | None = None) -> dict[str, Any]:
        """The decision that counts for one entry, given the entry itself.

        A person's decision always wins. An agent's counts only where the
        policy makes that phase automated -- and it lives in its own field so
        no reading of the state can mistake it for a person's.

        Takes the entry rather than its id because several callers hold an
        entry they have just built and have not written yet.
        """
        human: dict[str, Any] = item.get(StateKey.HUMAN_FINAL_DECISION) or {}
        if phase is None:
            phase = self._decision_phase(Phase.ELIGIBILITY if "report_id" in item else Phase.SCREENING)
        made: dict[str, Any] = human
        if not made and ExecutionPolicy.from_state(dict(self.raw)).decides_records(phase) == "automated":
            made = item.get(StateKey.AUTOMATED_FINAL_DECISION) or {}
        return not_retrieved(item, made)

    def _decision_phase(self, phase: Phase) -> str:
        """What ``ExecutionPolicy.decides_records`` is asked about a phase.

        It distinguishes only screening from everything else, so a phase with
        no checkpoint of its own -- retrieval -- is answered as eligibility
        is, which is what the code this replaces did.
        """
        return phase.checkpoint or DEFAULT_DECISION_PHASE

    def final_decision(self, record_id: str, phase: Phase) -> dict[str, Any]:
        """The decision of record for one record in one phase, or ``{}``."""
        entry = self.entry(phase, record_id)
        return self.decision_for(entry.raw, self._decision_phase(phase)) if entry else {}

    def included(self, phase: Phase) -> list[str]:
        """Record ids whose decision of record is include, in stable order."""
        return [key for key, entry in self.entries(phase).items()
                if not entry.withdrawn
                and self.decision_for(entry.raw, self._decision_phase(phase)).get("decision") == "include"]

    # ----------------------------------------------------- review-level bits

    def records(self) -> dict[str, dict[str, Any]]:
        """The deduplicated corpus every phase after search works from.

        Not a phase collection: these are the bibliographic records
        themselves, and the search repository holds its own count of them
        under the same word. This is the state document's copy, which is the
        one screening and deduplication read.
        """
        return dict(self.raw.get(StateKey.RECORDS) or {})

    def screening_candidates(self) -> list[str]:
        """The records title/abstract screening has to decide, in stable order.

        Every record but a confirmed duplicate: the kept copy carries the paper,
        and the dropped copy's entries are withdrawn when it is confirmed. The
        planner screens exactly these and the phase table counts exactly these;
        the table used to count every record, so a review with confirmed
        duplicates showed them as pending screening forever and never let the
        later phases start, while the planner had long finished.
        """
        duplicates = {c.get("record_key") for c in (self.raw.get(StateKey.DEDUPLICATION_CANDIDATES) or [])
                      if c.get("resolved") == "duplicate"}
        return [key for key in sorted(self.raw.get(StateKey.RECORDS) or {}) if key not in duplicates]

    def open_checkpoint(self) -> dict[str, Any] | None:
        """The checkpoint a person is being asked to resolve, if there is one.

        The queue is appended to and the newest matching entry is the live
        one, which is why this reads it backwards.
        """
        gate = self.raw.get(StateKey.PENDING_GATE)
        if not gate:
            return None
        return next((entry for entry in reversed(self.raw.get(StateKey.HUMAN_REVIEW_QUEUE) or [])
                     if entry.get("status") == "open" and entry.get("gate") == gate), None)

    def execution_control(self) -> dict[str, Any]:
        """A pause or stop asked for by a person, which the run loop obeys."""
        return self.raw.get(StateKey.EXECUTION_CONTROL) or {}

    def report_study_links(self) -> dict[str, Any]:
        """Which reports are the same study. A report with no link is its own."""
        return self.raw.get(StateKey.REPORT_STUDY_LINKS) or {}

    @property
    def flags(self) -> Flags:
        return Flags(
            criteria_approved=bool(self.raw.get(StateKey.CRITERIA_APPROVED)),
            search_approved=bool(self.raw.get(StateKey.SEARCH_APPROVED)),
            search_sufficient=bool(self.raw.get(StateKey.SEARCH_SUFFICIENT)),
            deduplicated=bool(self.raw.get(StateKey.DEDUPLICATED)),
            screening_complete=bool(self.raw.get(StateKey.SCREENING_COMPLETE)),
            fulltext_complete=bool(self.raw.get(StateKey.FULLTEXT_COMPLETE)),
            studies_linked=bool(self.raw.get(StateKey.STUDIES_LINKED)),
            risk_bias_complete=bool(self.raw.get(StateKey.RISK_BIAS_COMPLETE)),
            synthesis_approved=bool(self.raw.get(StateKey.SYNTHESIS_APPROVED)),
            report_approved=bool(self.raw.get(StateKey.REPORT_APPROVED)),
            final_approval=bool(self.raw.get(StateKey.FINAL_APPROVAL)),
            evidence_base_changed=bool(self.raw.get(StateKey.EVIDENCE_BASE_CHANGED)),
        )
