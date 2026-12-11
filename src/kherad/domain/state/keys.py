"""The names the state document is keyed by, and the phases behind them.

Phase 2 of the refactor replaces 930 bare string literals with the constants
here. Nothing in this module changes a persisted value: every string is
exactly what is already written in ``state_json`` on disk, and the golden
fixtures are what proves it stays that way.

Why a :class:`Phase` enum whose value is a concept rather than a string, and
not one constant per word: the same phase is spelled differently depending on
who is asking.

    Phase.ELIGIBILITY.collection   "fulltext_eligibility"   in state_json
    Phase.ELIGIBILITY.stage        "eligibility"            in derive_workflow
    Phase.ELIGIBILITY.rows         ("ai_eligibility", "human_eligibility")
    Phase.ELIGIBILITY.checkpoint   "eligibility"            in a protocol file

The four spellings are data on one object here instead of four literals in
twenty files. ``execution.PHASES`` and ``execution._ALIASES`` hold the same
mapping today, spread across two tables; ``tests/domain/test_state_keys.py`` asserts
that this module and those tables agree, so neither can drift from the other.

The UI holds copies of these strings
-----------------------------------

``app.js`` is 2,242 lines of plain JavaScript with no build step and no
import of anything here, and it switches on **stage** keys:

    "eligibility"  x17     "screening"     x16     "extraction"  x7
    "synthesis"    x6      "retrieval"     x6      "risk_of_bias" x5
    "reporting"    x4      "risk_bias"     x1  (the phase controls)

plus "records" once. They are copies, with no compile-time link to this
module, so changing a stage key means changing ``app.js`` in the same commit.
The HTTP snapshots in ``tests/golden/http/`` are what catch it if you do not:
every GET route's whole body is recorded, so a renamed key shows up as a diff.

**The contract for those copies is the phase 9 response DTOs, not a JSON
route.** It would be easy to serve this module's strings to the browser and
call that the single source of truth; it would also be wrong. The UI does not
need the state document's vocabulary -- it needs to know the shape of the
answers it is given, which is what a typed response object states and what a
route dumping constants cannot. Until those DTOs exist, the snapshots are the
contract.

Guarded
-------

``tests/architecture/test_state_key_literals.py`` records, per file, every literal of these
keys that survives -- 228 of them, each one the same word in one of the other
roles -- and fails when a file gains one. Without that, the constants are a
convention, and a convention decays one hurried edit at a time.
"""
from __future__ import annotations

from enum import Enum, StrEnum


class Phase(Enum):
    """A phase of the review, and the four names it answers to.

    The member is the identity. ``value`` is the stage key only because an
    enum needs a value and the stage key is the one spelling that is unique
    per phase; read it through :attr:`stage`, never as ``Phase.X.value``.
    """

    #: (stage, rows, collection, checkpoint, label)
    PLANNING = ("planning", ("criteria",), None, "criteria", "Protocol & criteria")
    SEARCH = ("search", ("search",), None, "search", "Search")
    DEDUPLICATION = ("deduplication", ("deduplication",), None, None, "Deduplication")
    SCREENING = ("screening", ("ai_screening", "human_screening"), "screening", "screening",
                 "Title/abstract screening")
    RETRIEVAL = ("retrieval", ("retrieval",), "retrieval", None, "Full-text retrieval")
    ELIGIBILITY = ("eligibility", ("ai_eligibility", "human_eligibility"), "fulltext_eligibility",
                   "eligibility", "Full-text eligibility")
    EXTRACTION = ("extraction", ("extraction",), "extraction", "extraction", "Data extraction")
    RISK_OF_BIAS = ("risk_of_bias", ("risk_bias",), "risk_of_bias", "risk_bias", "Risk of bias")
    SYNTHESIS = ("synthesis", ("synthesis",), None, "synthesis", "Synthesis")
    REPORTING = ("reporting", ("prisma",), None, "reporting", "PRISMA report")
    COMPLETION = ("completion", ("completion",), None, "final", "Final approval")

    def __init__(self, stage: str, rows: tuple[str, ...], collection: str | None,
                 checkpoint: str | None, label: str) -> None:
        self.stage = stage
        #: ``phase_table`` rows. Screening and eligibility have two: the
        #: control panel drives the agent's pass and the reviewer's separately.
        self.rows = rows
        #: The state key this phase's per-record decisions live under, for the
        #: five phases that have one. A phase with no per-record collection --
        #: planning, search, deduplication, synthesis, reporting, completion --
        #: has ``None``; what it writes is a flat key in :class:`StateKey`.
        self.collection = collection
        #: The gate name in a protocol file, where the phase has a gate.
        self.checkpoint = checkpoint
        self.label = label

    def __str__(self) -> str:
        return self.stage

    @classmethod
    def by_collection(cls, collection: str) -> "Phase":
        """The phase whose per-record decisions live under ``collection``."""
        for phase in cls:
            if phase.collection == collection:
                return phase
        raise KeyError(f"no phase keeps its records under {collection!r}")


#: Phases whose decisions are per record. These five are the group phase 2.2
#: migrates together: no other role spells any of them the same way and means
#: something else, which is what makes a mechanical sweep safe for them.
RECORD_COLLECTIONS: tuple[Phase, ...] = (
    Phase.SCREENING, Phase.ELIGIBILITY, Phase.RETRIEVAL, Phase.EXTRACTION, Phase.RISK_OF_BIAS,
)

#: The phases a reviewer decides record by record, include or exclude.
DECISION_PHASES: tuple[Phase, ...] = (Phase.SCREENING, Phase.ELIGIBILITY)


def decision_phase(name: str) -> Phase:
    """The decision phase a queue, a vote or a revision names by its stage key.

    Refuses any other name. Each call site used to read every name that was
    not "screening" as eligibility, so a mistyped phase listed and decided
    full-text records instead of failing.
    """
    for phase in DECISION_PHASES:
        if phase.stage == name:
            return phase
    raise ValueError("phase must be screening or eligibility")

#: What a name in a protocol file may say and still be understood. Kept
#: verbatim from ``execution._ALIASES`` so a protocol written against the old
#: gate vocabulary keeps meaning what it meant.
CHECKPOINT_ALIASES: dict[str, str] = {
    "protocol": "criteria", "approve_criteria": "criteria",
    "search_complete": "search",
    "title_abstract": "screening", "screening_complete": "screening_approval",
    "screening_approval": "screening_approval",
    "fulltext": "eligibility", "full_text": "eligibility", "fulltext_eligibility": "eligibility",
    "fulltext_extraction_complete": "extraction",
    "risk_of_bias": "risk_bias", "risk_of_bias_complete": "risk_bias", "rob": "risk_bias",
    "synthesis_complete": "synthesis",
    "report": "reporting", "report_complete": "reporting", "prisma": "reporting",
    "complete_review": "final", "completion": "final", "final_approval": "final",
}


class Gate(StrEnum):
    """A human checkpoint, named as it is raised, queued and recorded.

    The member is the string already stored as ``pending_gate``, as a review
    queue item's ``gate`` and as the action of the gate's events, so a review
    on disk reads the same. Two neighbours share some of these words and are
    not gates: :data:`CHECKPOINT_ALIASES`, what a protocol file may write and
    keeps meaning what it wrote; and ``StateKey.SCREENING_COMPLETE``, the flag
    that approving :attr:`SCREENING_COMPLETE` sets.

    Not ``input["gate"]`` either (``"search_approval"``, ...), a label a tool
    puts in a gate's input that nothing branches on.
    """

    APPROVE_CRITERIA = "approve_criteria"
    SEARCH_COMPLETE = "search_complete"
    SEARCH_SUFFICIENCY_ESCALATION = "search_sufficiency_escalation"
    APPROVE_SEARCH_REVISION = "approve_search_revision"
    #: One record's include / exclude call, at screening or at full text; its
    #: input's ``target`` says which collection.
    EVIDENCE_HUMAN_REVIEW = "evidence_human_review"
    SCREENING_COMPLETE = "screening_complete"
    FULLTEXT_EXTRACTION_COMPLETE = "fulltext_extraction_complete"
    SELECT_RISK_FRAMEWORK = "select_risk_framework"
    RISK_BIAS_HUMAN_REVIEW = "risk_bias_human_review"
    RISK_OF_BIAS_COMPLETE = "risk_of_bias_complete"
    SYNTHESIS_COMPLETE = "synthesis_complete"
    REPORT_COMPLETE = "report_complete"
    COMPLETE_REVIEW = "complete_review"
    PLANNER_ESCALATION = "planner_escalation"


#: Gates raised once for each record or report, not once for a phase.
RECORD_GATES: frozenset[Gate] = frozenset({
    Gate.EVIDENCE_HUMAN_REVIEW, Gate.RISK_BIAS_HUMAN_REVIEW, Gate.SELECT_RISK_FRAMEWORK,
})


def settled_by_a_person(item: dict[str, object]) -> bool:
    """Whether a review-queue item is a per-record gate that is over and that no runner answered, which leaves the queue.

    The queue is a list, so every event that changes it carries all of it. A
    closed item for each record screened made each gate event as long as the
    review was old, and the ledger grew with the square of the records. Nothing
    reads these items once closed -- answered, rejected or withdrawn: the
    decision is on the record's own entry and in the gate's event. What stays
    is what something reads -- an open item, anything the runner answered, and
    the phase gates in every state, of which there are a dozen.
    """
    return (item.get("status") in {"resolved", "rejected", "withdrawn"} and item.get("gate") in RECORD_GATES
            and item.get("automated") is not True)


def evidence_gate(phase: Phase) -> str:
    """The key an evidence decision is listed under where the phase matters, as ``gate:collection``."""
    return f"{Gate.EVIDENCE_HUMAN_REVIEW}:{phase.collection}"


class StateKey:
    """Top-level keys of the state document that are not a phase collection.

    Namespaced in a class rather than left loose in the module so a reader of
    ``StateKey.PRISMA`` can see it is a state key and not the phase row that
    is also called ``prisma`` -- the one string in this vocabulary that means
    two different things.

    Ordered by how many call sites read each, which is the order phase 2
    migrates them.
    """

    AGENT_SESSIONS = "agent_sessions"

    # Documents and counters
    RECORDS = "records"                                     # 56 sites
    PRISMA = "prisma"                                       # 39 -- the counters, not the phase row
    PRISMA_REPORT = "prisma_report"                          # 15
    REPORT_NARRATIVE = "report_narrative"                    # paragraphs of the results agents wrote, by paragraph
    REVIEW_CONFIG = "review_config"                          # 14
    SYNTHESIS = "synthesis"                                  # 49
    HUMAN_REVIEW_QUEUE = "human_review_queue"                # 19
    DEDUPLICATION_CANDIDATES = "deduplication_candidates"    # 9
    SEARCH_HISTORY = "search_history"                        # 8
    SEARCHED_SOURCES = "searched_sources"                    # 11
    STUDY_LINK_CANDIDATES = "study_link_candidates"          # 6
    REPORT_STUDY_LINKS = "report_study_links"                # 12
    EXECUTION_CONTROL = "execution_control"                  # 9
    PENDING_GATE = "pending_gate"                            # 25
    NEXT_RECORD_INDEX = "next_record_index"                  # 3
    SUPPLIED_FULLTEXT = "supplied_fulltext"                  # 2
    UPLOADED_FULLTEXT = "uploaded_fulltext"                  # 3 -- by SHA-256, attached or not
    RUN_ENVIRONMENT = "run_environment"                      # the build and models the latest run used
    PLANNER_OVERRIDES = "planner_overrides"                  # steps a reviewer approved over the planner's concern

    # Decisions recorded on a record, inside a phase collection
    HUMAN_FINAL_DECISION = "human_final_decision"            # 37
    AUTOMATED_FINAL_DECISION = "automated_final_decision"    # 12

    # Flags: a phase is finished, or a person has approved something
    CRITERIA_APPROVED = "criteria_approved"                  # 12
    SEARCH_APPROVED = "search_approved"                      # 6
    SEARCH_SUFFICIENT = "search_sufficient"                  # 17
    DEDUPLICATED = "deduplicated"                            # 9
    SCREENING_COMPLETE = "screening_complete"                # 28
    FULLTEXT_COMPLETE = "fulltext_complete"                  # 14
    RISK_BIAS_COMPLETE = "risk_bias_complete"                # 7
    SYNTHESIS_APPROVED = "synthesis_approved"                # 7
    REPORT_APPROVED = "report_approved"                      # 9
    FINAL_APPROVAL = "final_approval"                        # 8
    STUDIES_LINKED = "studies_linked"                        # 3
    EVIDENCE_BASE_CHANGED = "evidence_base_changed"          # 6

    # Bookkeeping
    WORKFLOW_VERSION = "workflow_version"                    # 20

    #: Excluded from the mechanical sweep, deliberately. 117 occurrences on
    #: 104 lines, of which 19 read the review's own status; the rest are the
    #: status of a checkpoint, a derived stage, a search batch or an HTTP
    #: response. Migrated by hand, last.
    STATUS = "status"
