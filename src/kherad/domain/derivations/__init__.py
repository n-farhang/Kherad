"""The researcher-facing derivations: what the state document means.

Everything here is a pure function of the materialized state document and the
provenance event ledger. Nothing mutates state, calls a model, or invents a
value: a count that is not derivable from persisted data is reported as
``None`` rather than guessed.

Split from a single 962-line ``workflow.py`` by subject:

    summary     one event, and a phase's decisions counted
    pending     what a person is being asked
    records     where one record has got to
    prisma      the flow a paper reports
    priority    which screened records to put first, for ordering only
    timing      how long each agent phase took, and roughly how long it has left
    stages/     one builder per stage of the workflow
    context     what every stage builder shares, derived once
    activity    where the review is, and what is happening to it
    workflow    the composition of all of it

Every name the old module exported is re-exported here, so the 31 places
that imported from it read the same.
"""
from kherad.domain.derivations.activity import Activity, current_activity
from kherad.domain.derivations.context import STAGE_STATUSES, StageContext, build_context, stage
from kherad.domain.derivations.pending import automated_approvals, pending_actions
from kherad.domain.derivations.priority import by_priority, screening_priority
from kherad.domain.derivations.prisma import (
    _DERIVED_FROM,
    PRISMA_COUNT_KEYS,
    derive_prisma_counts,
    prisma_counts,
    reconcile_prisma,
    stored_prisma_counters,
)
from kherad.domain.derivations.records import (
    _live_phase_items,
    automated_screening_allowed,
    final_decision,
    record_pipeline_status,
)
from kherad.domain.derivations.stages import BUILDERS, STAGES, build_all
from kherad.domain.derivations.summary import (
    ACTION_STAGES,
    GATE_STAGES,
    GATE_TITLES,
    STATUS_LABELS,
    event_summary,
    gate_title,
    readable,
    run_state,
    screening_summary,
    status_label,
)
from kherad.domain.derivations.timing import phase_timing, review_timing
from kherad.domain.derivations.workflow import derive_workflow

#: Two private names travel with the public ones: reporting/tool.py reads
#: _DERIVED_FROM to check the stored counters against the recorded decisions,
#: and three modules read _live_phase_items. Private to the package, not to
#: the module they used to live in.
__all__ = [
    "_DERIVED_FROM", "_live_phase_items",
    "ACTION_STAGES", "Activity", "BUILDERS", "GATE_STAGES", "GATE_TITLES",
    "PRISMA_COUNT_KEYS", "STAGES", "STAGE_STATUSES", "STATUS_LABELS", "StageContext",
    "automated_approvals", "automated_screening_allowed", "build_all", "build_context", "by_priority",
    "current_activity", "derive_prisma_counts", "derive_workflow", "event_summary",
    "final_decision", "gate_title", "pending_actions", "phase_timing", "prisma_counts", "readable", "reconcile_prisma", "record_pipeline_status",
    "review_timing", "run_state",
    "screening_priority", "screening_summary", "stage", "status_label", "stored_prisma_counters",
]
