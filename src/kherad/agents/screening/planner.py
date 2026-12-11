from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.domain.contracts import Action
from kherad.domain.state.document import RecordEntry, ReviewState
from kherad.domain.state.keys import Gate, Phase, StateKey


def pending_records(state: dict[str, Any],
                    records: list[tuple[str, dict[str, Any]]] | None = None) -> list[tuple[str, dict[str, Any]]]:
    """The records still to be screened, in the order they will be: the first is the next action's.

    An entry a phase reset withdrew is unscreened again; one a reviewer withdrew
    is not re-queued. Treating every entry as "already screened" meant a reset
    phase could never be rerun.
    """
    if records is None:
        stored = state.get(StateKey.RECORDS) or {}
        records = [(key, {**stored[key], "record_key": key}) for key in ReviewState(state).screening_candidates()]
    screened = ReviewState(state).entries(Phase.SCREENING)
    return [(key, record) for key, record in records if key not in screened or screened[key].reset]


@dataclass
class ScreeningAgent:
    """Select the next unscreened record.

    ``records`` may be ``None``: the agent then reads the deduplicated records
    from persisted state, so records imported later (for example through the
    UI metadata search) are screened without rebuilding the agent.
    """

    records: list[tuple[str, dict[str, Any]]] | None
    evaluator: Any = None
    name: str = "screening_agent"
    model_version: str = "screening-agent-v1"
    #: False only when the protocol says screening decisions are not the
    #: reviewer's; see ``screening_policy.human_required``.
    human_required: bool = True

    def _undecided(self, screened: dict[str, RecordEntry]) -> list[tuple[str, dict[str, Any]]]:
        """Screened records that carry no decision of any kind.

        This used to return nothing at all when the review was unattended, on the
        assumption that an unattended run always writes an automated decision at
        screening time. That holds only while the policy never changes. Switch a
        review from attended to unattended part-way — which is the whole point of
        the setting being editable — and every record already screened has neither
        decision: the planner skipped them, offered the completion gate, and the
        review proceeded to full text having silently dropped them. They were not
        included, not excluded, and counted nowhere, because PRISMA counts only
        decisions.

        So the question is now "does this record have a decision", which is the
        question that was always meant, and what to do about one that does not is
        the policy's business rather than this predicate's.
        """
        # The raw entry, not the wrapper: it is handed to the reviewer inside
        # an Action, which is serialised into the ledger.
        return [(key, entry.raw) for key, entry in screened.items()
                if not entry.withdrawn
                and not (entry.human_final_decision or entry.automated_final_decision)]

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
            return None
        screened = ReviewState(state).entries(Phase.SCREENING)
        pending = pending_records(state, self.records)
        if not pending:
            undecided = self._undecided(screened)
            # A record set aside was assessed by no model: the automated rule
            # would read its empty consensus as "no consensus resolves to
            # include", a decision on nothing. It waits for a person whatever
            # the policy, after every other record has its decision.
            automatable = [(key, item) for key, item in undecided if not item.get("assessment_set_aside")]
            if undecided:
                if not self.human_required and automatable:
                    # Unattended, and these were screened before that was decided.
                    # They get the automated decision they would have been given
                    # had the policy been in force, from the consensus already
                    # recorded — rather than being skipped, which is what silently
                    # dropped them.
                    return Action("apply_automated_screening", "automated_screening_decision",
                                  {"record_keys": [key for key, _ in automatable],
                                   "action_name": "apply_automated_screening"})
                # The corpus is assessed; now the reviewer works the queue. One
                # checkpoint at a time, because each decision is its own event.
                record_key, item = undecided[0]
                return Action(Gate.EVIDENCE_HUMAN_REVIEW, requires_human=True, input={
                    "target": "screening", "target_id": record_key,
                    "automated_decision": item,
                    "human_state_update": {"status": "running"},
                })
            return Action(Gate.SCREENING_COMPLETE, requires_human=True, input={"gate": "screening_approval"})
        key, record = pending[0]
        return Action("screen_title_abstract", "title_abstract_screening", {
            "record_key": key, "record": record, "action_name": "screen_title_abstract"
        })
