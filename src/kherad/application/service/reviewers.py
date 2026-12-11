"""Up to two named reviewers screening every record independently.

The methodology most reviews follow asks two people to screen each record
without seeing each other's answer and treats their disagreements as the
signal that the criteria are ambiguous. That is only meaningful if three
things hold, and each is a rule here rather than a convention:

* **Independence.** A reviewer is not shown another reviewer's vote on a
  record they have not voted on themselves. :func:`redact` is what every
  view applies before an entry leaves the server.
* **Distinctness.** Two votes from the same person are one vote; a second
  is refused. A name not in the protocol cannot vote at all.
* **A decision of record needs everyone.** ``human_final_decision`` is
  written when every named reviewer has voted and they agree, or when one
  of them resolves a recorded conflict, and never before. Everything
  downstream -- the planner, PRISMA, completion -- reads only that field,
  exactly as it did with one reviewer.

This applies only where a person decides. The protocol names the reviewers
(``reviewers``, at most two); a review with one name, or none, or a phase
the protocol runs unattended, is unchanged: one decision, one reviewer, the
automated rule where the protocol says so.
"""
from __future__ import annotations

from typing import Any

from kherad.application.policy import validate_screening_decision
from kherad.domain.config import MAX_REVIEWERS, normalise_reviewers
from kherad.domain.state import utc_now
from kherad.domain.state.keys import Gate, StateKey, decision_phase

VOTES = "human_decisions"
CONFLICT = "human_conflict"
__all__ = ["MAX_REVIEWERS", "normalise_reviewers", "names", "is_multi", "redact", "vote",
           "set_session_reviewer", "conflicts", "require_named", "check_accounts"]


def names(service, state: dict[str, Any] | None = None) -> list[str]:
    """The named reviewers, or the server's one reviewer when the protocol names none."""
    config = (state or service._state()).get(StateKey.REVIEW_CONFIG) or {}
    return normalise_reviewers(config.get("reviewers"), limit=None) or [service.default_reviewer]


def require_named(service, state: dict[str, Any]) -> None:
    """Refuse a decision from someone the protocol does not name as a reviewer.

    Only for a request with an identity (a logged-in account, or a chosen
    name): a script on the access token acts as the server's reviewer, as
    before. A protocol that names nobody lets any logged-in account decide.
    """
    named = normalise_reviewers(((state.get(StateKey.REVIEW_CONFIG) or {}).get("reviewers")), limit=None)
    if named and service.reviewer_chosen and service.reviewer not in named:
        roles = ", ".join(f"Reviewer {i} is {name}" for i, name in enumerate(named, 1))
        differs = next((name for name in named if name.lower() == service.reviewer.lower()), None)
        if differs is not None:
            # Named before accounts existed, in other letters: the account is
            # the same person, but votes are kept under the exact name.
            raise RuntimeError(f"the protocol names {differs!r}, not the account {service.reviewer!r}; save the "
                               "reviewers on the protocol page again to link the name to the account")
        raise RuntimeError(f"you are {service.reviewer}, not a reviewer on this review ({roles}); "
                           "you can read it but not record its decisions")


def check_accounts(service, panel: list[str]) -> list[str]:
    """The reviewer names as account usernames, refusing one with no account.

    Unchecked where the workspace has no accounts: names are then just names.
    """
    accounts = getattr(service, "accounts", None)
    if accounts is None or not accounts.exists() or not panel:
        return panel
    usernames = []
    for name in panel:
        account = accounts.get(name)
        if account is None:
            raise ValueError(f"no account named {name!r}; add it with `kherad user add {name.lower()}` first")
        usernames.append(account.username)
    return usernames


def is_multi(service, state: dict[str, Any], phase: str) -> bool:
    """Whether this phase is screened independently by several people."""
    from kherad.domain.execution import ExecutionPolicy
    return len(names(service, state)) >= 2 and ExecutionPolicy.from_state(state).requires_human(phase)


def redact(entry: dict[str, Any], viewer: str) -> dict[str, Any]:
    """The entry as ``viewer`` may see it: others' votes only once their own is in.

    A finalised or conflicted record is one everyone has voted on, so nothing
    is hidden there. A record the viewer has not voted on shows only that
    votes exist and how many, never whose or which way.
    """
    votes = entry.get(VOTES)
    if not votes or entry.get(StateKey.HUMAN_FINAL_DECISION) or entry.get(CONFLICT) or viewer in votes:
        return entry
    shown = dict(entry)
    shown[VOTES] = {}
    shown["votes_hidden"] = len(votes)
    return shown


def _target(phase: str) -> str:
    return decision_phase(phase).collection


def vote(service, record_id: str, decision: str, reason: str | None = None, note: str = "",
         evidence_reference: str | None = None, *, resolution: bool = False) -> dict[str, Any]:
    """One reviewer's vote on one record; the decision of record when it completes the set.

    ``resolution`` is a vote on a record already in conflict: it becomes the
    decision of record, attributed to the resolver, with every vote kept.
    """
    with service._exclusive():
        state = service._state()
        phase = service._active_phase(state)
        validate_screening_decision(decision, reason, phase=phase)
        reviewer = service.reviewer
        panel = names(service, state)
        if reviewer not in panel:
            require_named(service, state)
            raise RuntimeError(f"choose your reviewer name first; the protocol names {', '.join(panel)}")
        target = _target(phase)
        entry = dict((state.get(target) or {}).get(record_id) or {})
        if not entry or entry.get("withdrawn"):
            raise KeyError(f"{phase} record not found: {record_id}")
        if entry.get(StateKey.HUMAN_FINAL_DECISION):
            raise RuntimeError("human decision already exists; submit a revision explicitly")
        if phase == "eligibility":
            from kherad.application.policy import validate_full_text_decision
            validate_full_text_decision(decision, entry)
        if service._busy():
            raise RuntimeError("the agent is currently running; wait for it to pause")
        votes = dict(entry.get(VOTES) or {})
        cast = {"decision": decision, "standardized_reason": reason, "note": note,
                "free_text_reason": note if reason == "other" else None,
                "evidence_reference": evidence_reference, "at": utc_now()}
        if resolution:
            if not entry.get(CONFLICT):
                raise RuntimeError("this record is not in conflict; vote on it instead")
            return _finalise(service, state, target, record_id, entry, cast, reviewer, panel,
                             how="conflict_resolution")
        if reviewer in votes:
            raise RuntimeError("you have already voted on this record; the decision of record can be revised once it exists")
        votes[reviewer] = cast
        entry[VOTES] = votes
        missing = [name for name in panel if name not in votes]
        if missing:
            return _record_vote(service, target, record_id, entry, reviewer, decision, waiting=missing)
        distinct = {v["decision"] for v in votes.values()}
        if len(distinct) == 1:
            return _finalise(service, state, target, record_id, entry, cast, reviewer, panel, how="reviewer_consensus")
        entry[CONFLICT] = {"votes": dict(votes), "since": utc_now()}
        return _record_vote(service, target, record_id, entry, reviewer, decision, waiting=[], conflict=True)


def _record_vote(service, target: str, record_id: str, entry: dict[str, Any], reviewer: str,
                 decision: str, *, waiting: list[str], conflict: bool = False) -> dict[str, Any]:
    update = {target: {record_id: entry}}
    service.store.record_event(
        service.review_id, event_id=service._event_id("vote"), action="human_vote_recorded", agent="human",
        input={"target": target, "target_id": record_id, "reviewer": reviewer,
               "waiting_for": waiting, "conflict": conflict},
        output={"state_update": update}, state_update=update,
        decision={"decision": decision, "reviewer": reviewer},
        human_review={"reviewer": reviewer, "approved": True},
    )
    return service._state()


def _finalise(service, state: dict[str, Any], target: str, record_id: str, entry: dict[str, Any],
              cast: dict[str, Any], reviewer: str, panel: list[str], *, how: str) -> dict[str, Any]:
    """Write the decision of record, through the open gate when this is its record."""
    from kherad.application.service.recount import _recount_prisma
    from kherad.domain.contracts import HumanDecision
    resolved = how == "conflict_resolution"
    by = reviewer if resolved else ", ".join(panel)
    final = {
        "decision": cast["decision"], "reviewer": by, "reviewers": list(panel), "approved": True,
        "note": cast["note"], "evidence_reference": cast["evidence_reference"],
        "standardized_reason": cast["standardized_reason"], "free_text_reason": cast["free_text_reason"],
        StateKey.WORKFLOW_VERSION: state.get(StateKey.WORKFLOW_VERSION, 1),
        "how": how, "resolved_conflict": resolved,
    }
    entry = dict(entry)
    if resolved:
        entry["resolved_conflict"] = {**(entry.get(CONFLICT) or {}), "resolved_by": reviewer, "resolved_at": utc_now()}
        entry.pop(CONFLICT, None)
    entry[StateKey.HUMAN_FINAL_DECISION] = final
    service.orchestrator._restore_pending_human()
    pending = service.orchestrator.pending_human
    if (pending is not None and pending.name == Gate.EVIDENCE_HUMAN_REVIEW
            and pending.input.get("target") == target and pending.input.get("target_id") == record_id):
        # This is the record the gate is open on: the votes are recorded first,
        # then the gate is resolved the ordinary way, so the planner moves on.
        update = {target: {record_id: {k: v for k, v in entry.items() if k != StateKey.HUMAN_FINAL_DECISION}}}
        service.store.record_event(
            service.review_id, event_id=service._event_id("vote"), action="human_vote_recorded", agent="human",
            input={"target": target, "target_id": record_id, "reviewer": reviewer, "waiting_for": [], "how": how},
            output={"state_update": update}, state_update=update,
            decision={"decision": cast["decision"], "reviewer": reviewer}, human_review={"reviewer": reviewer, "approved": True})
        service.orchestrator.approve_human(HumanDecision(
            approved=True, reviewer=by, note=cast["note"], decision=cast["decision"],
            evidence_reference=cast["evidence_reference"], workflow_version=state.get(StateKey.WORKFLOW_VERSION, 1),
            standardized_reason=cast["standardized_reason"], free_text_reason=cast["free_text_reason"]))
        current = service._state()
        stored = dict((current.get(target) or {}).get(record_id) or {})
        stored[StateKey.HUMAN_FINAL_DECISION] = {**(stored.get(StateKey.HUMAN_FINAL_DECISION) or {}),
                                                "reviewers": list(panel), "how": how, "resolved_conflict": resolved}
        update = {target: {record_id: stored}}
        service.store.record_event(
            service.review_id, event_id=service._event_id("attrib"), action="human_decision_attributed", agent="human",
            input={"target": target, "target_id": record_id, "reviewers": list(panel), "how": how},
            output={"state_update": update}, state_update=update, human_review={"reviewer": by, "approved": True})
        return service._state()
    update = {target: {record_id: entry}, StateKey.PRISMA: _recount_prisma(state, target, record_id, entry)}
    service.store.record_event(
        service.review_id, event_id=service._event_id("decision"), action="human_decision_applied", agent="human",
        input={"target": target, "target_id": record_id, "how": how, "reviewers": list(panel)},
        output={"state_update": update}, state_update=update,
        decision={"approved": True, "decision": cast["decision"], "standardized_reason": cast["standardized_reason"], "note": cast["note"]},
        human_review={"reviewer": by, "approved": True, "note": cast["note"]},
    )
    return service._state()


def set_session_reviewer(service, name: Any) -> dict[str, Any]:
    """Validate a chosen name against the protocol; the caller stores it on the session."""
    panel = names(service)
    # A client that posts a whole form answer as the name would otherwise be
    # told there is no reviewer called "{'choice': 'Ada', ...}".
    if not isinstance(name, str):
        raise ValueError(f"a reviewer is chosen by name, a string; got {type(name).__name__}")
    chosen = name.strip()
    match = next((n for n in panel if n.lower() == chosen.lower()), None)
    if match is None:
        raise ValueError(f"no reviewer named {chosen!r}; the protocol names {', '.join(panel)}")
    return {"reviewer": match, "reviewers": panel}


def conflicts(state: dict[str, Any], target: str) -> list[str]:
    """Records whose named reviewers disagree and nobody has resolved."""
    return sorted(key for key, entry in (state.get(target) or {}).items()
                  if isinstance(entry, dict) and entry.get(CONFLICT) and not entry.get(StateKey.HUMAN_FINAL_DECISION)
                  and not entry.get("withdrawn"))
