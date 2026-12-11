"""Pause, stop, resume, rerun and reset -- and what each one withdraws.

Every control is advisory and acted on between actions, never mid-action:
a paused phase finishes the item it is on and stops before the next, so
the ledger can always account for what happened."""
from __future__ import annotations

from typing import Any

from kherad.domain.execution import ACTIONS_BY_STATUS
from kherad.domain.state import utc_now
from kherad.domain.state.keys import StateKey


def execution_control(service) -> dict[str, Any] | None:
    return service._state().get(StateKey.EXECUTION_CONTROL) or None

def _require_action(service, row: dict[str, Any], action: str) -> None:
    """The transition table, enforced here rather than by a greyed button."""
    if action not in row["actions"]:
        supported = action.lower() in (row.get("controls") or [])
        if not supported:
            raise RuntimeError(f"{row['label']} does not support {action.lower()}: "
                               + ("it runs as one action" if row["key"] in {"deduplication", "synthesis", "prisma"}
                                  else "it is not an agent execution"))
        raise RuntimeError(f"{row['label']} is {row['status'].lower().replace('_', ' ')}; "
                           f"{action.lower()} is valid from {', '.join(s.lower().replace('_', ' ') for s, acts in ACTIONS_BY_STATUS.items() if action in acts)}")

def halt_lookahead(service, forget: bool = False) -> None:
    """Tell every tool that works ahead of its step to start nothing more.

    The orchestrator honours a pause between actions; a tool that asks the
    models about the next records while writing this one has calls of its own
    in flight, and without this they went on -- and went on to argue -- after
    the reviewer pressed Pause.
    """
    for tool in (getattr(service.orchestrator, "tools", None) or {}).values():
        if hasattr(tool, "halt"):
            tool.halt(forget)


def resume_lookahead(service) -> None:
    for tool in (getattr(service.orchestrator, "tools", None) or {}).values():
        if hasattr(tool, "resume"):
            tool.resume()


def _write_control(service, control: dict[str, Any] | None, action: str, extra: dict[str, Any] | None = None) -> None:
    """Record a control request. Allowed while the agents run: that is the point."""
    if (control or {}).get("state") in {"pause_requested", "stop_requested", "paused", "stopped"}:
        halt_lookahead(service)
    update = {StateKey.EXECUTION_CONTROL: control}
    service.store.record_event(
        service.review_id, event_id=service._event_id("control"), action=action, agent="human",
        input={**(extra or {}), "control": control}, output={"state_update": update}, state_update=update,
        human_review={"reviewer": service.reviewer})

def busy_with(service) -> dict[str, Any] | None:
    if service.agent_running:
        return {"kind": "run", "label": "the agents are working"}
    return service._operation

def _run_control(service, state_name: str, note: str) -> dict[str, Any]:
    """Pause or stop whatever the agents are doing, in whatever phase.

    The same mechanism as a phase control, scoped to the review: the
    orchestrator checks it between actions, so the item in flight is
    finished and written and nothing after it is started. A researcher
    watching a run go wrong should not have to work out which phase to aim
    at before they can stop it.
    """
    if not service.busy_with():
        raise RuntimeError("nothing is running")
    control = service.execution_control() or {}
    if control.get("state") in {"stop_requested", "stopped"}:
        return service.phases()
    if control.get("state") == "pause_requested" and state_name == "pause_requested":
        return service.phases()
    phase = service._running_phase()
    service._write_control({"scope": "review", "phase": phase, "state": state_name,
                         "requested_at": utc_now(), "requested_by": service.reviewer,
                         "note": note.strip() or None},
                        f"run_{state_name.replace('_requested', '')}_requested",
                        {"phase": phase, "scope": "review"})
    return service.phases()

def pause_run(service, note: str = "") -> dict[str, Any]:
    return service._run_control("pause_requested", note)

def stop_run(service, note: str = "") -> dict[str, Any]:
    return service._run_control("stop_requested", note)

def resume_run(service) -> dict[str, Any]:
    """Clear a pause or stop on the run and carry on from the store."""
    control = service.execution_control() or {}
    if not control:
        raise RuntimeError("the run is not paused or stopped")
    service._write_control(None, "run_resumed", {"phase": control.get("phase"),
                                              "from": str(control.get("state", "")).replace("_", " ")})
    return service._launch_run()

def pause_phase(service, key: str) -> dict[str, Any]:
    """Stop launching new items; the item in flight completes and is kept."""
    row = service._phase_row(key)
    control = service.execution_control() or {}
    if control.get("phase") == key and control.get("state") == "pause_requested":
        return service.phases()   # a second press is the same request
    if control.get("phase") == key and control.get("state") == "stop_requested":
        raise RuntimeError(f"{row['label']} is already stopping")
    service._require_action(row, "PAUSE")
    service._write_control({"phase": key, "state": "pause_requested", "requested_at": utc_now(),
                         "requested_by": service.reviewer}, "phase_pause_requested", {"phase": key})
    return service.phases()

def stop_phase(service, key: str) -> dict[str, Any]:
    """End the execution; completed items are kept; the phase is recoverable."""
    row = service._phase_row(key)
    control = service.execution_control() or {}
    if control.get("phase") == key and control.get("state") == "stop_requested":
        return service.phases()
    service._require_action(row, "STOP")
    if row["status"] == "PAUSED" or not service.agent_running:
        service._write_control({"phase": key, "state": "stopped", "requested_at": utc_now(), "requested_by": service.reviewer,
                             "note": f"stopped with {row['counts'].get('output', 0)} done, {row['counts'].get('pending', 0)} pending"},
                            "phase_stopped", {"phase": key, "completed": row["counts"].get("output"), "pending": row["counts"].get("pending")})
    else:
        service._write_control({"phase": key, "state": "stop_requested", "requested_at": utc_now(),
                             "requested_by": service.reviewer}, "phase_stop_requested", {"phase": key})
    return service.phases()

def _spent_control(service) -> dict[str, Any] | None:
    """A pause or stop that landed on a phase's last item: the phase completed
    under it, so the control has nothing left to hold and is cleared on the
    next request rather than left as a dead end."""
    control = service.execution_control() or {}
    if not control:
        return None
    row = next((r for r in service.phases()["phases"] if r["key"] == control.get("phase")), None)
    return control if row is not None and row["status"] in {"COMPLETED", "SKIPPED"} else None

def resume_phase(service, key: str) -> dict[str, Any]:
    """Continue from the persisted state: what is done is not done again."""
    row = service._phase_row(key)
    control = service.execution_control() or {}
    if control.get("phase") == key and row["status"] in {"COMPLETED", "SKIPPED"}:
        service._write_control(None, "phase_resumed", {"phase": key, "from": "completed under a pause"})
        return service._launch_run()
    service._require_action(row, "RESUME")
    if row["status"] in {"BLOCKED", "FAILED"}:
        raise RuntimeError("a review on hold is resumed with a note from the overview, not with a phase control")
    service._write_control(None, "phase_resumed", {"phase": key, "from": row["status"].lower()})
    return service._launch_run()

def rerun_phase(service, key: str, note: str = "") -> dict[str, Any]:
    """Start the phase again from its defined beginning: reset, then run."""
    row = service._phase_row(key)
    service._require_action(row, "RERUN")
    service.reset_phase(key, note or f"re-run of {row['label']}")
    return service._launch_run()

def _finalise_control(service) -> None:
    """After the run thread ends: a request becomes the state it asked for."""
    control = service.execution_control() or {}
    if control.get("state") not in {"pause_requested", "stop_requested"}:
        return
    key = control["phase"]
    try:
        row = service._phase_row(key); done, pending = row["counts"].get("output"), row["counts"].get("pending")
    except Exception:
        done = pending = None
    final = "paused" if control["state"] == "pause_requested" else "stopped"
    service._write_control({**control, "state": final, "settled_at": utc_now(),
                         "note": f"{final} with {done if done is not None else '?'} done, {pending if pending is not None else '?'} pending"},
                        f"phase_{final}", {"phase": key, "completed": done, "pending": pending})

def reset_phase(service, key: str, note: str = "") -> dict[str, Any]:
    """Withdraw a phase's outputs and everything downstream, then leave it READY.

    Nothing is deleted: entries are marked withdrawn, flags are cleared, and
    the reset is a recorded event with the reviewer's reason. Downstream goes
    too, because results standing on inputs that no longer exist would make
    the review lie about its own provenance.
    """
    # Assessments made ahead describe what is about to be withdrawn.
    halt_lookahead(service, forget=True)
    from kherad.domain.execution import (
        NON_CASCADING_RESETS,
        PHASE_CONTROLS,
        PHASE_RESETS,
        downstream_of,
    )
    if key not in PHASE_RESETS or "reset" not in PHASE_CONTROLS.get(key, ()):
        raise ValueError(f"{key!r} cannot be reset: it is not an agent execution")
    if not note.strip():
        raise ValueError("resetting a phase requires a note explaining why")
    if service._busy():
        raise RuntimeError("the agent is currently running; pause or stop it first")
    with service._exclusive():
        state = service._state()
        if state.get("status") == "completed":
            raise RuntimeError("a completed review cannot be reset; start a new configuration version")
        update: dict[str, Any] = {"status": "running", StateKey.PENDING_GATE: None, StateKey.EXECUTION_CONTROL: None}
        touched: list[str] = []
        kept_human: list[str] = []
        # Which decisions of record may change. A reviewer's decision was made
        # on the record, not on the evaluators' votes: it survives a re-run of
        # the votes, and what stood on it is still standing. Only work that
        # stood on an automated decision is stale.
        affected: list[str] | None = None
        AI_FIELDS = ("agent_decision_a", "agent_decision_b", "agent_decision_c", "automated_consensus",
                     StateKey.AUTOMATED_FINAL_DECISION, "deliberation", "deliberated_consensus", "verification")
        own = PHASE_RESETS[key]
        for collection in own["collections"]:
            value = state.get(collection)
            # An empty per-record collection has nothing to withdraw, so it is
            # left as it is. Writing None there instead made every reader that
            # does .get(key, {}) raise on a key that exists and holds nothing.
            if isinstance(value, dict) and not value and collection not in {"synthesis", StateKey.PRISMA_REPORT}:
                continue
            if isinstance(value, dict) and value and all(isinstance(v, dict) for v in value.values())                    and collection not in {"synthesis", StateKey.PRISMA_REPORT}:
                new_entries: dict[str, Any] = {}
                affected = [] if key in {"ai_screening", "ai_eligibility"} else None
                for k, v in value.items():
                    if v.get("withdrawn"):
                        continue
                    if affected is not None and (v.get(StateKey.HUMAN_FINAL_DECISION) or {}).get("decision"):
                        history = list(v.get("assessment_history") or []) + [
                            {**{f: v.get(f) for f in AI_FIELDS if v.get(f) is not None},
                             "withdrawn_at": utc_now(), "reason": f"reset of {key}: {note}"}]
                        new_entries[k] = {**v, **{f: None for f in AI_FIELDS}, "assessment_history": history, "reset": True}
                        kept_human.append(k)
                    else:
                        new_entries[k] = {**v, "withdrawn": True, "reset": True, "withdrawn_reason": f"reset of {key}"}
                        if affected is not None:
                            affected.append(k)
                if new_entries:
                    update[collection] = new_entries; touched.append(collection)
            elif value is not None:
                update[collection] = None; touched.append(collection)
        for flag in own["flags"]:
            if state.get(flag) is not None:
                update[flag] = None
        cascade = key not in NON_CASCADING_RESETS and (affected is None or bool(affected))
        for phase in (downstream_of(key) if cascade else []):
            spec = PHASE_RESETS.get(phase)
            if not spec:
                continue
            for collection in spec["collections"]:
                value = state.get(collection)
                if isinstance(value, dict) and not value and collection not in {"synthesis", StateKey.PRISMA_REPORT}:
                    continue
                if isinstance(value, dict) and value and all(isinstance(v, dict) for v in value.values())                        and collection not in {"synthesis", StateKey.PRISMA_REPORT}:
                    keys = [k for k, v in value.items() if not v.get("withdrawn") and (affected is None or k in affected)]
                    if keys:
                        update[collection] = {k: {**value[k], "withdrawn": True, "reset": True,
                                                  "withdrawn_reason": f"upstream reset of {key}"} for k in keys}
                        touched.append(collection)
                elif value is not None:
                    update[collection] = None; touched.append(collection)
            for flag in spec["flags"]:
                if state.get(flag) is not None:
                    update[flag] = None
        queue = [dict(i, status="withdrawn") if i.get("status") == "open" else i
                 for i in (state.get(StateKey.HUMAN_REVIEW_QUEUE) or [])]
        update[StateKey.HUMAN_REVIEW_QUEUE] = queue
        service.store.record_event(
            service.review_id, event_id=service._event_id("reset"), action="phase_reset", agent="human",
            input={"phase": key, "note": note, "withdrawn": touched, "human_decisions_kept": kept_human,
                   "downstream_invalidated": cascade},
            output={"state_update": update}, state_update=update,
            human_review={"reviewer": service.reviewer, "note": note})
        if service.orchestrator is not None:
            service.orchestrator.pending_human = None
    return service.phases()
