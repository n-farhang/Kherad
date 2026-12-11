"""Running the review: a phase, the whole run, and the controls over both.

Every control here is advisory and acted on between actions, never
mid-action. A phase that is paused finishes the item it is on and stops
before the next; nothing is interrupted half-written, because the ledger
has to be able to account for what happened."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from kherad.application.policy import RECENT_EVENT_WINDOW
from kherad.domain.derivations import derive_workflow, status_label
from kherad.domain.state import utc_now
from kherad.domain.state.keys import Gate, StateKey

logger = logging.getLogger(__name__)


def status(service) -> dict[str, Any]:
    state = service._state()
    return {
        "review_id": service.review_id,
        "status": state.get("status"),
        StateKey.PENDING_GATE: state.get(StateKey.PENDING_GATE),
        StateKey.WORKFLOW_VERSION: state.get(StateKey.WORKFLOW_VERSION, 1),
        "dashboard": service.queue()["dashboard"],
        "agent_running": service.agent_running,
    }

def phases(service) -> dict[str, Any]:
    """The control panel: each phase's status, counts and valid actions."""
    from kherad.application.orchestration.table import phase_table
    from kherad.domain.derivations import ACTION_STAGES, GATE_STAGES
    from kherad.domain.execution import ExecutionPolicy
    state = service._state()
    events = service.store.events(service.review_id, limit=RECENT_EVENT_WINDOW)
    workflow = derive_workflow(state, events, service._repository_counts(), event_count=service.store.event_count(service.review_id))
    activity: dict[str, str] = {}
    for event in events:
        stage = ACTION_STAGES.get(event.get("action")) or GATE_STAGES.get(event.get("action"))
        if stage and str(event.get("timestamp") or "") > activity.get(stage, ""):
            activity[stage] = str(event.get("timestamp"))
    attached = supervisor(service)
    table = phase_table(state, workflow, ExecutionPolicy.from_state(state),
                        running=service.agent_running or bool(attached and attached["working"]),
                        running_phase=service._running_phase(), activity=activity,
                        run_started=getattr(service, "_run_started_at", None))
    _attach_timing(service, table)
    table["agent_running"] = service.agent_running
    table["busy"] = service.busy_with()
    table["supervisor"] = attached
    table["heuristic_evaluators"] = bool(getattr(service.orchestrator, "heuristic_evaluators", False))
    # What the last phase run did beyond its own phase. The full-text agent reads,
    # assesses and extracts each report in one pass, so running retrieval also
    # completes eligibility and extraction -- and the panel used to leave the
    # reviewer to discover that from the next control refusing to run.
    table["last_run"] = getattr(service, "_last_phase_run", None)
    return table

def _attach_timing(service, table: dict[str, Any]) -> None:
    """Each agent phase's time spent and forecast, and the two together for the review.

    Read from the ledger's timestamps (``domain/derivations/timing.py``). A
    store without a timeline -- a test double -- gets no timing rather than a
    guess.
    """
    from kherad.domain.derivations.timing import phase_timing, review_timing
    reader = getattr(service.store, "timeline", None)
    if not callable(reader):
        return
    rows = table["phases"]
    live = {r["key"] for r in rows if r["status"] not in {"COMPLETED", "SKIPPED", "NOT_STARTED"}}
    pending = {r["key"]: (r.get("counts") or {}).get("pending") for r in rows}
    timing = phase_timing(reader(service.review_id), pending)
    for row in rows:
        if row["key"] in timing:
            row["timing"] = {**timing[row["key"]], "live": row["key"] in live}
    table["timing"] = review_timing(timing)


def supervisor(service) -> dict[str, Any] | None:
    """The ``kherad live`` process advancing this review from outside this server, if one is.

    It is not this server's run: nothing here is refused because of it, and the
    store's write lock is what keeps the two from overwriting one another. It
    is what the page needs to stop saying "Not running" over work in progress.
    """
    from kherad.infrastructure import heartbeat
    path = str(getattr(service.store, "path", "") or "")
    if not path or path == ":memory:":
        return None
    return heartbeat.read(Path(path).parent)


def _running_phase(service) -> str | None:
    """The phase whose action is executing now, here or in a supervisor beside this server, if any."""
    from kherad.domain.derivations import ACTION_STAGES, GATE_STAGES
    from kherad.domain.execution import PHASES
    if service.agent_running and service.orchestrator is not None:
        name = getattr(service.orchestrator, "current_action", None)
    else:
        name = (supervisor(service) or {}).get("action")
    if not name:
        return None
    stage = ACTION_STAGES.get(name) or GATE_STAGES.get(name)
    for key, _, stage_key in PHASES:
        if stage_key == stage and not key.startswith("human_"):
            return key
    return None


def _phase_row(service, key: str) -> dict[str, Any]:
    table = service.phases()
    row = next((r for r in table["phases"] if r["key"] == key), None)
    if row is None:
        raise ValueError(f"unknown phase {key!r}")
    return row














def _runnable_phase(service, key: str) -> dict[str, Any]:
    """The phase's row, or the reason it cannot run now.

    The refusal is the backend's, not a disabled button's: the same
    prerequisites the panel shows are what decide here, whichever way the
    phase is started.
    """
    if service.orchestrator is None:
        raise RuntimeError("automatic running is not set up for this review")
    if service._busy():
        raise RuntimeError("the agent is currently running; wait for it to pause")
    table = service.phases()
    row = next((r for r in table["phases"] if r["key"] == key), None)
    if row is None:
        raise ValueError(f"unknown phase {key!r}")
    if row["status"] == "SKIPPED":
        raise RuntimeError(f"{row['label']} does not run in this review: {row['note']}")
    control = service.execution_control() or {}
    if control and service._spent_control():
        service._write_control(None, "phase_resumed", {"phase": control["phase"], "from": "completed under a pause"})
    elif control:
        raise RuntimeError(f"{control['phase']} is {control['state'].replace('_', ' ')}; resume, re-run or reset it first")
    if row["status"] not in {"READY", "RUNNING"}:
        ready = next((r["label"] for r in table["phases"] if r["status"] == "READY"), None)
        if row["status"] == "COMPLETED":
            # Already done -- often by the run of an earlier phase -- which is not
            # a precondition failing, and saying so sent reviewers looking for one.
            raise RuntimeError(f"{row['label']} has already run" + (f"; the next phase to run is {ready}" if ready else ""))
        blocker = next((r["label"] for r in table["phases"]
                        if r["status"] not in {"COMPLETED", "SKIPPED"}), None)
        raise RuntimeError(f"{row['label']} is {row['status'].lower().replace('_', ' ')}"
                           + (f"; {blocker} must complete first" if blocker and blocker != row["label"] else ""))
    return row


def run_phase(service, key: str) -> dict[str, Any]:
    """Run exactly one phase, here and now, and refuse to run one that is not next.

    A phase ends COMPLETED when its completion gate is not a person's — the
    runner resolves it, recorded as automated — and AWAITING_HUMAN when it is.
    This blocks the caller for as long as the phase takes; a request from the
    workspace goes through ``start_phase`` instead.
    """
    from kherad.application.automation import _resolve
    from kherad.domain.execution import GATE_CHECKPOINT, PHASE_GATE, ExecutionPolicy
    row = _runnable_phase(service, key)
    before = {r["key"]: r["status"] for r in service.phases()["phases"]}
    policy = ExecutionPolicy.from_state(service._state())
    expected, checkpoint = PHASE_GATE.get(key, (None, None))
    with service._exclusive():
        # A phase may raise several process gates before its own completion
        # gate (risk of bias: framework choice, then the assessment, then
        # completion). Each one nobody has to answer is resolved — recorded as
        # automated — and the phase runs on; the loop ends at the phase's own
        # completion gate, at a person's gate, or at the next phase's.
        for _ in range(12):
            state = service._state()
            if not str(state.get("status", "")).startswith("awaiting_human"):
                state = _run_through_step_bounds(service)
            gate = str(state.get(StateKey.PENDING_GATE) or "")
            if not gate:
                break
            if gate == expected and checkpoint and not policy.requires_human(checkpoint):
                _resolve(service, gate, state)
                break
            owns = gate != Gate.EVIDENCE_HUMAN_REVIEW and GATE_CHECKPOINT.get(gate) == checkpoint
            if owns and checkpoint and not policy.gate_requires_human(gate):
                try:
                    _resolve(service, gate, state)
                except Exception:
                    break  # left open for the panel to show; the reviewer decides
                continue
            break
    after = service.phases()["phases"]
    service._last_phase_run = {"phase": key, "label": row["label"], "also_advanced": [
        r["label"] for r in after if r["key"] != key and not r["key"].startswith("human_")
        and before.get(r["key"]) not in {"COMPLETED", "SKIPPED"} and r["status"] in {"COMPLETED", "AWAITING_HUMAN"}]}
    return service.phases()


#: How many step-bound pauses one phase run carries on through: at 200 steps a
#: round, enough for a screen of tens of thousands of records, and still an end.
MAX_ROUNDS = 1000


def _run_through_step_bounds(service) -> dict[str, Any]:
    """Run the current phase until it ends, not until the orchestrator's step bound.

    The orchestrator returns after ``max_steps`` actions with the review still
    running. Taking that as the end of the phase stopped a 2,700-record screen
    after about 125 records, with no error and nothing left running. The same
    mistake was fixed for the unattended runner in ``automation.py``; the Run
    button needs it too. A gate, a reviewer's pause or stop, or any other end
    of the run ends it here as before.
    """
    for _ in range(MAX_ROUNDS):
        service.orchestrator.run(until_phase_boundary=True)
        state = service._state()
        control = (state.get(StateKey.EXECUTION_CONTROL) or {}).get("state")
        if not getattr(service.orchestrator, "paused_at_step_bound", False) or state.get(StateKey.PENDING_GATE) \
                or control in {"pause_requested", "stop_requested", "paused", "stopped"}:
            return state
    return service._state()


def start_phase(service, key: str) -> dict[str, Any]:
    """Run one phase in the background, so the workspace stays responsive.

    ``run_phase`` used to serve the panel's Run button directly, which ran the
    whole phase inside one HTTP request. On a screen of six thousand records
    the browser gave up on the request minutes in, the header showed nothing
    running because no run thread existed, and the reviewer read a working
    review as a stopped one. Refusals are still immediate and the same; the
    work itself happens on the run thread the header knows how to show.
    """
    _runnable_phase(service, key)
    from kherad.domain.execution import ExecutionPolicy
    if not ExecutionPolicy.from_state(service._state()).step_by_step:
        # "Exactly this phase" is step-by-step's meaning. In a review that runs
        # on by itself, a phase's Run stopped at its own completion -- or at the
        # next phase's, unresolved -- and a reviewer who had reserved only the
        # final approval had to press Run again for extraction, again for risk
        # of bias, again for synthesis. It starts the run the Run agents button
        # does: on through every checkpoint the policy leaves to the agents.
        from kherad.application.automation import run_unattended

        def carry_on() -> None:
            # The note a step-by-step run left ("also completed ...") describes
            # that run; kept, it would be read as this one's.
            service._last_phase_run = None
            run_unattended(service)
        return service._launch_thread(carry_on)
    return service._launch_thread(lambda: run_phase(service, key))


def run(service) -> dict[str, Any]:
    if service.orchestrator is None:
        raise RuntimeError("automatic running is not set up for this review")
    from kherad.domain.execution import ExecutionPolicy
    with service._exclusive():
        # In step-by-step mode a run resumes the current phase only — after a
        # decision, the rest of that phase — and never the next one.
        step = ExecutionPolicy.from_state(service._state()).step_by_step
        return service.orchestrator.run(until_phase_boundary=step)

def start_run(service) -> dict[str, Any]:
    """Run the orchestrator in the background so the UI stays responsive."""
    if service.orchestrator is None:
        raise RuntimeError("automatic running is not set up for this review")
    control = service.execution_control() or {}
    if control and service._spent_control():
        service._write_control(None, "phase_resumed", {"phase": control["phase"], "from": "completed under a pause"})
    elif control:
        raise RuntimeError(f"{control['phase']} is {control['state'].replace('_', ' ')}; resume, re-run or reset it first")
    return service._launch_run()

def _launch_run(service) -> dict[str, Any]:
    if service.orchestrator is None:
        raise RuntimeError("automatic running is not set up for this review")
    state = service._state()
    if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
        raise RuntimeError(f"the review is {status_label(state.get('status')).lower()}; resolve what it is waiting for first")
    from kherad.application.service.controls import resume_lookahead
    resume_lookahead(service)   # a pause or a stop halted it; a run is going again

    def whole_run() -> None:
        # The button means "run until something needs me". A bare
        # orchestrator run stops at every process gate — search complete,
        # screening complete, extraction complete … — so a review set to
        # run unattended still asked for a click at each of them. The
        # runner resolves the gates the policy leaves to the agents and
        # stops at a checkpoint that is a person's; in step-by-step mode
        # the button runs exactly the phase that is next.
        from kherad.application.automation import run_unattended
        from kherad.domain.execution import ExecutionPolicy
        policy = ExecutionPolicy.from_state(service._state())
        if policy.step_by_step:
            nxt = service.phases().get("next_action") or {}
            if nxt.get("action") == "RUN":
                service.run_phase(nxt["phase"])
        else:
            run_unattended(service)

    return service._launch_thread(whole_run)


def _launch_thread(service, work) -> dict[str, Any]:
    """Run ``work`` on the one run thread, which is what the header reports.

    Whatever runs here counts as the agents working: ``agent_running`` is true
    for its duration, mutations from other requests are refused rather than
    queued -- except a full text the reviewer gives one report, which is queued
    and attached between actions -- and a pause or stop requested meanwhile is
    settled when it ends.
    """
    if service.agent_running:
        return {"started": False, "reason": "already running"}
    if not service._lock.acquire(timeout=service.lock_timeout):
        raise RuntimeError("the review is busy with another operation; try again in a moment")
    try:
        if service.agent_running:
            return {"started": False, "reason": "already running"}
        service._run_error = None
        service._run_closed = False
        service._run_started_at = utc_now()

        from kherad.application.service.uploads import apply_queued_uploads
        if service.orchestrator is not None:
            # A full text a reviewer gives one report mid-run is attached here,
            # between actions, on this thread (``uploads._queue_for_run``).
            service.orchestrator.between_actions = lambda: apply_queued_uploads(service)

        def target() -> None:
            try:
                work()
            except Exception as exc:  # surfaced through /api/overview
                service._run_error = f"{type(exc).__name__}: {exc}"
                # And in the log, with where it was raised: the overview keeps
                # one line until the next run starts, and the log is what is
                # read when a reviewer reports that a run did nothing.
                logger.exception("run failed review_id=%s", service.review_id)
            finally:
                try:
                    service._finalise_control()
                except Exception as exc:  # never let a bookkeeping failure hide the run's outcome
                    service._run_error = service._run_error or f"{type(exc).__name__}: {exc}"
                # What was queued after the last action is attached now, and the
                # run is closed under the same lock a request queues under: an
                # upload either lands before this pass, or finds the run over
                # and attaches directly. None is left waiting for a run.
                with service._queue_lock:
                    try:
                        apply_queued_uploads(service)
                    except Exception:
                        logger.exception("queued uploads not applied review_id=%s", service.review_id)
                    service._run_closed = True

        service._run_thread = threading.Thread(target=target, name="kherad-run", daemon=True)
        service._run_thread.start()
        return {"started": True}
    finally:
        service._lock.release()
