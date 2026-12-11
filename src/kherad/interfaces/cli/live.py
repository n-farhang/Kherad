"""Run the supervisor: keep advancing the review on its own clock."""
from __future__ import annotations

import argparse
import os
import signal
import threading
from collections.abc import Callable
from pathlib import Path

from kherad.application import HumanReviewService
from kherad.application.composition import public_adapters
from kherad.application.supervisor import ReviewSupervisor, SupervisorConfig
from kherad.infrastructure.heartbeat import Heartbeat
from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.cli import build_orchestrator, paths, warn_if_placeholders


def stopper(stop: threading.Event, leave: Callable[[int], None] = os._exit) -> Callable[..., None]:
    """What a stop signal does: the first asks, the second leaves.

    The supervisor looks at ``stop`` only between ticks, and a tick runs to the
    next decision that needs a person -- the whole of screening, which on a slow
    local model is hours. "Ctrl-C to stop" was then untrue for all of them. A
    second signal ends the process where it stands: every action is committed
    in its own transaction, so the one in flight is rolled back and the review
    resumes from the last one recorded.
    """
    def handle(*_: object) -> None:
        if stop.is_set():
            print("stopped now; the step in progress was not recorded and will run again", flush=True)
            leave(130)
            return
        stop.set()
        print("  stopping after the step in progress, which a slow model can hold for minutes. "
              "Ctrl-C again stops now; nothing recorded is lost.", flush=True)
    return handle


def cmd_live(args: argparse.Namespace) -> None:
    """Run the review continuously until it finishes or the process is stopped.

    Safe to run beside ``serve``: both go through ``ReviewStateStore``, whose
    writes hold the lock across the read, so the supervisor and a reviewer in the
    browser cannot overwrite one another.
    """
    _, database = paths(Path(args.data_dir), args.review_id)
    if not database.exists():
        raise SystemExit(f"review not found: {database} (run init first)")
    store = ReviewStateStore(database)
    orchestrator = build_orchestrator(args, store)
    if orchestrator is None:
        raise SystemExit("--no-agent leaves nothing to supervise")
    service = HumanReviewService(store, args.review_id, args.reviewer, orchestrator, "screening", public_adapters())
    config = SupervisorConfig(active_poll_seconds=args.poll, waiting_poll_seconds=args.idle_poll)
    # What lets the workspace page say this process is advancing the review.
    heartbeat = Heartbeat(database.parent, args.reviewer,
                          current_action=lambda: getattr(orchestrator, "current_action", None))
    supervisor = ReviewSupervisor(service, config=config, on_work=heartbeat.set_working,
                                  on_change=lambda tick: print(f"  {tick.status}: {tick.reason}", flush=True))
    stop = threading.Event()
    for name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stopper(stop))
    print(f"supervising {args.review_id} · evaluators: {orchestrator.model_version}", flush=True)
    warn_if_placeholders(orchestrator)
    print(f"  polling every {args.poll:g}s while working, {args.idle_poll:g}s while waiting on you; Ctrl-C to stop (twice to stop mid-step)",
          flush=True)
    heartbeat.start()
    try:
        tick = supervisor.run_forever(stop)
    finally:
        heartbeat.stop()
    print(f"stopped · status={tick.status} · {tick.reason}", flush=True)
    raise SystemExit(0)
