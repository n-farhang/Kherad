"""A live supervisor: the review advances on its own clock.

Until now the reviewer was the scheduler. Nothing moved unless someone ran a
command or pressed a button, which makes the system a batch pipeline with a
person as its trigger. The supervisor inverts that: it is a long-running process
that watches the persisted review and advances it whenever it can, so the
reviewer becomes a *participant* the system waits on rather than the clock the
system runs on.

It holds no state of its own. Everything it knows it reads from the store on
each tick, which is what lets it run beside the workspace server, survive a
restart, and pick up a decision the moment a reviewer records one in the UI.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from kherad.application import HumanReviewService
from kherad.application.automation import run_unattended
from kherad.domain.state.keys import StateKey

logger = logging.getLogger(__name__)

#: A review in one of these states will never move again on its own.
TERMINAL = frozenset({"completed"})


@dataclass(frozen=True)
class SupervisorConfig:
    """How often to look. Fast while there is work, slow while waiting on a person."""

    active_poll_seconds: float = 2.0
    waiting_poll_seconds: float = 15.0
    max_gates_per_tick: int = 50
    max_ticks: int | None = None


@dataclass(frozen=True)
class Tick:
    """What one pass of the supervisor found and did."""

    status: str
    advanced: int
    waiting_for: str | None
    reason: str
    finished: bool

    @property
    def idle(self) -> bool:
        return self.advanced == 0 and not self.finished


@dataclass
class ReviewSupervisor:
    """Advance one review continuously, without anyone asking it to."""

    service: HumanReviewService
    config: SupervisorConfig = field(default_factory=SupervisorConfig)
    on_change: Callable[[Tick], None] | None = None
    #: Told True as a pass starts advancing the review and False when it hands
    #: back: what lets another process say this one is at work.
    on_work: Callable[[bool], None] | None = None
    _signature: str | None = field(default=None, init=False, repr=False)

    # ---------------------------------------------------------------- helpers
    def _state(self) -> dict[str, Any]:
        return self.service.store.get_state(self.service.review_id)

    def _state_signature(self, state: dict[str, Any]) -> str:
        """Enough to tell whether anything actually changed since the last look."""
        return "|".join([
            str(state.get("status", "")),
            str(state.get(StateKey.PENDING_GATE) or ""),
            str(self.service.store.event_count(self.service.review_id)),
        ])

    def _announce(self, tick: Tick, state: dict[str, Any]) -> None:
        """Report only transitions. A supervisor that logs every poll is noise."""
        signature = self._state_signature(state)
        if signature == self._signature:
            return
        self._signature = signature
        logger.info("review_id=%s status=%s advanced=%d waiting_for=%s",
                    self.service.review_id, tick.status, tick.advanced, tick.waiting_for)
        if self.on_change is not None:
            self.on_change(tick)

    # ------------------------------------------------------------------- tick
    def tick(self) -> Tick:
        """One pass. Reads the store, advances what it can, and reports."""
        state = self._state()
        status = str(state.get("status", ""))

        if status in TERMINAL:
            tick = Tick(status, 0, None, "the review is complete", finished=True)
            self._announce(tick, state)
            return tick

        if status == "blocked":
            # Only a reviewer can clear a block, so waiting is the correct action.
            tick = Tick(status, 0, "blocked", str(state.get("last_error") or "the review is blocked"), False)
            self._announce(tick, state)
            return tick

        try:
            if self.on_work is not None:
                self.on_work(True)
            try:
                result = run_unattended(self.service, max_gates=self.config.max_gates_per_tick)
            finally:
                if self.on_work is not None:
                    self.on_work(False)
        except Exception as exc:  # a supervisor that dies on one bad tick is not live
            logger.exception("supervisor tick failed review_id=%s", self.service.review_id)
            state = self._state()
            tick = Tick(str(state.get("status", "")), 0, "error", f"{type(exc).__name__}: {exc}", False)
            self._announce(tick, state)
            return tick

        state = self._state()
        status = str(state.get("status", ""))
        finished = status in TERMINAL
        tick = Tick(status, len(result.resolved), result.stopped_at,
                    "the review is complete" if finished else result.reason, finished)
        self._announce(tick, state)
        return tick

    # -------------------------------------------------------------------- run
    def run_forever(self, stop: threading.Event | None = None) -> Tick:
        """Tick until the review finishes or someone stops the process.

        ``stop`` doubles as the timer: waiting on it means a shutdown signal
        interrupts the poll interval instead of being delayed by it.
        """
        stop = stop or threading.Event()
        ticks = 0
        tick = Tick("", 0, None, "not started", False)
        while not stop.is_set():
            tick = self.tick()
            ticks += 1
            if tick.finished:
                return tick
            if self.config.max_ticks is not None and ticks >= self.config.max_ticks:
                return tick
            delay = self.config.active_poll_seconds if tick.advanced else self.config.waiting_poll_seconds
            if stop.wait(delay):
                break
        return tick
