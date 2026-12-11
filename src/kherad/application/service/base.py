"""The service's own machinery: what it holds, and how it guards a mutation.

Everything a use-case module needs from the service and nothing about any
particular use case. The lock discipline lives here because it is the same
for every mutation: refuse rather than queue behind a running agent, and
never wait forever.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from kherad.agents.search.repository import SearchRepository
from kherad.application.policy import _phase_for_target, undecided_records
from kherad.domain.errors import Busy
from kherad.domain.state import new_event_id
from kherad.domain.state.keys import Gate, Phase, StateKey
from kherad.infrastructure.store import ReviewStateStore

logger = logging.getLogger(__name__)


@dataclass
class ServiceBase:
    """The state, the orchestrator, the lock, and the derived reads they need."""

    store: ReviewStateStore
    review_id: str
    #: The reviewer of record when no session has chosen a name: the one the
    #: server was started with. ``reviewer`` is what decisions are attributed
    #: to, and it is this unless a request is being served for a named reviewer.
    default_reviewer: str
    orchestrator: Any | None = None
    phase: str = "screening"
    adapters: dict[str, Any] | None = None
    # How to rebuild the orchestrator when the reviewer edits the protocol. The
    # agents are composed from the protocol at construction — criteria, sources,
    # search strategy, models — so without this an edit is saved, shown back, and
    # then ignored by the agents until the workspace is restarted.
    orchestrator_factory: Callable[[], Any] | None = None
    lock_timeout: float = 30.0
    #: The workspace's accounts (``infrastructure.accounts.AccountStore``), so
    #: the reviewers a protocol names can be checked against them; None where
    #: the workspace has none, and in a script.
    accounts: Any | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _run_thread: threading.Thread | None = field(default=None, repr=False)
    _run_error: str | None = field(default=None, repr=False)
    _repository_cache: SearchRepository | None = field(default=None, repr=False)
    _repository_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _acting: threading.local = field(default_factory=threading.local, repr=False)
    #: Orders queuing a full text for the run against the run's last pass over
    #: the queue, so nothing is queued after it (``uploads.apply_queued_uploads``).
    _queue_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    #: Set by the run thread once that last pass is done: from then on the run
    #: is over for every purpose, though its thread takes a moment to exit.
    _run_closed: bool = field(default=False, repr=False)

    @property
    def reviewer(self) -> str:
        """Who this request's decisions are attributed to."""
        return getattr(self._acting, "name", None) or self.default_reviewer

    @property
    def reviewer_chosen(self) -> bool:
        return getattr(self._acting, "name", None) is not None

    @contextmanager
    def acting_as(self, name: str | None) -> Iterator[None]:
        """Serve the rest of this request as the named reviewer.

        Per thread, because the HTTP server handles requests on threads and two
        reviewers' requests may be in flight at once; the run thread never
        enters this and so always acts as the default reviewer.
        """
        previous = getattr(self._acting, "name", None)
        self._acting.name = name
        try:
            yield
        finally:
            self._acting.name = previous

    # ------------------------------------------------------------ helpers
    def _state(self) -> dict[str, Any]:
        return self.store.get_state(self.review_id)

    def _repository(self) -> SearchRepository:
        """One repository per service, created once.

        Constructing it runs its schema statements on the store's shared
        connection.  ``/api/overview`` is polled every few seconds while agents
        work, so building a new one per request kept issuing writes into
        whatever transaction the run thread had open.
        """
        with self._repository_lock:
            if self._repository_cache is None:
                self._repository_cache = SearchRepository(self.store.connection)
            return self._repository_cache

    def _repository_counts(self) -> dict[str, int]:
        try:
            repository = self._repository()
            counts = {"records": repository.count_records(), "occurrences": repository.count_occurrences()}
            # How each record entered the review. Carried alongside the totals so
            # PRISMA can report database and hand searching separately, which it
            # must: a review that found studies by hand is saying something about
            # the reach of its query that a single "identified" number hides.
            counts.update(repository.identification_summary())
            return counts
        except sqlite3.OperationalError as exc:  # repository tables may not exist for hand-built states
            logger.warning("search repository unreadable review_id=%s: %s", self.review_id, exc)
            return {}

    def _active_phase(self, state: dict[str, Any]) -> str:
        """Which record-decision collection the queue should list.

        An open evidence checkpoint names its phase outright.  Otherwise the
        phase that still has undecided records is the one the reviewer has work
        in — falling straight through to eligibility labelled the queue with a
        phase the review had already left whenever screening was finished and
        the open checkpoint belonged to a later stage.
        """
        for item in state.get(StateKey.HUMAN_REVIEW_QUEUE, []) or []:
            if item.get("status") == "open" and item.get("gate") == Gate.EVIDENCE_HUMAN_REVIEW:
                return _phase_for_target((item.get("input") or {}).get("target"))
        for phase, key in (("eligibility", Phase.ELIGIBILITY.collection), ("screening", Phase.SCREENING.collection)):
            if undecided_records(state, key):
                return phase
        if state.get(Phase.ELIGIBILITY.collection) and state.get(StateKey.SCREENING_COMPLETE):
            return "eligibility"
        return self.phase

    @property
    def agent_running(self) -> bool:
        return bool(self._run_thread and self._run_thread.is_alive() and not self._run_closed)

    def _busy(self) -> bool:
        """Whether a mutation must be refused because the agents are running.

        The run thread itself is exempt: the unattended runner it executes goes
        through the same service methods a person would, and refusing the run
        its own steps would stop an automated review at its first gate.
        """
        return self.agent_running and threading.current_thread() is not self._run_thread

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        """Serialise a mutation, refusing rather than queueing behind a run.

        The background run holds this lock for its whole duration, so a plain
        ``with self._lock`` made every mutating request block until the agent
        finished — the reviewer saw a hung page instead of "the agent is
        running". Check first, then acquire with a bound so a request can never
        wait forever on a stuck operation.
        """
        if self._busy():
            raise Busy("the agent is currently running; wait for it to pause")
        if not self._lock.acquire(timeout=self.lock_timeout):
            raise Busy("the review is busy with another operation; try again in a moment")
        try:
            yield
        finally:
            self._lock.release()

    def _event_id(self, kind: str) -> str:
        return new_event_id(self.review_id, kind)
