"""Every review in one place, and nothing shared between them.

The store, the orchestrator and the workspace service have always been per
review: one directory, one database, one provenance ledger, one set of agents.
What was missing was anything above them — the server bound to a single review at
start-up, so a second review meant a second process on a second port, and there
was no way to see what reviews existed at all.

This is that layer and deliberately little else. It finds reviews on disk, builds
a service for one when it is first asked for, and keeps them apart: a service is
constructed from its own review's database and never sees another's. Isolation is
not enforced here so much as inherited — there is no shared state to leak,
because the layer below never had any.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from kherad.application.service import HumanReviewService
from kherad.domain.derivations import run_state
from kherad.domain.errors import Busy, InvalidRequest, NotFound
from kherad.domain.execution import ExecutionPolicy
from kherad.domain.state import new_event_id, utc_now
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.store import ReviewStateStore

#: The file that makes a directory a review rather than a directory.
STATE_FILE = "review.sqlite3"
#: How long an answer about where the local models are loaded is reused.
PLACEMENT_SECONDS = 20.0
logger = logging.getLogger(__name__)


#: What a review created here runs under until its protocol says otherwise.
DEFAULT_EXECUTION_POLICY = {"mode": "automated", "human_checkpoints": []}


@dataclass
class ReviewRegistry:
    """The reviews under one data directory, and a service for each on demand."""

    data_dir: Path
    reviewer: str
    orchestrator_builder: Callable[[str, ReviewStateStore], Any] | None = None
    adapters: dict[str, Any] | None = None
    phase: str = "screening"
    #: Lists the models the local endpoint serves (``infrastructure.providers.local_models``).
    #: Set by the running workspace only, so a test or a script never touches the network.
    model_lister: Callable[[], list[str] | None] | None = None
    #: Asks each self-hosted server (Ollama, 9router) whether it is up and what it
    #: serves (``infrastructure.providers.endpoint_states``). Same rule: the
    #: running workspace only.
    endpoint_prober: Callable[[], dict[str, Any]] | None = None
    #: Asks the local model server which loaded models are not on a GPU
    #: (``infrastructure.providers.local_models_on_cpu``). The running workspace
    #: only; asked at most once in ``PLACEMENT_SECONDS``, because the overview
    #: that shows it is polled every few seconds by every open page.
    placement_prober: Callable[[], list[dict[str, Any]] | None] | None = None
    _placement: tuple[float, list[dict[str, Any]] | None] | None = field(default=None, repr=False)
    #: The workspace's accounts, handed to every review's service.
    accounts: Any | None = None
    _services: dict[str, HumanReviewService] = field(default_factory=dict, repr=False)
    #: The server answers each request on its own thread, and the dashboard asks
    #: for every review at once. Without this two first requests for a review
    #: each built a service, with its own connection and orchestrator.
    _services_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)

    # ------------------------------------------------------------------ listing
    def ids(self) -> list[str]:
        if not self.data_dir.is_dir():
            return []
        return sorted(p.name for p in self.data_dir.iterdir()
                      if p.is_dir() and (p / STATE_FILE).is_file())

    def summary(self, review_id: str) -> dict[str, Any]:
        """Enough to render one row of the dashboard, and no more.

        Deliberately cheap: a dashboard that derives every review's full PRISMA
        flow to draw a list would get slower with every review the user has ever
        made, which is exactly when a dashboard matters.
        """
        service = self.service(review_id)
        state = service.store.get_state(review_id)
        config = state.get(StateKey.REVIEW_CONFIG) or {}
        screening = state.get(Phase.SCREENING.collection) or {}
        decided = sum(1 for item in screening.values()
                      if item.get(StateKey.HUMAN_FINAL_DECISION) or item.get(StateKey.AUTOMATED_FINAL_DECISION))
        return {
            "review_id": review_id,
            "title": config.get("title") or review_id,
            "research_question": config.get("research_question") or "",
            "status": state.get("status") or "unknown",
            # Not the status: a review whose workflow is under way reads "running"
            # there whether or not anything is.
            "run_state": run_state(state.get("status"), (state.get(StateKey.EXECUTION_CONTROL) or {}).get("state"),
                                   service.agent_running),
            "archived": bool(state.get("archived")),
            "execution_mode": ExecutionPolicy.from_config(config).mode,
            "unattended": ExecutionPolicy.from_config(config).automated,
            "records": len(state.get(StateKey.RECORDS) or {}),
            "screened": len(screening),
            "decided": decided,
            "awaiting_you": len(pending_for(state)),
            # Through the store, under its lock: a query on the shared connection
            # beside another request's failed with "bad parameter or other API
            # misuse" and a NoneType where the row should have been.
            "updated_at": service.store.updated_at(review_id) or "",
        }

    def listing(self, include_archived: bool = False) -> list[dict[str, Any]]:
        rows = [self.summary(review_id) for review_id in self.ids()]
        if not include_archived:
            rows = [row for row in rows if not row["archived"]]
        return sorted(rows, key=lambda row: row["updated_at"], reverse=True)

    # ------------------------------------------------------------------ access
    def service(self, review_id: str) -> HumanReviewService:
        """The service for one review, built once and reused.

        Cached because each holds an open SQLite connection and a composed
        orchestrator; rebuilding per request would reopen the database and
        recompose the agents on every poll.
        """
        with self._services_lock:
            if review_id not in self._services:
                self._services[review_id] = self._build_service(review_id)
            return self._services[review_id]

    def models_on_cpu(self) -> list[dict[str, Any]] | None:
        """The local models loaded off the GPU, asked at most once in ``PLACEMENT_SECONDS``; None if unknown."""
        if self.placement_prober is None:
            return None
        now = time.monotonic()
        if self._placement is not None and now - self._placement[0] < PLACEMENT_SECONDS:
            return self._placement[1]
        before = self._placement[1] if self._placement else None
        found = self.placement_prober()
        self._placement = (now, found)
        if found and found != before:
            # Said in the log as well as on the page: nothing fails on a CPU, it is only slow.
            logger.warning("local model not on the GPU: %s -- every model call will be slow; "
                           "restart the model server (sudo systemctl restart ollama) and check `ollama ps`",
                           ", ".join(f"{m['model']} ({m['gpu_percent']}% on GPU)" for m in found))
        return found

    def _build_service(self, review_id: str) -> HumanReviewService:
        database = self.data_dir / review_id / STATE_FILE
        if not database.is_file():
            raise NotFound(f"no review named {review_id!r}")
        store = ReviewStateStore(database)
        build = self.orchestrator_builder
        orchestrator = build(review_id, store) if build else None
        service = HumanReviewService(
            store, review_id, self.reviewer, orchestrator, self.phase, self.adapters,
            orchestrator_factory=(lambda: build(review_id, store)) if build else None)
        service.installed_models = self.model_lister
        service.models_on_cpu = self.models_on_cpu
        service.endpoint_states = self.endpoint_prober
        service.accounts = self.accounts
        return service

    # ------------------------------------------------------------------ writing
    def create(self, protocol: dict[str, Any], review_id: str | None = None,
               template: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start a new review. Its directory is its isolation.

        With a saved protocol template, the review starts from its question,
        criteria and search, and its first event says which template that was.
        The template is read before anything is created, so a bad file leaves
        no half-made review behind.
        """
        from kherad.domain.config import ReviewConfig, initial_state
        from kherad.domain.protocol_template import read_template

        if template is not None:
            try:
                fields, _ = read_template(template)
            except ValueError as exc:
                raise InvalidRequest(str(exc)) from exc
            # A title typed for the new review wins over the one the template carries.
            protocol = {**protocol, **fields, **({"title": protocol["title"]} if protocol.get("title") else {})}

        review_id = (review_id or protocol.get("review_id")
                     or f"review-{uuid.uuid4().hex[:8]}").strip()
        if not review_id or "/" in review_id or review_id.startswith("."):
            raise InvalidRequest("a review id cannot be empty, contain '/', or start with '.'")
        root = self.data_dir / review_id
        if (root / STATE_FILE).exists():
            raise InvalidRequest(f"a review named {review_id!r} already exists")
        protocol = {**protocol, "review_id": review_id}
        protocol.setdefault("version", 1)
        if protocol.get("synthesis_strategy"):
            # Stored in the one form the synthesis reads, as an update would store it: a time
            # window written as "3 to <5 years" in a protocol is parsed here, not at synthesis.
            from kherad.application.policy import normalise_synthesis_strategy
            try:
                protocol["synthesis_strategy"] = normalise_synthesis_strategy(protocol["synthesis_strategy"])
            except ValueError as exc:
                raise InvalidRequest(str(exc)) from exc
        config = ReviewConfig(**protocol)
        root.mkdir(parents=True, exist_ok=True)
        (root / "artifacts").mkdir(exist_ok=True)
        store = ReviewStateStore(root / STATE_FILE)
        store.create(review_id, config.version, initial_state(config, review_id))
        config.save(root / "config.json")
        store.close()
        if not (protocol.get("execution_policy") or "human_required" in (protocol.get("screening_policy") or {})):
            # A new review runs fully automated unless its protocol says otherwise:
            # written out explicitly, so the policy is a recorded choice the
            # reviewer can change on Protocol & criteria, never a reading of absent
            # settings. Older reviews without one keep the meaning they always had.
            self.service(review_id).update_configuration({"execution_policy": dict(DEFAULT_EXECUTION_POLICY)})
        if template is not None:
            imported = {**template, "protocol": {**template["protocol"], "title": config.title}}
            self.service(review_id).import_protocol(imported)
        return self.summary(review_id)

    #: Where a deleted review's own account of itself is kept. The review's data
    #: goes; the fact that it existed and was deleted does not, because a review
    #: that vanishes without trace is indistinguishable from one that was never
    #: run, and a research record has to be able to tell those apart.
    TOMBSTONE_FILE = "_deleted.jsonl"

    def delete(self, review_id: str, *, confirmation: str, note: str = "") -> dict[str, Any]:
        """Delete a review's data permanently. Irreversible, and guarded.

        Two things stand between a click and the loss. The caller has to name the
        review exactly, which no accidental double-press can do, and a review the
        agents are working on is refused outright: killing a run mid-write is how
        a store ends up holding half an action. Stop the run, then delete.
        """
        import json as _json
        import shutil
        if review_id not in self.ids():
            raise NotFound(f"no such review: {review_id}")
        if confirmation != review_id:
            raise InvalidRequest("type the review's id exactly to confirm deletion; "
                             f"expected {review_id!r}")
        if not note.strip():
            raise InvalidRequest("say why this review is being deleted; it is the only thing that survives it")
        service = self.service(review_id)
        if service.agent_running:
            raise Busy("the agents are running on this review; stop the run before deleting it")
        summary = self.summary(review_id)
        state = service.store.get_state(review_id) or {}
        tombstone = {
            "review_id": review_id, "title": summary.get("title"),
            "research_question": summary.get("research_question"),
            "deleted_at": utc_now(), "deleted_by": self.reviewer, "note": note.strip(),
            "status_at_deletion": summary.get("status"),
            "records": len(state.get(StateKey.RECORDS) or {}),
            "screening_decisions": len(state.get(Phase.SCREENING.collection) or {}),
            "eligibility_decisions": len(state.get(Phase.ELIGIBILITY.collection) or {}),
            "extractions": len(state.get(Phase.EXTRACTION.collection) or {}),
            "events": service.store.event_count(review_id),
        }
        # The tombstone is written before anything is removed: a crash between the
        # two must leave a record of an intended deletion, never a silent gap.
        path = self.data_dir / self.TOMBSTONE_FILE
        with path.open("a", encoding="utf-8") as handle:
            handle.write(_json.dumps(tombstone, sort_keys=True) + "\n")
        # Close the connection and drop the cached service first, so nothing holds
        # an open handle to files that are about to stop existing.
        with self._services_lock:
            try:
                service.store.close()
            except Exception:
                pass
            self._services.pop(review_id, None)
        shutil.rmtree(self.data_dir / review_id)
        return {"deleted": review_id, "tombstone": tombstone,
                "remaining": [item["review_id"] for item in self.listing(include_archived=True)]}

    def deleted(self) -> list[dict[str, Any]]:
        """Reviews that were deleted, from the tombstone log."""
        import json as _json
        path = self.data_dir / self.TOMBSTONE_FILE
        if not path.is_file():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(_json.loads(line))
                except ValueError:
                    continue
        return rows[::-1]

    def set_archived(self, review_id: str, archived: bool, note: str = "") -> dict[str, Any]:
        """Archiving hides a review from the dashboard. It deletes nothing.

        Recorded as an event in the review's own ledger rather than in a file
        beside it, so a review always carries its own history of being put away
        and taken out again.
        """
        service = self.service(review_id)
        service.store.record_event(
            review_id, event_id=new_event_id(review_id, "archive"), agent="human",
            action="review_archived" if archived else "review_restored",
            input={"note": note}, state_update={"archived": bool(archived),
                                                "archived_at": utc_now() if archived else None},
            human_review={"reviewer": self.reviewer})
        return self.summary(review_id)


def pending_for(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Open checkpoints in one review, without building its whole workflow view."""
    return [item for item in (state.get(StateKey.HUMAN_REVIEW_QUEUE) or [])
            if item.get("status") == "open"]
