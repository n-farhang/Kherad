"""The review's store: one SQLite file, a materialised state document, and an append-only ledger.

Persistence is infrastructure. What a state document *means* is the domain's
(kherad.domain.state); how it is written -- the write lock, the transaction
held across the read, the WAL -- is here."""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from kherad.domain.derivations.summary import event_targets
from kherad.domain.state import SCHEMA_VERSION, merge_state_update, utc_now
from kherad.infrastructure.store.connection import UnitOfWork

logger = logging.getLogger(__name__)


class ReviewStateStore:
    """SQLite-backed state and append-only event ledger.

    State is a materialized view; the event table is the audit source of truth.

    Durability and concurrency
    --------------------------
    The connection runs in autocommit mode and every write goes through
    :meth:`transaction`, which opens ``BEGIN IMMEDIATE``.  That matters because
    every write here is a read-modify-write of the state document: without a
    write lock taken *before* the read, two writers (two threads, or a ``serve``
    process alongside a CLI run) both read the same state and the second commit
    silently discards the first one's update.  ``BEGIN IMMEDIATE`` serialises
    them, and ``busy_timeout`` makes the loser wait instead of failing.

    :meth:`transaction` nests, so a caller can make several events — a human
    decision and the state it applies, or an import and its provenance — commit
    as one unit that cannot be observed or recovered half-applied.
    """

    def __init__(self, path: str | Path, *, timeout: float = 30.0) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: no implicit transactions, so the explicit
        # BEGIN IMMEDIATE in transaction() is the only transaction boundary.
        self.connection = sqlite3.connect(self.path, check_same_thread=False,
                                          timeout=timeout, isolation_level=None)
        #: Shared with anything else writing through this connection, so a
        #: repository's write joins the store's transaction rather than
        #: opening a second one SQLite would refuse.
        self._unit = UnitOfWork.for_connection(self.connection)
        self._lock = self._unit._lock
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
        if self.path != ":memory:":
            self.connection.execute("PRAGMA journal_mode = WAL")
        # A provenance ledger must survive a power loss, not just a crash.
        self.connection.execute("PRAGMA synchronous = FULL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                review_id TEXT PRIMARY KEY,
                config_version INTEGER NOT NULL,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS provenance_events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                review_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                agent TEXT,
                action TEXT NOT NULL,
                tool TEXT,
                input_json TEXT NOT NULL,
                output_json TEXT NOT NULL,
                model_version TEXT,
                prompt_version TEXT,
                source_references_json TEXT NOT NULL,
                decision_json TEXT,
                confidence REAL,
                uncertainty TEXT,
                parent_event TEXT,
                human_review_json TEXT
            );
            CREATE INDEX IF NOT EXISTS provenance_events_review
                ON provenance_events (review_id, sequence);
            """
        )

    # ------------------------------------------------------------ transactions
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialise a read-modify-write and commit it as one unit.

        Delegated to the connection's :class:`~kherad.infrastructure.store.UnitOfWork`, which
        the search repository shares: two objects writing through one
        connection have to agree about whose transaction it is.
        """
        with self._unit.transaction() as connection:
            yield connection

    @property
    def in_transaction(self) -> bool:
        return self._unit.in_transaction

    @property
    def unit_of_work(self) -> UnitOfWork:
        """For anything else that writes through this connection."""
        return self._unit

    def create(self, review_id: str, config_version: int, initial_state: dict[str, Any]) -> None:
        with self.transaction() as connection:
            connection.execute(
                "INSERT INTO reviews VALUES (?, ?, ?, ?)",
                (review_id, config_version, json.dumps(initial_state, sort_keys=True), utc_now()),
            )
            connection.execute(
                """INSERT INTO provenance_events
                (event_id, review_id, timestamp, action, input_json, output_json,
                 source_references_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"{review_id}:initial", review_id, utc_now(), "review_created", "{}",
                    json.dumps({"state_update": initial_state, "schema_version": SCHEMA_VERSION},
                               sort_keys=True), "[]",
                ),
            )

    def get_state(self, review_id: str) -> dict[str, Any]:
        with self._lock:
            row = self.connection.execute("SELECT state_json FROM reviews WHERE review_id = ?", (review_id,)).fetchone()
        if row is None:
            raise KeyError(f"review not found: {review_id}")
        state: dict[str, Any] = json.loads(row["state_json"])
        return state

    def record_event(
        self,
        review_id: str,
        *,
        event_id: str,
        action: str,
        agent: str | None = None,
        tool: str | None = None,
        input: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        state_update: dict[str, Any] | None = None,
        model_version: str | None = None,
        prompt_version: str | None = None,
        source_references: list[str] | None = None,
        decision: dict[str, Any] | None = None,
        confidence: float | None = None,
        uncertainty: str | None = None,
        parent_event: str | None = None,
        human_review: dict[str, Any] | None = None,
    ) -> None:
        with self.transaction() as connection:
            # Read inside the write transaction: BEGIN IMMEDIATE already holds
            # the write lock, so no other writer can slip between read and write.
            current = self.get_state(review_id)
            merge_state_update(current, state_update)
            # The ledger must carry exactly what was applied. Reconstruction replays
            # output["state_update"], while the state was updated from the
            # state_update argument — two channels that agree only if every caller
            # remembers to fill both. One that filled only the second left a state
            # the ledger could not reproduce, and the completion audit then refused
            # a review that had done nothing wrong. Recorded here, once, for all.
            if state_update:
                output = dict(output or {})
                if output.get("state_update") != state_update:
                    output["state_update"] = state_update
            # Stamped on every event from here on. A row without it was written
            # before this existed and is version 1 by definition, which is what
            # ``schema_version`` returns for one -- so nothing has to migrate and
            # a later change to the shape of an event has somewhere to say so.
            output = {**(output or {}), "schema_version": SCHEMA_VERSION}
            timestamp = utc_now()
            logger.info("state transition review_id=%s action=%s state_update_keys=%s",
                        review_id, action, sorted((state_update or {}).keys()))
            connection.execute(
                """INSERT INTO provenance_events
                (event_id, review_id, timestamp, agent, action, tool, input_json, output_json,
                 model_version, prompt_version, source_references_json, decision_json,
                 confidence, uncertainty, parent_event, human_review_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event_id, review_id, timestamp, agent, action, tool,
                    json.dumps(input or {}, sort_keys=True), json.dumps(output or {}, sort_keys=True),
                    model_version, prompt_version, json.dumps(source_references or []),
                    json.dumps(decision) if decision is not None else None, confidence,
                    uncertainty, parent_event, json.dumps(human_review) if human_review else None,
                ),
            )
            connection.execute(
                "UPDATE reviews SET state_json = ?, updated_at = ? WHERE review_id = ?",
                (json.dumps(current, sort_keys=True), timestamp, review_id),
            )

    def events(self, review_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        """The ledger, oldest first. ``limit`` returns only the newest N.

        The workspace polls derived state every few seconds while agents work, and
        the derivations only ever look at the tail (the last failure, the last
        agent step). Loading and JSON-decoding an entire review's ledger on every
        poll is linear in the review's whole history; a bounded tail is not.
        """
        with self._lock:
            if limit is None:
                rows = self.connection.execute(
                    "SELECT * FROM provenance_events WHERE review_id = ? ORDER BY sequence", (review_id,)
                ).fetchall()
            else:
                rows = list(reversed(self.connection.execute(
                    "SELECT * FROM provenance_events WHERE review_id = ? ORDER BY sequence DESC LIMIT ?",
                    (review_id, int(limit))
                ).fetchall()))
        return [dict(row) for row in rows]

    def timeline(self, review_id: str) -> list[dict[str, Any]]:
        """Every event's time, action and actor, and the item and phase it names; nothing else.

        ``record_key`` is the record or report the event is about: screening
        names a ``record_key``, the full-text actions a ``report_id``.

        What timing needs from the whole ledger, without decoding a single
        payload: SQLite reads the two input fields itself, so this stays cheap
        enough for the workspace to call on every poll.
        """
        with self._lock:
            rows = self.connection.execute(
                "SELECT sequence, timestamp, action, agent, tool, "
                "COALESCE(json_extract(input_json, '$.record_key'), "
                "json_extract(input_json, '$.report_id')) AS record_key, "
                "json_extract(input_json, '$.phase') AS phase, "
                "json_extract(input_json, '$.downstream_invalidated') AS cascades "
                "FROM provenance_events WHERE review_id = ? ORDER BY sequence", (review_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def updated_at(self, review_id: str) -> str | None:
        """When the review's state was last written, or None if it has no row."""
        with self._lock:
            row = self.connection.execute(
                "SELECT updated_at FROM reviews WHERE review_id = ?", (review_id,)).fetchone()
        return row[0] if row else None

    def event_count(self, review_id: str) -> int:
        with self._lock:
            row = self.connection.execute(
                "SELECT COUNT(*) FROM provenance_events WHERE review_id = ?", (review_id,)).fetchone()
        return int(row[0])

    def reconstruct_state(self, review_id: str) -> dict[str, Any]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT output_json FROM provenance_events WHERE review_id = ? ORDER BY sequence", (review_id,)
            ).fetchall()
        state: dict[str, Any] = {}
        for row in rows:
            output = json.loads(row["output_json"])
            merge_state_update(state, output.get("state_update", {}))
        return state

    def event(self, review_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT * FROM provenance_events WHERE review_id = ? AND event_id = ?", (review_id, event_id)
            ).fetchone()
        return dict(row) if row else None

    def events_for_target(self, review_id: str, target_id: str) -> list[dict[str, Any]]:
        """Events about ``target_id``: named in their input or as a ``record://`` reference.

        The rule is the domain's (``event_targets``), the same one that links
        an event to its record wherever events are listed.
        """
        matches = []
        for event in self.events(review_id):
            inputs = json.loads(event["input_json"]) if event.get("input_json") else {}
            references = json.loads(event["source_references_json"]) if event.get("source_references_json") else []
            if target_id in event_targets(inputs, references):
                matches.append(event)
        return matches

    def backup(self, destination: str | Path) -> Path:
        """Write a consistent copy of the whole review to ``destination``.

        In WAL mode the newest commits live in the ``-wal`` sidecar until a
        checkpoint folds them in, so copying ``review.sqlite3`` on its own — the
        obvious way to back a review up — silently leaves out the most recent
        decisions. This takes the copy through SQLite so it is consistent and
        complete, and safe to run while the workspace is serving.
        """
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with sqlite3.connect(target) as copy:
                self.connection.backup(copy)
        return target

    def close(self) -> None:
        with self._lock:
            self.connection.close()
            self._unit.forget()
