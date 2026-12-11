from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from typing import Any, Iterable

from kherad.agents.search.models import BibliographicRecord
from kherad.domain.services import DOI_RESOLVER
from kherad.domain.state import utc_now
from kherad.infrastructure.store import UnitOfWork
from kherad.infrastructure.store.migrations import migrate


def normalize_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (value or "").lower())).strip()


def normalize_doi(value: str | None) -> str | None:
    """The DOI as a record is keyed by. Control characters are removed: they are
    invisible, and one kept here becomes part of the record's key everywhere."""
    if not value:
        return None
    value = re.sub(r"[\x00-\x1f\x7f]", "", value)
    return value.lower().strip().removeprefix(DOI_RESOLVER).removeprefix("doi:") or None


def record_key(record: BibliographicRecord) -> str:
    identity = normalize_doi(record.doi) or record.pmid or record.identifiers.get("pmcid")
    if identity:
        return identity.lower()
    raw = "|".join([normalize_text(record.title), normalize_text(record.authors[0] if record.authors else ""), record.publication_date or ""])
    return "bib:" + hashlib.sha256(raw.encode()).hexdigest()[:24]


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS bibliographic_records (
        record_key TEXT PRIMARY KEY, record_json TEXT NOT NULL, created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS database_occurrences (
        record_key TEXT NOT NULL, source TEXT NOT NULL, query TEXT NOT NULL,
        searched_at TEXT NOT NULL, rank INTEGER NOT NULL, raw_identifier TEXT,
        batch_id TEXT NOT NULL DEFAULT '',
        -- One row per (record, search, database). The source belongs in the key
        -- because PRISMA counts a paper found in two databases twice under
        -- "records identified"; the batch belongs in it because a search run
        -- again months later found the paper again, and that is a fact about
        -- the review's search, not a no-op.
        PRIMARY KEY (record_key, batch_id, source)
    )""",
    # One row per search performed on this review: a database query, a file
    # import, or a record found by hand. Batches are append-only. A search
    # repeated months later is a new batch, not a rewrite of the old one, which
    # is what makes a review updatable without losing what it already knows.
    """CREATE TABLE IF NOT EXISTS search_batches (
        batch_id TEXT PRIMARY KEY, seq INTEGER NOT NULL, run_id TEXT,
        kind TEXT NOT NULL, method TEXT NOT NULL, source TEXT NOT NULL, query TEXT NOT NULL,
        searched_at TEXT NOT NULL, date_from TEXT, date_to TEXT, config_json TEXT,
        note TEXT, updates_batch TEXT, status TEXT NOT NULL, error TEXT, created_at TEXT NOT NULL,
        retrieved INTEGER
    )""",
    """CREATE TABLE IF NOT EXISTS deduplication_decisions (
        record_key TEXT NOT NULL, matched_key TEXT NOT NULL, method TEXT NOT NULL,
        confidence REAL NOT NULL, ambiguous INTEGER NOT NULL, human_required INTEGER NOT NULL,
        reason TEXT NOT NULL, created_at TEXT NOT NULL
    )""",
)


class SearchRepository:
    """Bibliographic records and their database occurrences.

    This usually shares the connection with :class:`ReviewStateStore`, so it
    must never end a transaction it did not start: an import writes records
    here and its provenance event there, and the two have to commit together
    or the records exist with nothing in the ledger accounting for them.
    Every write therefore commits only when it opened the transaction itself,
    and the schema is created with ``execute`` rather than ``executescript``,
    which would issue an implicit COMMIT of whatever was in flight.

    Every statement, reads included, runs under the connection's lock. The
    server answers each request on its own thread and the orchestrator runs on
    another, all on this one connection; a query beside a locked store write
    fails with "bad parameter or other API misuse". A read iterates its cursor
    inside the lock, since the rows are fetched as the loop advances.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        #: Shared with whatever else writes through this connection -- the
        #: state store, usually. Each method that writes more than one row
        #: opens it, and a caller already inside one joins rather than nests,
        #: so a search folded into a review is one transaction, not twenty.
        self._unit = UnitOfWork.for_connection(connection)
        #: The store's lock when the connection is the store's: one per connection.
        self._lock = self._unit._lock
        with self._unit.transaction():
            for statement in _SCHEMA:
                self.connection.execute(statement)
            migrate(self.connection, self.HAND_SEARCH_SOURCES)

    # ------------------------------------------------------------- migration

    # ---------------------------------------------------------------- batches
    def next_batch_seq(self) -> int:
        with self._lock:
            row = self.connection.execute("SELECT COALESCE(MAX(seq), 0) FROM search_batches").fetchone()
        return int(row[0]) + 1

    def open_batch(self, *, kind: str, method: str, source: str, query: str,
                   searched_at: str | None = None, run_id: str | None = None,
                   date_from: str | None = None, date_to: str | None = None,
                   config: dict[str, Any] | None = None, note: str | None = None,
                   updates_batch: str | None = None) -> str:
        """Record that a search is being performed, and return its batch id."""
        if kind not in {"systematic", "manual"}:
            raise ValueError("a search batch is either systematic or manual")
        timestamp = searched_at or utc_now()
        batch_id = uuid.uuid4().hex[:12]
        # One transaction: two batches opened at once must not read the same seq.
        with self._unit.transaction():
            self.connection.execute(
                "INSERT INTO search_batches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_id, self.next_batch_seq(), run_id, kind, method, source, query, timestamp,
                 date_from, date_to, json.dumps(config or {}, sort_keys=True), note, updates_batch,
                 "running", None, utc_now(), None))
        return batch_id

    def close_batch(self, batch_id: str, *, status: str = "completed", error: str | None = None,
                    retrieved: int | None = None) -> None:
        """A batch ends completed or failed. A failed one is kept: an attempt that
        found nothing is part of the search's account of itself.

        ``retrieved`` is how many references the search returned, which is not
        the same as how many rows it wrote: a database that returns the same
        paper twice returned two references and the review gained one.
        """
        with self._lock:
            self.connection.execute("UPDATE search_batches SET status = ?, error = ?, retrieved = ? WHERE batch_id = ?",
                                    (status, error, retrieved, batch_id))

    def _batch_rows(self) -> list[dict[str, Any]]:
        columns = ("batch_id", "seq", "run_id", "kind", "method", "source", "query", "searched_at",
                   "date_from", "date_to", "config_json", "note", "updates_batch", "status", "error",
                   "created_at", "retrieved")
        with self._lock:
            return [dict(zip(columns, row)) for row in self.connection.execute(
                f"SELECT {', '.join(columns)} FROM search_batches ORDER BY seq")]

    def batches(self) -> list[dict[str, Any]]:
        """Every search performed on this review, oldest first, with what it found.

        ``new_records`` is derived rather than stored: a record is new in the
        first batch that retrieved it, and that stays true however many times a
        later search finds it again.
        """
        with self._lock:      # the batches and their occurrences from one moment
            rows = self._batch_rows()
            occurrences = self.connection.execute(
                "SELECT record_key, batch_id FROM database_occurrences").fetchall()
        order = {row["batch_id"]: row["seq"] for row in rows}
        first: dict[str, tuple[int, str]] = {}
        retrieved: dict[str, int] = {}
        for record_key, batch_id in occurrences:
            retrieved[batch_id] = retrieved.get(batch_id, 0) + 1
            seq = order.get(batch_id, 0)
            if record_key not in first or seq < first[record_key][0]:
                first[record_key] = (seq, batch_id)
        new_counts: dict[str, int] = {}
        for _, (_, batch_id) in first.items():
            new_counts[batch_id] = new_counts.get(batch_id, 0) + 1
        for row in rows:
            row["config"] = json.loads(row.pop("config_json") or "{}")
            row["occurrences"] = retrieved.get(row["batch_id"], 0)
            if row["retrieved"] is None:            # legacy batches: the rows are all we know
                row["retrieved"] = row["occurrences"]
            row["new_records"] = new_counts.get(row["batch_id"], 0)
            row["already_known"] = max(0, row["retrieved"] - row["new_records"])
        return rows

    def batches_for(self, record_key: str) -> list[dict[str, Any]]:
        """Which searches retrieved this record — the answer to "how was it found"."""
        with self._lock:
            by_id = {row["batch_id"]: row for row in self._batch_rows()}
            occurrences = self.connection.execute(
                "SELECT batch_id, searched_at, rank FROM database_occurrences WHERE record_key = ?",
                (record_key,)).fetchall()
        found = []
        for batch_id, searched_at, rank in occurrences:
            batch = dict(by_id.get(batch_id) or {"batch_id": batch_id, "seq": 0, "source": "?", "query": "?"})
            batch.pop("config_json", None)
            found.append({**batch, "searched_at": searched_at, "rank": rank})
        return sorted(found, key=lambda item: item.get("seq") or 0)

    def keys_for_batches(self, batch_ids: list[str]) -> list[str]:
        if not batch_ids:
            return []
        placeholders = ",".join("?" * len(batch_ids))
        with self._lock:
            return [row[0] for row in self.connection.execute(
                f"SELECT DISTINCT record_key FROM database_occurrences WHERE batch_id IN ({placeholders})",
                tuple(batch_ids))]

    def introduced_by_batch(self) -> dict[str, list[str]]:
        """Batch id -> the records it was the first search to retrieve."""
        with self._lock:
            order = {row["batch_id"]: row["seq"] for row in self._batch_rows()}
            occurrences = self.connection.execute(
                "SELECT record_key, batch_id FROM database_occurrences").fetchall()
        first: dict[str, tuple[int, str]] = {}
        for record_key, batch_id in occurrences:
            seq = order.get(batch_id, 0)
            if record_key not in first or seq < first[record_key][0]:
                first[record_key] = (seq, batch_id)
        introduced: dict[str, list[str]] = {}
        for record_key, (_, batch_id) in first.items():
            introduced.setdefault(batch_id, []).append(record_key)
        return {batch_id: sorted(keys) for batch_id, keys in introduced.items()}

    def first_batch_of(self, record_key: str) -> str | None:
        """The batch that introduced this record, or None if it has no occurrence."""
        found = self.batches_for(record_key)
        return found[0]["batch_id"] if found else None

    def ingest(self, records: Iterable[BibliographicRecord], query: str, searched_at: str | None = None,
               *, batch_id: str | None = None) -> dict[str, Any]:
        """Fold retrieved records into the pool as one batch.

        A record already in the pool is *not* re-created: its canonical entry
        and everything attached to it downstream stay exactly as they are. What
        the batch adds is an occurrence — this search, on this date, also found
        this paper — so a repeat search enriches the record's provenance instead
        of resetting it.
        """
        with self._unit.transaction():
            timestamp = searched_at or utc_now()
            if batch_id is None:
                batch_id = self.open_batch(kind="systematic", method="ingest", source="unspecified",
                                           query=query, searched_at=timestamp)
            new_keys: list[str] = []
            known_keys: list[str] = []
            seen: set[tuple[str, str]] = set()
            pooled: set[str] = set()
            within_batch_duplicates = retrieved = 0
            for rank, record in enumerate(records, 1):
                retrieved += 1
                key = record_key(record)
                # The same paper returned twice by one database in one search is one
                # retrieval; returned by two databases it is two, and PRISMA counts
                # both. Either way the pool holds one record.
                if (key, record.source) in seen:
                    within_batch_duplicates += 1
                    continue
                seen.add((key, record.source))
                existing = self.connection.execute("SELECT 1 FROM bibliographic_records WHERE record_key=?", (key,)).fetchone()
                if existing is None:
                    self.connection.execute("INSERT INTO bibliographic_records VALUES (?, ?, ?)", (key, json.dumps(record.__dict__, sort_keys=True), timestamp))
                    new_keys.append(key)
                elif key not in pooled:
                    known_keys.append(key)
                pooled.add(key)
                self.connection.execute(
                    "INSERT OR IGNORE INTO database_occurrences VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (key, record.source, query, timestamp, rank, next(iter(record.identifiers.values()), None), batch_id),
                )
            return {"new_records": len(new_keys), "occurrences": len(seen), "retrieved": retrieved,
                    "known_records": len(known_keys), "within_batch_duplicates": within_batch_duplicates,
                    "new_keys": new_keys, "known_keys": known_keys, "batch_id": batch_id}

    def deterministic_deduplicate(self, *, ambiguity_threshold: float = 0.85) -> list[dict[str, object]]:
        with self._unit.transaction():
            rows = self.connection.execute("SELECT record_key, record_json FROM bibliographic_records").fetchall()
            decisions: list[dict[str, object]] = []
            seen: dict[str, str] = {}
            for key, raw in rows:
                record = json.loads(raw)
                identity = (record.get("doi") or record.get("pmid") or record.get("identifiers", {}).get("pmcid") or "").lower()
                method = "identifier" if identity else "record_key"
                matched = seen.get(identity) if identity else None
                if identity and matched:
                    decisions.append({"record_key": key, "matched_key": matched, "method": method, "confidence": 1.0, "ambiguous": False, "human_required": False, "reason": f"matching {identity}"})
                elif identity:
                    seen[identity] = key
            now = utc_now()
            for decision in decisions:
                self.connection.execute(
                    "INSERT INTO deduplication_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (decision["record_key"], decision["matched_key"], decision["method"],
                     float(decision["confidence"]), int(decision["ambiguous"]), int(decision["human_required"]),
                     decision["reason"], now),
                )
            return decisions

    def occurrences_for(self, record_key: str) -> list[dict[str, object]]:
        """Every database occurrence recorded for one record, oldest first."""
        with self._lock:
            rows = self.connection.execute(
                "SELECT record_key, source, query, searched_at, rank, raw_identifier "
                "FROM database_occurrences WHERE record_key = ? ORDER BY searched_at, source",
                (record_key,)).fetchall()
        columns = ("record_key", "source", "query", "searched_at", "rank", "raw_identifier")
        return [dict(zip(columns, row)) for row in rows]

    #: Sources whose records were found by a person rather than by running a query
    #: against a database. PRISMA 2020 counts these separately, and the distinction
    #: is not cosmetic: a review that found three of its included studies by hand
    #: is telling the reader something about the sensitivity of its search.
    HAND_SEARCH_SOURCES = frozenset({"hand_search", "citation_chasing", "other_method"})

    def occurrences_by_source(self) -> dict[str, int]:
        """How many occurrences each source contributed, newest-agnostic."""
        with self._lock:
            return {source: int(count) for source, count in self.connection.execute(
                "SELECT source, COUNT(*) FROM database_occurrences GROUP BY source ORDER BY source")}

    def unique_records_by_source(self) -> dict[str, int]:
        """Distinct records each source contributed, counting a record once per source.

        A record found in two databases counts under both: that is what PRISMA's
        "records identified from each database" means, and it is why identified
        exceeds unique.
        """
        with self._lock:
            return {source: int(count) for source, count in self.connection.execute(
                "SELECT source, COUNT(DISTINCT record_key) FROM database_occurrences "
                "GROUP BY source ORDER BY source")}

    def identification_summary(self) -> dict[str, Any]:
        """The identification half of a PRISMA flow diagram, from the occurrences.

        Kept here rather than derived in the workflow because the occurrence table
        is the only place that knows how a record entered the review; anything
        computed further downstream is reconstructing it from something lossier.
        """
        with self._lock:      # every count from one moment, so they add up
            return self._identification_summary()

    def _identification_summary(self) -> dict[str, Any]:
        by_source = self.occurrences_by_source()
        hand = {k: v for k, v in by_source.items() if k in self.HAND_SEARCH_SOURCES}
        databases = {k: v for k, v in by_source.items() if k not in self.HAND_SEARCH_SOURCES}
        keys_by_method = {}
        for method, sources in (("databases", databases), ("hand_search", hand)):
            if not sources:
                keys_by_method[method] = 0
                continue
            placeholders = ",".join("?" * len(sources))
            keys_by_method[method] = int(self.connection.execute(
                f"SELECT COUNT(DISTINCT record_key) FROM database_occurrences WHERE source IN ({placeholders})",
                tuple(sources)).fetchone()[0])
        # Records every occurrence of which came by another method: PRISMA 2020 puts
        # them in a column of their own, so the flow needs to know which they are,
        # not only how many. One also found by a database search is a database record.
        other_only = [row[0] for row in self.connection.execute(
            "SELECT record_key FROM database_occurrences GROUP BY record_key HAVING SUM(CASE WHEN source IN ("
            + ",".join("?" * len(self.HAND_SEARCH_SOURCES)) + ") THEN 0 ELSE 1 END) = 0 ORDER BY record_key",
            tuple(sorted(self.HAND_SEARCH_SOURCES))).fetchall()]
        return {
            "other_method_records": other_only,
            "occurrences_by_source": by_source,
            "unique_by_source": self.unique_records_by_source(),
            "identified_from_databases": sum(databases.values()),
            "identified_from_hand_search": sum(hand.values()),
            "unique_from_databases": keys_by_method["databases"],
            "unique_from_hand_search": keys_by_method["hand_search"],
            "hand_search_sources": sorted(hand),
            "database_sources": sorted(databases),
        }

    def count_records(self) -> int:
        with self._lock:
            return int(self.connection.execute("SELECT COUNT(*) FROM bibliographic_records").fetchone()[0])

    def count_occurrences(self) -> int:
        with self._lock:
            return int(self.connection.execute("SELECT COUNT(*) FROM database_occurrences").fetchone()[0])

    def records(self) -> list[tuple[str, dict]]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT record_key, record_json FROM bibliographic_records ORDER BY record_key").fetchall()
        return [(row[0], json.loads(row[1])) for row in rows]
