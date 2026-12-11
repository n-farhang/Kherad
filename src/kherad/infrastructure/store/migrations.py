"""Schema changes an existing review needs, applied once and recorded.

A migration used to be a shape check: read PRAGMA table_info, notice a
missing column, act. That works until two migrations disagree about what
"already applied" looks like, and it re-reads the schema of every review on
every construction of a repository -- which the workspace does on every
poll.

The schema_version table records what has run. It is additive: a review that
predates it is version 0, and every migration below is written to be safe to
run on a database that has already had it applied, because that is what
every existing review on disk has had.
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
from typing import Callable

logger = logging.getLogger(__name__)

_VERSION_TABLE = """CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL, name TEXT NOT NULL
)"""


def _batches_migration(connection: sqlite3.Connection, hand_search_sources: frozenset[str]) -> None:
    """Give an existing review's occurrences a batch, without losing any.

    The old occurrence table was keyed ``(record_key, source, query)``, so
    running the same query again wrote nothing at all: the second search
    left no trace, and the review could not say when a record was found the
    second time. Rebuilding the table is the only way to change that key.
    Existing rows are grouped into one synthesised batch per distinct
    (source, query, searched_at), which is exactly the information the old
    schema retained.
    """
    batch_columns = {row[1] for row in connection.execute("PRAGMA table_info(search_batches)")}
    if batch_columns and "retrieved" not in batch_columns:
        connection.execute("ALTER TABLE search_batches ADD COLUMN retrieved INTEGER")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(database_occurrences)")}
    if "batch_id" in columns:
        return
    rows = connection.execute(
        "SELECT record_key, source, query, searched_at, rank, raw_identifier FROM database_occurrences"
    ).fetchall()
    groups: dict[tuple[str, str, str], str] = {}
    for _, source, query, searched_at, _, _ in rows:
        key = (source, query, searched_at)
        if key not in groups:
            groups[key] = "legacy-" + hashlib.sha256("|".join(key).encode()).hexdigest()[:12]
    connection.execute(
        "CREATE TABLE database_occurrences_v2 ("
        "record_key TEXT NOT NULL, source TEXT NOT NULL, query TEXT NOT NULL, "
        "searched_at TEXT NOT NULL, rank INTEGER NOT NULL, raw_identifier TEXT, "
        "batch_id TEXT NOT NULL DEFAULT '', PRIMARY KEY (record_key, batch_id, source))")
    for record_key, source, query, searched_at, rank, raw in rows:
        connection.execute(
            "INSERT OR IGNORE INTO database_occurrences_v2 VALUES (?, ?, ?, ?, ?, ?, ?)",
            (record_key, source, query, searched_at, rank, raw, groups[(source, query, searched_at)]))
    connection.execute("DROP TABLE database_occurrences")
    connection.execute("ALTER TABLE database_occurrences_v2 RENAME TO database_occurrences")
    for seq, ((source, query, searched_at), batch_id) in enumerate(
            sorted(groups.items(), key=lambda item: (item[0][2], item[0][0])), 1):
        connection.execute(
            "INSERT OR IGNORE INTO search_batches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (batch_id, seq, None,
             "manual" if source in hand_search_sources else "systematic",
             "legacy", source, query, searched_at, None, None, None,
             "recorded before searches were kept as batches", None, "completed", None, searched_at, None))


#: In order. A version is applied once and recorded; the name is for a reader
#: of the table, not for the code.
MIGRATIONS: list[tuple[int, str, Callable[..., None]]] = [
    (1, "occurrences keyed by batch", _batches_migration),
]


def current_version(connection: sqlite3.Connection) -> int:
    connection.execute(_VERSION_TABLE)
    row = connection.execute("SELECT MAX(version) FROM schema_version").fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def migrate(connection: sqlite3.Connection, hand_search_sources: frozenset[str]) -> int:
    """Apply what this database has not had, and record that it has.

    Returns the version it is now at. Idempotent: called on every repository
    construction, and the workspace constructs one per review per poll.
    """
    version = current_version(connection)
    for number, name, apply in MIGRATIONS:
        if number <= version:
            continue
        apply(connection, hand_search_sources)
        connection.execute(
            "INSERT OR REPLACE INTO schema_version VALUES (?, datetime('now'), ?)", (number, name))
        logger.info("applied schema migration %d (%s)", number, name)
        version = number
    return version
