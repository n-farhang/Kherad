"""One transaction per connection, however many objects share it.

Both the state store and the search repository write through the same SQLite
connection, and both used to manage transactions for themselves -- the store
with a depth counter, the repository with an ``outer_transaction`` flag it
passed to a ``_commit`` helper in every method. Two mechanisms for one
invariant is one too many: the rule is *never end a transaction you did not
open*, and it was enforced by remembering to.

:class:`UnitOfWork` owns it instead. It is keyed by connection, so an object
handed a connection someone else is already writing through joins that work
rather than starting a second one -- which SQLite would refuse.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)

#: One unit of work per connection. Weak, so closing a store lets it go.
_UNITS: dict[int, "UnitOfWork"] = {}
_UNITS_LOCK = threading.Lock()


class UnitOfWork:
    """The write lock, the transaction depth, and the connection they guard."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self._lock = threading.RLock()
        self._depth = 0

    @classmethod
    def for_connection(cls, connection: sqlite3.Connection) -> "UnitOfWork":
        """The unit of work for this connection, creating it once.

        Shared rather than per-object: a repository constructed on a store's
        connection must join the store's transaction, not open a second one.
        """
        with _UNITS_LOCK:
            unit = _UNITS.get(id(connection))
            if unit is None or unit.connection is not connection:
                unit = cls(connection)
                _UNITS[id(connection)] = unit
            return unit

    @property
    def in_transaction(self) -> bool:
        return self._depth > 0

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialise a read-modify-write and commit it as one unit.

        ``BEGIN IMMEDIATE`` before the read, not after: without the write lock
        held across the read, two writers each read the same state and the
        second commit discards the first's decision.

        Reentrant. Nested uses join the outermost transaction, so a caller can
        compose several writes into one unit that cannot be observed
        half-applied.
        """
        with self._lock:
            outermost = self._depth == 0
            if outermost:
                self.connection.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self.connection
            except BaseException:
                self._depth -= 1
                if outermost:
                    # Leaving a transaction open would hold the write lock and
                    # let the next successful commit publish a partial write.
                    try:
                        self.connection.execute("ROLLBACK")
                    except sqlite3.Error:  # already rolled back by SQLite
                        logger.debug("rollback on an already-closed transaction", exc_info=True)
                raise
            else:
                self._depth -= 1
                if outermost:
                    self.connection.execute("COMMIT")

    def forget(self) -> None:
        """Drop the registry entry when the connection is closed."""
        with _UNITS_LOCK:
            _UNITS.pop(id(self.connection), None)
