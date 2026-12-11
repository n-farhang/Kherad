from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_event_id(review_id: str, kind: str) -> str:
    """A collision-free event id.

    Deriving it from a count of existing events is not safe: two concurrent
    requests read the same count and the second insert violates the UNIQUE
    constraint, which would abort a human decision that had already been made.
    """
    return f"{review_id}:{kind}:{uuid.uuid4().hex[:12]}"


#: The shape of an event's ``output_json``. Bumped only when that shape
#: changes in a way a reader has to know about; every row written before it
#: existed is version 1.
SCHEMA_VERSION = 1


def schema_version(output: dict[str, Any] | None) -> int:
    """Which version of the event shape ``output`` is.

    Defaults to 1 for the rows written before the field existed -- 4,406 of
    them on this machine alone -- so no review needs migrating.
    """
    try:
        return int((output or {}).get("schema_version", SCHEMA_VERSION))
    except (TypeError, ValueError):
        return SCHEMA_VERSION


def merge_state_update(current: dict[str, Any], update: dict[str, Any] | None) -> dict[str, Any]:
    """Apply a state update in place and return it.

    Top-level values are replaced, except when both the existing value and the
    update are dictionaries: those are merged one level deep so tools can emit
    per-record deltas (``{"screening": {record_key: payload}}``) instead of
    re-serialising every previous decision into each provenance event.
    A key whose update value is ``None`` is stored as ``None`` (not merged).
    """
    for key, value in (update or {}).items():
        existing = current.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            current[key] = {**existing, **value}
        else:
            current[key] = value
    return current


