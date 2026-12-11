"""Golden snapshots of the derivations, so a refactor cannot change an answer.

The refactor moves state readers and derivation code between modules for
several phases. Nothing in the existing suite would notice if one of those
moves changed what a researcher sees, because the suite tests behaviour a
piece at a time and these functions are the composition of all of it.

So: drive a real review, then record what the five researcher-facing
derivations say about it. A later run of the same review must say exactly the
same thing.

The source is the **demo** review (``examples/research_demo_review.py``):
small, offline and deterministic, so every clone rebuilds it from scratch and
compares. The real reviews on a machine (``local_sources``) are read by
``tests/domain/test_contracts.py`` to round-trip their ledgers; their derivations are
not snapshotted, because a snapshot of one machine's review guards nothing on
another.

A ledger cannot be trimmed to make a small fixture: the final state is the
fold of every event, so a prefix of the events is a different review. That is
why the outputs are snapshotted and the inputs are not.

Regenerate deliberately, never to make a red test green:

    python tests/golden/make_fixtures.py
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kherad.agents.search.repository import SearchRepository
from kherad.application.orchestration.table import phase_table
from kherad.domain.derivations import (
    derive_prisma_counts,
    derive_workflow,
    pending_actions,
    record_pipeline_status,
)
from kherad.infrastructure.store import ReviewStateStore

HERE = Path(__file__).resolve().parent

#: The build and switches the demo is recorded as running under. The real ones
#: name this checkout's commit, whether its tree is edited, and this machine's
#: Python and OS -- none of which is the code under test, and one of which (an
#: edited tree) adds a line to the PRISMA report's missing fields.
FIXED_CODE = {"kherad_version": "golden", "git_commit": "golden", "git_dirty": False,
              "python": "golden", "platform": "golden"}
FIXED_SWITCHES = {"agentic": False, "ocr": None, "automated_search": True}


def fixed_environment() -> Any:
    from unittest.mock import patch

    from kherad.infrastructure import environment
    return patch.multiple(environment, code_identity=lambda: FIXED_CODE, switches=lambda: FIXED_SWITCHES)

#: How many per-record statuses are written out in full. The rest are covered
#: by a digest over all of them.
RECORD_SAMPLE = 150


def digest(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

#: Values that differ between two runs of the same review and say nothing
#: about the derivation: when it ran, which uuid an event got, which temporary
#: directory the artifacts landed in.
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
TEMP_PATH = re.compile(r"^(/tmp|/var/folders)/[^\s]*$")

#: Identifiers minted per run. Matched by name rather than by shape: a batch id
#: is twelve hex characters, and so is plenty of legitimate content.
MINTED = {"batch_id", "batch_ids", "run_id", "updates_batch", "event_id", "parent_event"}

#: What a "timing" block measures from the ledger's clock: how long this
#: machine took to run the demo. Timestamps are whole seconds and the demo's
#: steps take less than one, so an item counts as timed only when two events
#: happen to straddle a tick -- which made /api/phases differ on some runs.
#: The arithmetic is tests/application/test_phase_timing.py's to check; here only the
#: block's shape is recorded.
CLOCK = {"spent_s", "remaining_s", "per_item_s", "items_timed", "needed"}

#: Answers that describe the machine, not the code: which credentials are
#: configured, which retrieval routes those credentials unlock, whether a .env
#: file exists. CI has none of them and this developer has several.
ENVIRONMENT = {"env_file_present", "present", "routes_active", "retrieval_routes"}


def normalise(value: Any) -> Any:
    """Replace what varies between runs, keep everything that does not."""
    if isinstance(value, dict):
        out = {}
        for k, v in sorted(value.items()):
            if k in ENVIRONMENT:
                out[k] = "<env>"
            elif k in MINTED and v:
                out[k] = "<id>" if isinstance(v, str) else ["<id>" for _ in v]
            elif k == "timing" and isinstance(v, dict):
                out[k] = {tk: "<clock>" if tk in CLOCK else normalise(tv) for tk, tv in sorted(v.items())}
            else:
                out[k] = normalise(v)
        return out
    if isinstance(value, list):
        return [normalise(v) for v in value]
    if isinstance(value, str):
        if TIMESTAMP.match(value):
            return "<timestamp>"
        if UUID.match(value):
            return "<uuid>"
        if TEMP_PATH.match(value):
            return "<tmp>/" + Path(value).name
        return value
    return value


def repository_counts(store: ReviewStateStore) -> dict[str, int]:
    """What the service passes to the derivations, rebuilt the same way."""
    try:
        repository = SearchRepository(store.connection)
        counts = {"records": repository.count_records(), "occurrences": repository.count_occurrences()}
        counts.update(repository.identification_summary())
        return counts
    except Exception:
        return {}


def snapshot(store: ReviewStateStore, review_id: str) -> dict[str, Any]:
    """Every researcher-facing derivation for one review, normalised."""
    state = store.get_state(review_id)
    events = store.events(review_id)
    counts = repository_counts(store)

    workflow = derive_workflow(state, events, counts, event_count=store.event_count(review_id))
    records = state.get("records") or {}
    keys = sorted(records)
    statuses = {key: normalise(record_pipeline_status(state, key)) for key in keys}
    return {
        "review_id": review_id,
        "event_count": store.event_count(review_id),
        "record_count": len(records),
        # Recorded, not asserted. A phase reset removes entries from the
        # materialized state, and merge_state_update cannot express a removal,
        # so replay reconstructs a review that was reset with its pre-reset
        # decisions still in place. True for a review that was never reset.
        "replays_to_the_same_state": store.reconstruct_state(review_id) == state,
        "workflow": normalise(workflow),
        "prisma": normalise(derive_prisma_counts(state, counts)),
        "phase_table": normalise(phase_table(state, workflow)),
        "pending_actions": normalise(pending_actions(state)),
        # Every record is covered by the digest; the first RECORD_SAMPLE are
        # written out as well, so a failure names what changed instead of only
        # that something did. A review of 3,641 records would otherwise be two
        # megabytes of near-identical dictionaries.
        "records_digest": digest(statuses),
        "records": {key: statuses[key] for key in keys[:RECORD_SAMPLE]},
    }


def build_demo(data_dir: Path) -> tuple[Any, str]:
    """Drive the offline demo review to completion in ``data_dir``.

    Shared with tests that need a real ledger rather than a derived snapshot.
    """
    sys.path.insert(0, str(ROOT / "examples"))
    import research_demo_review as demo  # noqa: E402  (path set above)

    store, _root = demo.build_review(data_dir)
    review_id = "demo-readmission-review"
    with fixed_environment():
        orchestrator = demo.build_default_orchestrator(review_id, store)
        service = demo.HumanReviewService(
            store, review_id, "demo-reviewer", orchestrator,
            adapters={"pubmed": demo.OfflineAdapter(demo.RECORDS)},
            orchestrator_factory=lambda: demo.build_default_orchestrator(review_id, store),
        )
        demo.drive(service, None, lambda *_: None)
    return store, review_id


def demo_snapshot() -> dict[str, Any]:
    """Build the offline demo review from scratch and snapshot it."""
    data_dir = Path(tempfile.mkdtemp(prefix="kherad-golden-"))
    try:
        return snapshot(*build_demo(data_dir))
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


def local_sources() -> dict[str, Path]:
    """Real reviews that live on this machine and cannot be committed."""
    found: dict[str, Path] = {}
    for path in sorted((ROOT / "backups").glob("*.sqlite3")):
        found[f"backup-{path.stem}"] = path
    reviews = ROOT / "data" / "reviews"
    if reviews.is_dir():
        for directory in sorted(reviews.iterdir()):
            database = directory / "review.sqlite3"
            if database.is_file():
                found[f"review-{directory.name}"] = database
    return found


def write(name: str, payload: dict[str, Any]) -> Path:
    target = HERE / f"{name}.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def main() -> None:
    written = [write("demo", demo_snapshot())]
    written.extend(write_http(http_snapshots()))
    for target in written:
        print(f"wrote {target.relative_to(ROOT)}  ({target.stat().st_size} bytes)")



# --------------------------------------------------------------------------
# HTTP snapshots
#
# Phase 9 rewrites the request layer and Phase 4 moves every method behind it.
# What a GET returns is the contract the UI is written against, so it is
# recorded route by route: the status and the whole body.
# --------------------------------------------------------------------------

HTTP = HERE / "http"

#: Every GET route in section 9 of docs/TECHNICAL_ARCHITECTURE.md, with the
#: query-string variants the UI actually issues. ``{record}`` and ``{event}``
#: are filled from the demo review.
GET_ROUTES = [
    "/api/overview",
    "/api/queue",
    "/api/queue?phase=screening",
    "/api/queue?phase=eligibility",
    "/api/status",
    "/api/phases",
    "/api/config",
    "/api/prisma",
    "/api/credentials",
    "/api/study-links",
    "/api/search-batches",
    "/api/sources",
    "/api/synthesis/tables",
    "/api/risk-of-bias/tables",
    "/api/records",
    "/api/records?stage=screening",
    "/api/records?decision=include",
    "/api/records?q=readmission",
    "/api/records/{record}",
    "/api/provenance/{record}",
    "/api/document/{record}",
    "/api/events",
    "/api/events?limit=5",
    "/api/events?kind=decision",
    "/api/events?stage=screening",
    "/api/events/{event}",
    # Registry routes: the demo server is a single-review server, so these
    # record what a single-review server says, which is also a contract.
    "/api/reviews",
    "/api/reviews/deleted",
    # Not JSON. Recorded by digest, which is what phase 10 needs to not break.
    "/",
    "/static/js/main.js",
    "/static/js/pages/screening.js",
    "/static/styles.css",
    "/static/js/polling.js",
]


def slug(route: str) -> str:
    cleaned = route.strip("/").replace("/", "_").replace("?", "__").replace("=", "-").replace("&", "_")
    return cleaned or "root"


def http_snapshots() -> dict[str, dict[str, Any]]:
    """Serve the demo review and record every GET."""
    with fixed_environment():
        return _http_snapshots()


def _http_snapshots() -> dict[str, dict[str, Any]]:
    import threading
    import urllib.request
    from urllib.error import HTTPError

    sys.path.insert(0, str(ROOT / "examples"))
    import research_demo_review as demo  # noqa: E402  (path set above)

    from kherad.interfaces.http import create_server

    data_dir = Path(tempfile.mkdtemp(prefix="kherad-golden-http-"))
    try:
        store, _root = demo.build_review(data_dir)
        review_id = "demo-readmission-review"
        orchestrator = demo.build_default_orchestrator(review_id, store)
        service = demo.HumanReviewService(
            store, review_id, "demo-reviewer", orchestrator,
            adapters={"pubmed": demo.OfflineAdapter(demo.RECORDS)},
            orchestrator_factory=lambda: demo.build_default_orchestrator(review_id, store),
        )
        demo.drive(service, None, lambda *_: None)

        state = store.get_state(review_id)
        record = sorted(state.get("records") or {})[0]
        events = store.events(review_id)
        event = events[0]["event_id"] if events else "none"

        server = create_server(service, port=0)
        port = server.server_address[1]
        token = server.auth_token
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            snapshots: dict[str, dict[str, Any]] = {}
            for route in GET_ROUTES:
                path = route.format(record=urllib.parse.quote(record, safe=""), event=event)
                request = urllib.request.Request(
                    f"http://127.0.0.1:{port}{path}",
                    headers={"Authorization": f"Bearer {token}"},
                )
                try:
                    with urllib.request.urlopen(request) as response:
                        status, body, content_type = response.status, response.read(), response.headers.get("Content-Type", "")
                except HTTPError as exc:
                    status, body, content_type = exc.code, exc.read(), exc.headers.get("Content-Type", "")
                entry: dict[str, Any] = {"route": route, "status": status, "content_type": content_type}
                if content_type.startswith("application/json"):
                    entry["body"] = normalise(json.loads(body or b"null"))
                else:
                    entry["body_sha256"] = digest(body.decode("utf-8", "replace"))
                    entry["body_bytes"] = len(body)
                snapshots[slug(route)] = entry
            return snapshots
        finally:
            server.shutdown()
            server.server_close()
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


def write_http(snapshots: dict[str, dict[str, Any]]) -> list[Path]:
    HTTP.mkdir(parents=True, exist_ok=True)
    for stale in HTTP.glob("*.json"):
        stale.unlink()
    written = []
    for name, entry in sorted(snapshots.items()):
        target = HTTP / f"{name}.json"
        target.write_text(json.dumps(entry, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written.append(target)
    return written

if __name__ == "__main__":
    main()
