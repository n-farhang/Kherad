"""Citation searching from the review's included studies: preview, then import what the reviewer keeps.

The seeds are the reports included at full text, the studies whose reference
lists and citing articles PRISMA means by "citation searching"; a reviewer may
name others already in the review. Two steps, because most of a reference list
is not a study anyone would screen -- rating scales, guidelines, background
epidemiology -- and sending all of it to three screening agents costs hours
for a handful of candidates.

``preview`` asks OpenAlex, applies two mechanical filters and returns what is
left. Neither filter is a judgment: a work published outside the review's
date limits, or of a type the reviewer did not ask for (a book, an editorial,
a review), is dropped and counted by reason, never silently. The preview is
held in memory and writes nothing.

``import_selected`` then ingests the candidates the reviewer ticked, as one
manual batch counted under other methods, and a new record reopens screening
as a hand-searched one does. Candidates already in the review are recorded as
found by this method too, ticked or not, because they were. The ledger event
keeps the whole account: what was retrieved, what each filter dropped, what
the reviewer set aside and what was imported.
"""
from __future__ import annotations

import re
import uuid
from typing import Any

from kherad.agents.search.citations import OPENALEX, SOURCE, Chase, OpenAlexCitations
from kherad.agents.search.repository import record_key
from kherad.domain.publication_dates import outside
from kherad.domain.state import utc_now
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Phase

#: Reference lists, by default: citing articles of a study published this year
#: are few or none, and what there is arrives later. The card says so.
DIRECTIONS = ("backward", "forward")
DEFAULT_DIRECTIONS = ["backward"]
DIRECTION_LABEL = {"backward": "reference list", "forward": "citing articles"}
#: OpenAlex work types a reviewer can ask for. Anything else it returns -- a book,
#: a chapter, a dataset, an editorial, a letter, an erratum -- is not a study.
TYPES = {"article": "research articles", "review": "reviews", "preprint": "preprints"}
DEFAULT_TYPES = ["article"]
MAX_SEEDS = 200
LIMITS = {"max_references": (1, 2000, 500), "max_citing": (1, 2000, 200)}
PREVIEWS_KEPT = 5
_DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


def _limit(payload: dict[str, Any], name: str) -> int:
    low, high, default = LIMITS[name]
    try:
        raw = payload.get(name)
        value = default if raw is None or raw == "" else int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number") from None
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _dates(payload: dict[str, Any], state: dict[str, Any]) -> tuple[str | None, str | None]:
    """The publication window: as given, else the one the database search ran under."""
    stored = state.get("search_dates") or {}
    bounds = []
    for name, key in (("date_from", "from"), ("date_to", "to")):
        value = payload[name] if name in payload else stored.get(key)
        value = str(value or "").strip() or None
        if value and not _DATE.match(value):
            raise ValueError(f"{name} must be a date written YYYY, YYYY-MM or YYYY-MM-DD")
        bounds.append(value)
    if bounds[0] and bounds[1] and bounds[0] > bounds[1]:
        raise ValueError("date_from is after date_to")
    return bounds[0], bounds[1]


def plan(service, payload: dict[str, Any]) -> dict[str, Any]:
    """What a chase would search from and keep, validated before anything is fetched."""
    directions = list(dict.fromkeys(payload.get("directions") or DEFAULT_DIRECTIONS))
    if not directions or set(directions) - set(DIRECTIONS):
        raise ValueError(f"directions must be one or both of {list(DIRECTIONS)}")
    types = list(dict.fromkeys(payload.get("include_types") or DEFAULT_TYPES))
    if set(types) - set(TYPES):
        raise ValueError(f"include_types must be drawn from {list(TYPES)}")
    state = service._state()
    records = ReviewState(state).records()
    seeds = payload.get("seeds")
    if seeds is None:
        seeds = ReviewState(state).included(Phase.ELIGIBILITY)
        if not seeds:
            raise ValueError("no study has been included at full text yet; citation searching starts from "
                             "the included studies, or name the records to start from")
    if not isinstance(seeds, list) or not all(isinstance(s, str) for s in seeds):
        raise ValueError("seeds must be a list of record ids in this review")
    unknown = [s for s in seeds if s not in records]
    if unknown:
        raise ValueError(f"not records in this review: {', '.join(unknown[:5])}")
    if len(seeds) > MAX_SEEDS:
        raise ValueError(f"at most {MAX_SEEDS} seeds per run")
    date_from, date_to = _dates(payload, state)
    return {"seeds": {s: records[s] for s in dict.fromkeys(seeds)}, "directions": directions,
            "include_types": types, "date_from": date_from, "date_to": date_to,
            "max_references": _limit(payload, "max_references"), "max_citing": _limit(payload, "max_citing")}


def filter_reason(work_type: str | None, date: str | None, settings: dict[str, Any]) -> str | None:
    if work_type and work_type not in settings["include_types"]:
        return f"type: {work_type}"
    if outside(date, settings["date_from"], settings["date_to"]):
        return "outside the date limits"
    return None


def _label(seed: str, record: dict[str, Any]) -> str:
    title = str(record.get("title") or "").strip()
    return f"{seed} ({title[:80]})" if title else seed


def _query(chase: Chase, record: dict[str, Any]) -> str:
    """The occurrence's account of how it was found, precise enough to repeat."""
    return (f"citation searching, {DIRECTION_LABEL[chase.direction]} of {_label(chase.seed, record)}, "
            f"via OpenAlex {chase.work_id}")


def _candidates(chases: list[Chase], settings: dict[str, Any], present: set[str]) -> tuple[dict, dict]:
    """Kept candidates by record key, merged across seeds, and dropped counts by reason."""
    kept: dict[str, dict[str, Any]] = {}
    dropped: dict[str, int] = {}
    for chase in chases:
        for found in chase.candidates:
            reason = filter_reason(found.work_type, found.record.publication_date, settings)
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            key = record_key(found.record)
            entry = kept.setdefault(key, {"record": found.record, "type": found.work_type, "found_by": [],
                                          "in_review": key in present})
            entry["found_by"].append({"seed": chase.seed, "direction": chase.direction})
    return kept, dropped


def _view(key: str, entry: dict[str, Any]) -> dict[str, Any]:
    record = entry["record"]
    return {"key": key, "title": record.title, "date": record.publication_date, "type": entry["type"],
            "journal": record.journal, "doi": record.doi, "pmid": record.pmid,
            "abstract": (record.abstract or "")[:1200] or None, "found_by": entry["found_by"],
            "in_review": entry["in_review"]}


def _settings_view(settings: dict[str, Any]) -> dict[str, Any]:
    return {**{k: v for k, v in settings.items() if k != "seeds"}, "seeds": list(settings["seeds"])}


def preview(service, payload: dict[str, Any]) -> dict[str, Any]:
    settings = plan(service, payload)
    with service._exclusive():
        service._guard_records_addable(service._state())
        present = {key for key, _ in service._repository().records()}
    client = getattr(service, "citation_client", None) or OpenAlexCitations()
    chases = [c for seed, record in settings["seeds"].items()
              for c in client.chase(seed, record, settings["directions"],
                                    max_references=settings["max_references"],
                                    max_citing=settings["max_citing"])]
    kept, dropped = _candidates(chases, settings, present)
    preview_id = uuid.uuid4().hex[:12]
    previews = service.__dict__.setdefault("_citation_previews", {})
    previews[preview_id] = {"settings": settings, "chases": chases, "kept": kept, "dropped": dropped,
                            "created_at": utc_now()}
    for stale in list(previews)[:-PREVIEWS_KEPT]:
        previews.pop(stale)
    views = sorted((_view(k, e) for k, e in kept.items()), key=lambda v: (v["in_review"], v["title"].lower()))
    return {"preview_id": preview_id, "settings": _settings_view(settings),
            "retrieved": sum(len(c.candidates) for c in chases), "dropped": dropped,
            "candidates": views, "new": sum(not v["in_review"] for v in views),
            "already_in_review": sum(v["in_review"] for v in views),
            "per_seed": [{"seed": c.seed, "direction": c.direction, "available": c.available,
                          "retrieved": len(c.candidates), "capped": c.truncated, "error": c.error} for c in chases],
            "failed_seeds": sorted({c.seed for c in chases if c.error})}


def import_selected(service, payload: dict[str, Any]) -> dict[str, Any]:
    previews = service.__dict__.get("_citation_previews") or {}
    preview_id = str(payload.get("preview_id") or "")
    held = previews.get(preview_id)
    if held is None:
        raise ValueError("that preview is no longer held (the workspace may have restarted); preview again")
    selected = payload.get("selected")
    if not isinstance(selected, list) or not all(isinstance(k, str) for k in selected):
        raise ValueError("selected must be a list of candidate keys from the preview")
    unknown = sorted(set(selected) - set(held["kept"]))
    if unknown:
        raise ValueError(f"not candidates in this preview: {', '.join(unknown[:5])}")
    with service._exclusive():
        result = _ingest(service, held, set(selected))
    previews.pop(preview_id, None)
    return result


def _ingest(service, held: dict[str, Any], selected: set[str]) -> dict[str, Any]:
    settings, kept = held["settings"], held["kept"]
    state = service._state()
    service._guard_records_addable(state)
    repository = service._repository()
    before_pool = service._pool_snapshot()
    before = {key for key, _ in repository.records()}
    # Already in the review: recorded as found by this method as well, since it was.
    imported = {key for key, entry in kept.items() if key in selected or entry["in_review"]}
    set_aside = [{"key": k, "title": e["record"].title, "doi": e["record"].doi}
                 for k, e in kept.items() if k not in imported]
    stamp = utc_now()
    summary = (f"citation searching ({', '.join(DIRECTION_LABEL[d] for d in settings['directions'])}) "
               f"of {len(settings['seeds'])} stud{'y' if len(settings['seeds']) == 1 else 'ies'} via OpenAlex")
    config = {**_settings_view(settings), "retrieved": sum(len(c.candidates) for c in held["chases"]),
              "dropped_by_filter": held["dropped"], "candidates": len(kept),
              "selected": sorted(selected), "set_aside": len(set_aside)}
    with service.store.transaction():
        batch_id = repository.open_batch(kind="manual", method=SOURCE, source=SOURCE, query=summary,
                                         searched_at=stamp, config=config)
        entries, report = [], []
        for chase in held["chases"]:
            seed_record = settings["seeds"][chase.seed]
            records = [c.record for c in chase.candidates if record_key(c.record) in imported]
            counts = repository.ingest(records, _query(chase, seed_record), stamp, batch_id=batch_id) \
                if records else {"new_records": 0}
            report.append({"seed": chase.seed, "direction": chase.direction, "openalex": chase.work_id,
                           "retrieved": len(chase.candidates), "imported": len(records),
                           "new_records": counts["new_records"], "capped": chase.truncated, "error": chase.error})
            entries.append({"source": SOURCE, "query": _query(chase, seed_record), "retrieved": len(records),
                            "new_records": counts["new_records"], "total_available": chase.available,
                            # "capped", not "truncated": the review-level truncation flag is about
                            # database searches, and a capped citing list is reported on its own.
                            "capped": chase.truncated, "searched_at": stamp, "method": SOURCE,
                            "batch_id": batch_id, "error": chase.error})
        failed = all(row["error"] for row in report)
        repository.close_batch(batch_id, retrieved=sum(r["imported"] for r in report),
                               status="failed" if failed else "completed",
                               error="every seed failed" if failed else None)
        update = service._apply_ingest(repository, [SOURCE], entries, summary, None)
        new = sorted({key for key, _ in repository.records()} - before)
        if new:
            reopened = service._reopen_screening_for(state, new[0])
            if "screening_reopened_for" in reopened:
                reopened["screening_reopened_for"] = sorted(set(reopened["screening_reopened_for"]) | set(new))
            update.update(reopened)
        service._gate_closed(update)
        service.store.record_event(
            service.review_id, event_id=service._event_id("citations"),
            action="citations_chased", agent="human", tool=SOURCE,
            input=config, output={"batch_id": batch_id, "report": report, "new_records": new,
                                  "set_aside": set_aside},
            state_update=update, human_review={"reviewer": service.reviewer},
            source_references=[OPENALEX.site],
        )
    return {"batch_id": batch_id, "imported": len(imported), "new_records": len(new),
            "set_aside": len(set_aside), "screening_reopened": bool(new),
            "failed_seeds": sorted({row["seed"] for row in report if row["error"]}),
            "summary": service._search_batch_summary(repository, [batch_id], before_pool),
            "records_in_review": repository.count_records()}
