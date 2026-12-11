"""Which report an uploaded document is, decided from what the document says.

A reviewer's upload is stored and read first (``details.document_details``);
nothing about the review is consulted until the document has said what it
is. Only then is it compared with the review's records: by the DOI it prints,
then its PMID, then its title. No file name, no search, and no guess -- a
document that names no record in the review stays unassigned for the reviewer.

Only a report sought for full text (included at title and abstract) is linked
automatically. A document that is another record's -- one excluded at title
and abstract -- is said to be so and left unassigned: attaching it would reopen
full-text review for a paper nobody is going to assess.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.agents.fulltext.details import normalise_doi

#: A title this short matches too many records to name one.
MIN_TITLE_CHARS = 25
TITLE_WORDS = 8


def _words(value: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]", " ", (value or "").lower())).strip()


def record_doi(record: dict[str, Any]) -> str | None:
    """The record's DOI, or the one the review found for it later (``resolved_identifiers``)."""
    return normalise_doi(record.get("doi")) or normalise_doi((record.get("resolved_identifiers") or {}).get("doi"))


def _same_title(record: dict[str, Any], title: str) -> bool:
    words = _words(record.get("title"))
    return len(words) >= MIN_TITLE_CHARS and " ".join(words.split()[:TITLE_WORDS]) in title


def link_document(details: dict[str, Any], records: dict[str, dict[str, Any]], sought: set[str] | list[str],
                  awaiting: set[str] | list[str] = ()) -> dict[str, Any]:
    """The report this document is, among ``records``.

    ``status`` is ``linked`` (``record_id`` and ``method`` set), ``ambiguous``
    (``candidates``), ``awaiting_screening`` (``record_id`` set: a record that
    has not been screened yet), ``not_sought`` (it is a record excluded at
    title and abstract) or ``unassigned``. ``reason`` says why in words.

    A record in ``awaiting`` has not been decided at title and abstract. Its
    paper is attached like a sought report's, so the full text is in place if
    screening includes it -- PRISMA screens before it retrieves, and the upload
    does not jump that queue. It used to be set aside as "not included at
    title and abstract", which was untrue of a record nobody had screened.
    """
    sought, awaiting = set(sought), set(awaiting) - set(sought)
    doi = normalise_doi(details.get("doi"))
    pmid = str(details.get("pmid") or "").strip()
    title = _words(details.get("title"))
    tests = (("doi", lambda r: bool(doi) and record_doi(r) == doi),
             ("pmid", lambda r: bool(pmid) and str(r.get("pmid") or "").strip() == pmid),
             ("title", lambda r: bool(title) and _same_title(r, title)))
    if not (doi or pmid or title):
        return {"status": "unassigned", "record_id": None, "method": None, "candidates": [],
                "reason": "the document states no DOI, PMID or title that could be read"}
    for method, test in tests:
        hits = sorted(key for key, record in records.items() if test(record))
        if not hits:
            continue
        live = [key for key in hits if key in sought]
        listed = [{"record_id": key, "title": records[key].get("title"), "sought": key in sought} for key in hits]
        if len(live) == 1:
            return {"status": "linked", "record_id": live[0], "method": method, "candidates": listed,
                    "reason": f"the document's {method.upper() if method != 'title' else 'title'} is this record's"}
        if len(live) > 1:
            return {"status": "ambiguous", "record_id": None, "method": method, "candidates": listed,
                    "reason": f"{len(live)} reports sought for full text share this document's {method}"}
        waiting = [key for key in hits if key in awaiting]
        if len(waiting) == 1:
            return {"status": "awaiting_screening", "record_id": waiting[0], "method": method, "candidates": listed,
                    "reason": f"the document's {method.upper() if method != 'title' else 'title'} is this record's, "
                              "which is not screened yet; the full text is kept for it and read if screening "
                              "includes it"}
        if len(waiting) > 1:
            return {"status": "ambiguous", "record_id": None, "method": method, "candidates": listed,
                    "reason": f"{len(waiting)} records waiting for screening share this document's {method}"}
        return {"status": "not_sought", "record_id": None, "method": method, "candidates": listed,
                "reason": f"it is {records[hits[0]].get('title') or hits[0]!r}, which was not included at "
                          "title and abstract, so it is not sought for full-text review"}
    return {"status": "unassigned", "record_id": None, "method": None, "candidates": [],
            "reason": "no record in the review has this document's DOI, PMID or title"}
