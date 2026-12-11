"""Finding a DOI for a record that arrived without one, so retrieval can look it up.

Every open-access route asks by DOI or PMID. A record imported without either
-- a reference list pasted from a manuscript, an export that dropped them --
is sought by none of them: the agent tries six routes and each returns nothing,
because none had anything to ask with. On one review that was 49 of 55 reports
not retrieved.

Two lookups, both mechanical, both conservative:

* An arXiv identifier written anywhere on the record ("arXiv:2506.09108") names
  the paper outright, and arXiv DOIs are ``10.48550/arXiv.<id>``.
* Otherwise OpenAlex is searched by title, and a result is accepted only when
  its title is the record's title word for word and its year is within one of
  the record's. A near match is not a match: it is how a review retrieves a
  different paper with a similar name.

What is found is kept apart from the record's own fields, under
``resolved_identifiers`` with how it was found, because it is the review's
inference, not what the source said.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.domain.services import DOI_RESOLVER, ExternalService
from kherad.infrastructure.config import config, credential

ARXIV = re.compile(r"arxiv(?:\.org)?[\s:./]*(?:abs/|pdf/)?(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
OPENALEX = config().service(ExternalService.OPENALEX)
WORKS = OPENALEX.endpoint("works")
MAX_TITLE_CHARS = 400


def _words(value: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]", " ", str(value or "").lower())).strip()


def _year(value: Any) -> int | None:
    match = re.search(r"(19|20)\d{2}", str(value or ""))
    return int(match.group(0)) if match else None


def needs_lookup(record: dict[str, Any]) -> bool:
    """No identifier to retrieve with, and something -- an arXiv number, a title -- to find one by."""
    if record.get("doi") or record.get("pmid") or (record.get("resolved_identifiers") or {}).get("doi"):
        return False
    return bool(arxiv_id(record)) or 20 <= len(_words(record.get("title"))) <= MAX_TITLE_CHARS


def arxiv_id(record: dict[str, Any]) -> str | None:
    # A record found on arXiv carries the number as an identifier of its own, and arXiv's DOI holds it.
    named = str((record.get("identifiers") or {}).get("arxiv") or "").strip()
    if re.fullmatch(r"\d{4}\.\d{4,5}", named):
        return named
    fields = [record.get(k) for k in ("doi", "journal", "url", "title", "abstract")]
    fields += list((record.get("identifiers") or {}).values())
    for value in fields:
        match = ARXIV.search(str(value or ""))
        if match:
            return match.group(1)
    return None


def openalex_params(**params: Any) -> dict[str, Any]:
    """OpenAlex's own terms: an API key if the reviewer has one, and a contact address.

    Without a key every request draws on a free daily budget shared by the
    machine's address; a review that retrieves, looks up and chases citations
    in one day can spend it, and every OpenAlex request then answers 429.
    """
    key = credential(OPENALEX.credential_variable("api_key")) or ""
    # Unpaywall's contact address serves where OpenAlex has none of its own.
    mail = (credential(OPENALEX.credential_variable("email"))
            or credential(config().service(ExternalService.UNPAYWALL).credential_variable("email")) or "")
    return {**params, **({"api_key": key} if key else {}), **({"mailto": mail} if mail else {})}


def lookup(record: dict[str, Any], session: Any) -> dict[str, Any] | None:
    """``{"doi": ..., "via": ..., ...}`` for a record without identifiers, or None."""
    found = arxiv_id(record)
    if found:
        return {"doi": f"10.48550/arxiv.{found}", "arxiv": found, "via": "arXiv identifier on the record"}
    title = _words(record.get("title"))
    # Too short to be specific, or too long to be one title: an import that ran a
    # reference list into a single record gives a "title" of forty titles.
    if not 20 <= len(title) <= MAX_TITLE_CHARS:
        return None
    response = session.get(WORKS, params=openalex_params(search=record.get("title"), per_page=5,
                                                         select="id,doi,title,publication_year,ids"), timeout=config().http.timeout)
    response.raise_for_status()
    year = _year(record.get("publication_date") or record.get("year"))
    for work in response.json().get("results") or []:
        if _words(work.get("title")) != title or not work.get("doi"):
            continue
        if year and work.get("publication_year") and abs(int(work["publication_year"]) - year) > 1:
            continue
        doi = str(work["doi"]).lower().removeprefix(DOI_RESOLVER)
        pmid = str((work.get("ids") or {}).get("pmid") or "").rstrip("/").rsplit("/", 1)[-1] or None
        return {"doi": doi, **({"pmid": pmid} if pmid else {}), "openalex": work.get("id"),
                "via": "OpenAlex, exact title match"}
    return None


def with_identifiers(record: dict[str, Any]) -> dict[str, Any]:
    """The record as the routes should see it: its own identifiers, else the resolved ones."""
    resolved = record.get("resolved_identifiers") or {}
    if not resolved or record.get("doi") or record.get("pmid"):
        return record
    return {**record, "doi": resolved.get("doi"), "pmid": resolved.get("pmid")}
