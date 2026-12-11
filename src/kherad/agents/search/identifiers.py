"""Turning an identifier a reviewer typed into a bibliographic record.

Hand searching produces a DOI on a slip of paper, a PMID from a colleague, a
reference at the end of a paper someone read. None of that is a search result,
and it has to become a record before the review can screen it.

Resolution is deliberately kept separate from the database adapters. An adapter
answers "what does this query return", which is a claim about a search; this
answers "what is this thing", which is a claim about one known item and carries
none of the search's provenance. Conflating them would let a hand-found paper
inherit a query it was never found by.
"""
from __future__ import annotations

import re
from typing import Any

import requests

from kherad.agents.search.adapters import plain_abstract
from kherad.agents.search.models import BibliographicRecord
from kherad.domain.services import DOI_RESOLVER, ExternalService
from kherad.infrastructure import web
from kherad.infrastructure.config import config

DOI_PATTERN = re.compile(r"\b(10\.\d{4,9}/[^\s\x00-\x1f\x7f\"'<>]+)", re.I)
PMID_PATTERN = re.compile(r"^\s*(?:pmid:?\s*)?(\d{6,9})\s*$", re.I)


class IdentifierError(ValueError):
    """The identifier was unusable, or nothing could be found for it."""


def parse_identifier(raw: str) -> tuple[str, str]:
    """``("doi", value)`` or ``("pmid", value)`` from whatever the reviewer pasted.

    Accepts a bare DOI, a doi.org URL, a PubMed URL, ``PMID: 12345678``, or the
    digits alone — because that is the range of things that actually get pasted,
    and rejecting them teaches people to hand-clean identifiers instead.
    """
    text = str(raw or "").strip()
    if not text:
        raise IdentifierError("enter a DOI or a PubMed ID")
    pubmed = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", text, re.I)
    if pubmed:
        return "pmid", pubmed.group(1)
    doi = DOI_PATTERN.search(text)
    if doi:
        return "doi", doi.group(1).rstrip(".").lower()
    pmid = PMID_PATTERN.match(text)
    if pmid:
        return "pmid", pmid.group(1)
    raise IdentifierError(f"{text!r} is not a DOI or a PubMed ID")


def _record_from_epmc(item: dict[str, Any], source: str) -> BibliographicRecord:
    journal = ((item.get("journalInfo") or {}).get("journal") or {}).get("title")
    authors = [a.strip() for a in str(item.get("authorString") or "").split(",") if a.strip()]
    identifiers = {k: str(item[v]) for k, v in (("pmcid", "pmcid"), ("pmid", "pmid")) if item.get(v)}
    return BibliographicRecord(
        title=str(item.get("title") or "").strip(" ."), source=source, authors=authors,
        journal=journal, publication_date=str(item.get("firstPublicationDate") or item.get("pubYear") or "") or None,
        doi=(str(item.get("doi")).lower() if item.get("doi") else None),
        pmid=(str(item.get("pmid")) if item.get("pmid") else None),
        abstract=item.get("abstractText"), identifiers=identifiers,
        url=(f"{DOI_RESOLVER}{item['doi']}" if item.get("doi") else None))


def _record_from_crossref(item: dict[str, Any], source: str) -> BibliographicRecord:
    authors = [" ".join(filter(None, (a.get("given"), a.get("family")))).strip()
               for a in (item.get("author") or [])]
    title = (item.get("title") or [""])[0]
    issued = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
    return BibliographicRecord(
        title=str(title).strip(), source=source, authors=[a for a in authors if a],
        journal=(item.get("container-title") or [None])[0],
        publication_date="-".join(str(part) for part in issued if part) or None,
        doi=(str(item.get("DOI")).lower() if item.get("DOI") else None),
        abstract=plain_abstract(item.get("abstract")), url=item.get("URL"))


def resolve(raw: str, *, source: str = "hand_search",
            session: requests.Session | None = None,
            timeout: float | tuple[float, float] | None = None) -> BibliographicRecord:
    """Look up one identifier and return a record, or raise.

    Europe PMC first because it answers for both DOIs and PMIDs and carries an
    abstract, which screening needs; Crossref second because it knows DOIs Europe
    PMC has never indexed. A record that resolves nowhere is refused rather than
    invented: a title-less placeholder would screen as "abstract missing" and
    quietly become an exclusion the reviewer never made.
    """
    kind, value = parse_identifier(raw)
    http = session or web.session()
    timeout = timeout or config().http.timeout
    query = f'DOI:"{value}"' if kind == "doi" else f"EXT_ID:{value} AND SRC:MED"
    try:
        response = http.get(config().service(ExternalService.EUROPE_PMC).endpoint("search"),
                            params={"query": query, "resultType": "core",
                                                "format": "json", "pageSize": 1}, timeout=timeout)
        if response.ok:
            results = ((response.json().get("resultList") or {}).get("result") or [])
            if results and str(results[0].get("title") or "").strip():
                return _record_from_epmc(results[0], source)
    except requests.RequestException:
        pass
    if kind == "doi":
        try:
            response = http.get(config().service(ExternalService.CROSSREF).endpoint("work", doi=value), timeout=timeout,
                                headers={"Accept": "application/json"})
            if response.ok:
                item = response.json().get("message") or {}
                if str((item.get("title") or [""])[0]).strip():
                    return _record_from_crossref(item, source)
        except requests.RequestException:
            pass
    raise IdentifierError(
        f"nothing found for {kind.upper()} {value}. Check it, or add the record by pasting its "
        f"citation instead — a record with no title cannot be screened.")
