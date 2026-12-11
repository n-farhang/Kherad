"""How a study is named in a sentence or on a plot: "Rykov et al., 2021".

A rule about a bibliographic record, with no I/O, so the narrative results and
the synthesis page name a study the same way. Author strings arrive in every
shape a database exports -- "Surname, Given", "Given Surname", "Surname GI",
"G. Surname PhD", a consortium -- and the surname is read out of each.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from kherad.domain.services import doi_url, pubmed_url

_ORGANISATION = re.compile(r"\b(association|society|group|consortium|collaboration|organi[sz]ation|institute|"
                           r"committee|network|investigators|council|foundation)\b", re.I)
_DEGREES = re.compile(r"(PhD|MD|MSc|MPH|MA|MS|BSc|BA|RN|DrPH|DPhil|FRCP|Jr|Sr|II|III)\.?")


def surname(author: Any) -> str:
    text = unicodedata.normalize("NFKC", str(author or "")).replace("\xa0", " ").strip()
    if not text or _ORGANISATION.search(text):
        return text
    if "," in text:
        return text.split(",")[0].strip()
    words = text.split()
    while len(words) > 1 and _DEGREES.fullmatch(words[-1]):
        words.pop()
    # "Rykov Y": the trailing token is initials, so the surname comes first.
    if len(words) > 1 and re.fullmatch(r"(?:[A-Z]\.?){1,3}", words[-1]):
        return words[0]
    return words[-1]


def year(record: dict[str, Any]) -> str | None:
    match = re.search(r"(19|20)\d\d", str(record.get("publication_date") or record.get("year") or ""))
    return match.group(0) if match else None


def short_label(record: dict[str, Any], fallback: str = "") -> str:
    """"First author et al., year", or the start of the title where no author was recorded."""
    authors = record.get("authors") or []
    if authors:
        name = surname(authors[0]) + (" et al." if len(authors) > 1 else "")
    else:
        words = unicodedata.normalize("NFKC", str(record.get("title") or fallback)).split()
        name = " ".join(words[:6]) + ("…" if len(words) > 6 else "")
    when = year(record)
    return f"{name}, {when}" if when else name


def link(record: dict[str, Any]) -> str | None:
    """Where the paper is: its DOI, else PubMed, else a recorded web address. Never a non-web scheme."""
    doi = str(record.get("doi") or "").strip()
    if doi and doi.lower() != "none":
        return doi_url(doi)
    pmid = str(record.get("pmid") or "").strip()
    if pmid and pmid.lower() != "none":
        return pubmed_url(pmid)
    url = str(record.get("url") or "").strip()
    return url if url.startswith(("http://", "https://")) else None
