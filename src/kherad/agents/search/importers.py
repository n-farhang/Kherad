"""Parse records exported from a bibliographic database.

Databases such as the ACM Digital Library and Web of Science publish no search
API that KHERAD can call, so the reviewer runs the protocol query in the
database's own interface and exports the results. These parsers turn those
exports into the same ``BibliographicRecord`` objects the live adapters
produce, so imported and searched records are deduplicated and audited
identically. The query, source and search date are supplied by the reviewer and
recorded in provenance.

Supported: RIS (``.ris``), MEDLINE as PubMed exports it (``.nbib`` and the
``.txt`` of "Save → PubMed"), BibTeX (``.bib``), and delimited text
(``.csv``, ``.tsv``) as exported by Scopus, Web of Science, IEEE and ACM.
"""
from __future__ import annotations

import csv
import html
import io
import re

from kherad.agents.search.models import BibliographicRecord
from kherad.domain.services import DOI_RESOLVER, LEGACY_DOI_RESOLVER

# RIS tags -> our field names. Several tags map to the same field; the first wins.
RIS_FIELDS: dict[str, str] = {
    "TI": "title", "T1": "title", "TT": "title",
    "AB": "abstract", "N2": "abstract",
    "AU": "authors", "A1": "authors", "FAU": "authors",
    "JO": "journal", "JF": "journal", "JA": "journal", "T2": "journal", "SO": "journal",
    "PY": "year", "Y1": "year", "DA": "year",
    "DO": "doi", "DI": "doi",
    "UR": "url", "L1": "url",
    "AN": "accession", "ID": "accession",
}

CSV_FIELDS: dict[str, str] = {
    "title": "title", "document title": "title", "article title": "title", "ti": "title",
    "abstract": "abstract", "ab": "abstract",
    "authors": "authors", "author full names": "authors", "author": "authors", "au": "authors",
    "af": "authors", "authors with affiliations": "authors",
    "source title": "journal", "journal": "journal", "publication title": "journal",
    "so": "journal", "journal title": "journal", "publication": "journal",
    "year": "year", "publication year": "year", "py": "year", "date": "year",
    "doi": "doi", "di": "doi", "doi link": "doi",
    "link": "url", "url": "url", "pdf link": "url", "document link": "url",
    "pubmed id": "pmid", "pmid": "pmid", "pm": "pmid",
    "eid": "accession", "ut (unique wos id)": "accession", "ut": "accession", "accession number": "accession",
}

_YEAR = re.compile(r"(19|20)\d{2}")

# The markup an export carries over from the database's own pages: IEEE writes
# "AI&#x2010;Powered" and wraps an abstract in <p>, Scopus keeps <sup> and
# <sub>. A record is read, screened and quoted from as plain text, so these are
# taken out on the way in; a "<" that is not one of these tags (p < 0.05) stays.
_BREAK_TAGS = re.compile(r"</?(?:p|br|div)\b[^>]*>", re.I)
_INLINE_TAGS = re.compile(r"</?(?:i|b|u|em|strong|sup|sub|inf|span|sc|jats:[\w-]+|mml:[\w-]+)\b[^>]*>", re.I)
# What BibTeX escapes in a field: \% is a percent sign, not a backslash and one.
_BIB_ESCAPE = re.compile(r"\\([%$&_#])")


def _year(value: str | None) -> str | None:
    if not value:
        return None
    match = _YEAR.search(value)
    return match.group(0) if match else None


def _authors(values: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        for part in re.split(r"\s*;\s*|\s+and\s+", value):
            part = part.strip().strip(",")
            if part:
                out.append(part)
    return out


def _plain(value: str | None) -> str | None:
    """A field's text without the export's markup, entities resolved."""
    if not value:
        return value
    value = _INLINE_TAGS.sub("", _BREAK_TAGS.sub(" ", value))
    return re.sub(r"[ \t]{2,}", " ", html.unescape(value)).strip() or None


def _record(fields: dict[str, list[str]], source: str) -> BibliographicRecord | None:
    title = _plain(" ".join(fields.get("title", []))) or ""
    if not title:
        return None
    identifiers = {}
    if fields.get("accession"):
        identifiers["accession"] = fields["accession"][0].strip()
    return BibliographicRecord(
        title=re.sub(r"\s+", " ", title),
        source=source,
        authors=_authors(fields.get("authors", [])),
        journal=_plain((fields.get("journal") or [None])[0]),
        publication_date=_year(" ".join(fields.get("year", []))),
        doi=_clean_doi(" ".join(fields.get("doi", []))),
        pmid=(fields.get("pmid") or [None])[0] or None,
        abstract=_plain(" ".join(fields.get("abstract", []))),
        url=(fields.get("url") or [None])[0],
        identifiers=identifiers,
    )


def _clean_doi(value: str | None) -> str | None:
    value = (value or "").strip().lower()
    value = value.replace(DOI_RESOLVER, "").replace(LEGACY_DOI_RESOLVER, "").replace("doi:", "").strip()
    return value or None


def parse_ris(text: str, source: str) -> list[BibliographicRecord]:
    records: list[BibliographicRecord] = []
    fields: dict[str, list[str]] = {}
    last: str | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        match = re.match(r"^([A-Z][A-Z0-9])\s{0,2}-\s?(.*)$", line)
        if match:
            tag, value = match.group(1), match.group(2).strip()
            if tag == "ER":
                record = _record(fields, source)
                if record:
                    records.append(record)
                fields, last = {}, None
                continue
            field = RIS_FIELDS.get(tag)
            last = field
            if field and value:
                fields.setdefault(field, []).append(value)
        elif line.strip() and last:  # continuation of the previous tag
            fields.setdefault(last, []).append(line.strip())
    record = _record(fields, source)
    if record:
        records.append(record)
    return records


def _debrace(value: str) -> str:
    value = value.strip().strip(",").strip()
    if value and value[0] in "{\"" and value[-1] in "}\"":
        value = value[1:-1]
    return _BIB_ESCAPE.sub(r"\1", re.sub(r"[{}]", "", value)).strip()


_BIB_FIELD = re.compile(r'(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|"[^"]*"|[^,}\n]+)', re.S)
_BIB_MAP = {"title": "title", "abstract": "abstract", "author": "authors", "journal": "journal",
            "booktitle": "journal", "series": "journal", "year": "year", "date": "year",
            "doi": "doi", "url": "url", "pmid": "pmid"}


def _bibtex_entries(text: str):
    """Yield each entry body by matching braces, so one-line and wrapped entries both work."""
    for match in re.finditer(r"@\w+\s*\{", text):
        depth, index = 1, match.end()
        while index < len(text) and depth:
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            index += 1
        yield text[match.end():index - 1]


def parse_bibtex(text: str, source: str) -> list[BibliographicRecord]:
    records: list[BibliographicRecord] = []
    for body in _bibtex_entries(text):
        fields: dict[str, list[str]] = {}
        for key, value in _BIB_FIELD.findall(body):
            field = _BIB_MAP.get(key.lower())
            if field:
                fields.setdefault(field, []).append(_debrace(value))
        record = _record(fields, source)
        if record:
            records.append(record)
    return records


def parse_delimited(text: str, source: str) -> list[BibliographicRecord]:
    sample = text[:8000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel_tab if "\t" in sample.splitlines()[0] else csv.excel
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    records: list[BibliographicRecord] = []
    for row in reader:
        fields: dict[str, list[str]] = {}
        for header, value in row.items():
            if not header or not value or not str(value).strip():
                continue
            field = CSV_FIELDS.get(str(header).strip().lower().lstrip("﻿"))
            if field:
                fields.setdefault(field, []).append(str(value).strip())
        record = _record(fields, source)
        if record:
            records.append(record)
    return records


#: MEDLINE tags worth keeping. PubMed's own exports — "PubMed" format as .txt
#: and "Citation manager" as .nbib — are both this, not RIS: the tags are up to
#: four characters and a record ends at a blank line rather than at ``ER``.
MEDLINE_FIELDS = {
    "PMID": "pmid", "TI": "title", "BTI": "title", "AB": "abstract",
    # MEDLINE lists each author twice, in full and abbreviated. Keeping both
    # would report three authors for a paper with two.
    "FAU": "authors_full", "AU": "authors", "JT": "journal", "TA": "journal",
    "DP": "year", "DEP": "year", "LID": "doi_marked", "AID": "doi_marked",
    "PMC": "pmcid", "SO": "citation",
}


def _medline_doi(values: list[str]) -> str | None:
    """``10.2196/12345 [doi]`` from among the identifiers PubMed lists.

    LID and AID both carry several kinds of identifier, each tagged with what it
    is. Taking the first one would import a publisher's internal pii as a DOI.
    """
    for value in values:
        cleaned = value.strip()
        if cleaned.lower().endswith("[doi]"):
            return _clean_doi(cleaned[: -len("[doi]")].strip())
    return None


def parse_medline(text: str, source: str) -> list[BibliographicRecord]:
    """PubMed's MEDLINE format, as exported by "Save → PubMed" and "Citation manager"."""
    records: list[BibliographicRecord] = []
    fields: dict[str, list[str]] = {}
    last: str | None = None

    def flush() -> None:
        nonlocal fields, last
        if fields:
            doi = _medline_doi(fields.pop("doi_marked", []))
            pmcid = (fields.pop("pmcid", []) or [None])[0]
            full = fields.pop("authors_full", [])
            if full:
                fields["authors"] = full
            record = _record(fields, source)
            if record:
                if doi and not record.doi:
                    record.doi = doi
                if pmcid:
                    record.identifiers = {**record.identifiers, "pmcid": pmcid.strip()}
                records.append(record)
        fields, last = {}, None

    for raw in text.splitlines():
        if not raw.strip():
            flush()
            continue
        match = re.match(r"^([A-Z][A-Z0-9]{0,3})\s*-\s?(.*)$", raw)
        if match and not raw.startswith(" "):
            tag, value = match.group(1), match.group(2).strip()
            field = MEDLINE_FIELDS.get(tag)
            last = field
            if field and value:
                fields.setdefault(field, []).append(value)
        elif last:                       # a continuation line, indented to column 7
            fields.setdefault(last, []).append(raw.strip())
    flush()
    return records


def detect_format(text: str, filename: str | None = None) -> str:
    name = (filename or "").lower()
    head = text.lstrip()[:800]
    # Content first for every tagged format. A PubMed export is a .txt file that
    # is not delimited at all, and an .nbib is MEDLINE rather than RIS; trusting
    # the extension read the first as a spreadsheet and the second with a parser
    # that understands only two-letter tags, which silently merged records and
    # dropped every DOI.
    if re.search(r"^PMID\s*-\s", head, re.M) or re.search(r"^(FAU|AID|LID|JT|TA)\s*-\s", head, re.M):
        return "medline"
    if re.search(r"^TY\s{0,2}-\s", head, re.M):
        return "ris"
    if head.startswith("@") or re.search(r"^@\w+\s*\{", head, re.M):
        return "bibtex"
    if name.endswith(".nbib"):
        return "medline"
    if name.endswith(".ris"):
        return "ris"
    if name.endswith(".bib"):
        return "bibtex"
    if name.endswith((".csv", ".tsv", ".txt")):
        return "delimited"
    if re.search(r"^(PT|FN)\s{0,2}-?\s", head, re.M):
        return "ris"
    return "delimited"


def parse_records(text: str, source: str, fmt: str = "auto", filename: str | None = None) -> tuple[list[BibliographicRecord], str]:
    """Parse an export into records. Returns the records and the format actually used."""
    if not text or not text.strip():
        raise ValueError("the uploaded file is empty")
    fmt = fmt if fmt in {"ris", "bibtex", "delimited", "medline"} else detect_format(text, filename)
    parser = {"ris": parse_ris, "bibtex": parse_bibtex, "delimited": parse_delimited,
              "medline": parse_medline}[fmt]
    records = parser(text, source)
    if not records:
        raise ValueError(f"no records could be read from this file as {fmt}; "
                         "check the export format or choose the format explicitly")
    return records, fmt
