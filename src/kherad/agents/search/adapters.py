from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.domain.services import DOI_RESOLVER, SearchSource, pubmed_url
from kherad.infrastructure import web
from kherad.infrastructure.config import config, credential, present
from kherad.infrastructure.config.models import Service, Source


def _text(value: Any) -> str | None:
    value = str(value or "").strip()
    return value or None


def _doi(value: Any) -> str | None:
    value = _text(value)
    if not value:
        return None
    value = re.sub(r"[\x00-\x1f\x7f]", "", value)
    value = value.lower().replace(DOI_RESOLVER, "").replace("doi:", "").strip()
    return value or None


def abstract_from_index(index: Any) -> str | None:
    """OpenAlex stores abstracts as word -> positions; rebuild the text."""
    if not isinstance(index, dict) or not index:
        return None
    positions = [(at, word) for word, ats in index.items() for at in (ats or []) if isinstance(at, int)]
    return " ".join(word for _, word in sorted(positions)) or None


def plain_abstract(markup: Any) -> str | None:
    """A Crossref abstract as text. Crossref gives it in JATS markup, under a "Abstract" title of its own.

    Kept as markup, the tags were shown to a screener as part of the abstract; dropped,
    as the search adapter did, the record was screened on its title alone.
    """
    if not isinstance(markup, str) or not markup.strip():
        return None
    text = re.sub(r"<jats:title>\s*abstract\s*</jats:title>", " ", markup, flags=re.IGNORECASE)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return " ".join(text.split()) or None


class SearchDatabase:
    """One database's search. Which database, and so its addresses and its credential, is ``source``:
    what is known about it is its entry in the configuration, and the class holds how it is asked."""

    name: str
    #: The member of the closed set this adapter searches; ``None`` for one wired in by hand.
    source: SearchSource | None = None

    @property
    def definition(self) -> Source:
        if self.source is None:
            raise LookupError(f"{self.name} is not one of the configured databases")
        return config().search.sources[self.source]

    @property
    def service(self) -> Service:
        """The website this adapter asks. Only a live database has one."""
        named = self.definition.service
        if named is None:
            raise LookupError(f"{self.name} is import-only: it calls no service")
        return config().service(named)

    #: Whether this adapter can run a search right now. The object that would have
    #: to make the request is the only thing that knows; asking a registry instead
    #: means an adapter wired in deliberately — an offline fixture, an institutional
    #: mirror — gets skipped because the default for that name needs a key.
    ready: bool = True

    def __init__(self, *, session: requests.Session | None = None, max_retries: int = 2, backoff: float = 0.2) -> None:
        self.session = session or web.session()
        self.max_retries = max_retries
        self.backoff = backoff

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        raise NotImplementedError

    def _get(self, url: str, params: dict[str, Any]) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=config().http.timeout)
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < self.max_retries:
                        time.sleep(self.backoff * (2**attempt))
                        continue
                response.raise_for_status()
                return response
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff * (2**attempt))
                    continue
                raise
        raise RuntimeError("search request failed") from last_error


def pubmed_record(pmid: str, item: dict[str, Any], source: str = SearchSource.PUBMED.value) -> BibliographicRecord:
    """One esummary entry as a record.

    The DOI matters beyond display: ``record_key`` prefers it, so a PubMed hit
    carrying only a PMID never collapses with the same paper imported from a
    database whose export carries a DOI, and the study is counted and screened
    twice. esummary returns it in ``articleids``.
    """
    article_ids = {str(entry.get("idtype")): entry.get("value")
                   for entry in item.get("articleids", []) or []}
    identifiers = {"pmid": pmid}
    for key, name in (("pmc", "pmcid"), ("pii", "pii")):
        if _text(article_ids.get(key)):
            identifiers[name] = str(article_ids[key])
    return BibliographicRecord(
        title=item.get("title", ""), source=source, pmid=pmid,
        authors=[name for name in (_text(a.get("name")) for a in item.get("authors", []) or []) if name],
        journal=_text(item.get("fulljournalname")) or _text(item.get("source")),
        publication_date=_text(item.get("pubdate")),
        doi=_doi(article_ids.get("doi")) or _doi(str(item.get("elocationid", "")).replace("doi:", "")),
        url=pubmed_url(pmid),
        identifiers=identifiers,
    )


class PubMedAdapter(SearchDatabase):
    source = SearchSource.PUBMED
    name = source.value

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        offset = (page - 1) * page_size
        result = self._get(self.service.endpoint("esearch"),
                           {"db": "pubmed", "term": query, "retmode": "json", "retstart": offset, "retmax": page_size}).json()["esearchresult"]
        ids = result.get("idlist", [])
        records: list[BibliographicRecord] = []
        if ids:
            fetched = self._get(self.service.endpoint("esummary"),
                                {"db": "pubmed", "id": ",".join(ids), "retmode": "json"}).json().get("result", {})
            for pmid in ids:
                records.append(pubmed_record(str(pmid), fetched.get(str(pmid), {}), self.name))
            abstract_xml = self._get(
                self.service.endpoint("efetch"),
                {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"},
            ).text
            abstracts = {}
            for article in ET.fromstring(abstract_xml).findall(".//PubmedArticle"):
                pmid_node = article.find(".//PMID")
                if pmid_node is None or not pmid_node.text:
                    continue
                parts = [
                    "".join(node.itertext()).strip()
                    for node in article.findall(".//Abstract/AbstractText")
                ]
                if parts:
                    abstracts[pmid_node.text] = " ".join(parts)
            for record in records:
                record.abstract = abstracts.get(record.pmid or "")
        total = int(result.get("count", 0))
        return SearchPage(records, total, page, page_size, page + 1 if offset + len(ids) < total else None)


class EuropePmcAdapter(SearchDatabase):
    source = SearchSource.EUROPE_PMC
    name = source.value

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        result = self._get(self.service.endpoint("search"),
                           {"query": query, "format": "json", "resultType": "core", "pageSize": page_size, "page": page}).json()
        payload = result.get("resultList", {}).get("result", [])
        if isinstance(payload, dict):
            payload = [payload]
        records = [BibliographicRecord(
            title=item.get("title", ""), source=self.name, authors=[item["authorString"]] if item.get("authorString") else [],
            journal=item.get("journalTitle"), publication_date=item.get("firstPublicationDate"),
            doi=_doi(item.get("doi")), pmid=_text(item.get("pmid")), abstract=_text(item.get("abstractText")),
            url=_text(item.get("fullTextUrlList", {}).get("fullTextUrl", [{}])[0].get("url")) if item.get("fullTextUrlList") else None,
            identifiers={"pmcid": str(item["pmcid"])} if item.get("pmcid") else {},
        ) for item in payload]
        total = int(result.get("hitCount", len(records)))
        return SearchPage(records, total, page, page_size, page + 1 if page * page_size < total else None)


class OpenAlexAdapter(SearchDatabase):
    source = SearchSource.OPENALEX
    name = source.value

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        data = self._get(self.service.endpoint("works"), {"search": query, "page": page, "per-page": page_size}).json()
        records = []
        for item in data.get("results", []):
            ids = item.get("ids", {})
            records.append(BibliographicRecord(
                title=item.get("title", ""), source=self.name,
                authors=[a.get("author", {}).get("display_name", "") for a in item.get("authorships", [])],
                publication_date=str(item.get("publication_year")) if item.get("publication_year") else None,
                journal=_text(((item.get("primary_location") or {}).get("source") or {}).get("display_name")),
                doi=_doi(item.get("doi")), pmid=_text(ids.get("pmid")), url=_text(item.get("id")),
                # Without it a record from the one general database searched by default was
                # screened on its title, which a record from PubMed never is.
                abstract=abstract_from_index(item.get("abstract_inverted_index")),
                identifiers={"openalex": str(item.get("id"))} if item.get("id") else {},
            ))
        meta = data.get("meta", {})
        total = int(meta.get("count", len(records)))
        return SearchPage(records, total, page, page_size, page + 1 if page * page_size < total else None)


class CrossrefAdapter(SearchDatabase):
    source = SearchSource.CROSSREF
    name = source.value

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        data = self._get(self.service.endpoint("works"), {"query.bibliographic": query, "page": page, "rows": page_size}).json()["message"]
        records = [BibliographicRecord(
            title=(item.get("title") or [""])[0], source=self.name,
            authors=[f"{a.get('family', '')}, {a.get('given', '')}".strip(", ") for a in item.get("author", [])],
            journal=(item.get("container-title") or [None])[0], publication_date=str((item.get("published-print") or item.get("published-online") or {}).get("date-parts", [[None]])[0][0]) if (item.get("published-print") or item.get("published-online")) else None,
            doi=_doi(item.get("DOI")), url=_text(item.get("URL")), abstract=plain_abstract(item.get("abstract")),
        ) for item in data.get("items", [])]
        total = int(data.get("total-results", len(records)))
        return SearchPage(records, total, page, page_size, page + 1 if page * page_size < total else None)


class ArxivAdapter(SearchDatabase):
    """arXiv's public query API. The query is sent as written, in arXiv's own syntax (``all:``, ``ti:``, ``abs:``).

    arXiv is where most of computer science, physics and mathematics is first posted, and
    no database here searched it: a review in those fields had the general indexes and
    whatever the reviewer exported by hand. A record carries its arXiv number, its
    abstract, and the DOI arXiv registers for every paper.
    """

    source = SearchSource.ARXIV
    name = source.value
    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        feed = ET.fromstring(self._get(self.service.endpoint("search"), {
            "search_query": query, "start": (page - 1) * page_size, "max_results": page_size}).text)
        records = []
        # The feed is Atom with arXiv's and OpenSearch's elements beside it; each is found by its
        # name in whichever namespace it is in, so no namespace's address is written here.
        for entry in feed.findall("{*}entry"):
            def text(name: str, entry: ET.Element = entry) -> str | None:
                return _text(" ".join((entry.findtext(f"{{*}}{name}", default="") or "").split()))
            number = re.sub(r"v\d+$", "", (text("id") or "").rsplit("/abs/", 1)[-1])
            if not number or not text("title"):
                continue    # arXiv answers a malformed query with one entry that is an error message
            records.append(BibliographicRecord(
                title=text("title") or "", source=self.name,
                authors=[name for name in (_text(a.findtext("{*}name", default="")) for a in entry.findall("{*}author")) if name],
                journal=text("journal_ref"), publication_date=(text("published") or "")[:10] or None,
                doi=_doi(text("doi")) or f"10.48550/arxiv.{number.lower()}", abstract=text("summary"),
                url=text("id"), identifiers={"arxiv": number}))
        total = int(feed.findtext("{*}totalResults", default=str(len(records))) or len(records))
        return SearchPage(records, total, page, page_size, page + 1 if page * page_size < total else None)


class SemanticScholarAdapter(SearchDatabase):
    source = SearchSource.SEMANTIC_SCHOLAR
    name = source.value

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        offset = (page - 1) * page_size
        data = self._get(self.service.endpoint("search"),
                         {"query": query, "offset": offset, "limit": page_size, "fields": "title,authors,abstract,year,externalIds,url"}).json()
        records = [BibliographicRecord(
            title=item.get("title", ""), source=self.name,
            authors=[a.get("name", "") for a in item.get("authors", [])],
            publication_date=str(item["year"]) if item.get("year") else None,
            doi=_doi((item.get("externalIds") or {}).get("DOI")),
            pmid=_text((item.get("externalIds") or {}).get("PubMed")),
            abstract=_text(item.get("abstract")), url=_text(item.get("url")),
            identifiers={"semantic_scholar": str(item.get("paperId"))} if item.get("paperId") else {},
        ) for item in data.get("data", [])]
        total = int(data.get("total", len(records)))
        return SearchPage(records, total, page, page_size, page + 1 if offset + len(records) < total else None)


class _KeyedAdapter(SearchDatabase):
    """A database that wants the deployment's own key: given, or read from the variable its configuration names."""

    #: Which of the service's addresses a search is sent to.
    search_endpoint: str

    def __init__(self, api_key: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key or credential(self.definition.credential)

    @property
    def endpoint(self) -> str:
        return self.service.endpoint(self.search_endpoint)

    @property
    def ready(self) -> bool:  # type: ignore[override]
        return bool(self.api_key)

    def _require_key(self) -> None:
        if not self.api_key:
            raise RuntimeError(f"{self.name} requires an API key in {self.definition.credential} ({self.service.site})")


class IeeeXploreAdapter(_KeyedAdapter):
    """IEEE Xplore Metadata API.

    Requires a subscriber API key, supplied as ``api_key`` or in the variable
    the configuration names. IEEE does not support the truncation operator, so
    protocol queries for this source must spell out term variants.
    """

    source = SearchSource.IEEE_XPLORE
    name = source.value
    search_endpoint = "search"

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        self._require_key()
        page_size = min(page_size, 200)
        data = self._get(self.endpoint, {
            "apikey": self.api_key, "querytext": query, "format": "json",
            "max_records": page_size, "start_record": (page - 1) * page_size + 1,
        }).json()
        records = []
        for item in data.get("articles", []) or []:
            authors = [a.get("full_name", "") for a in (item.get("authors", {}) or {}).get("authors", [])]
            records.append(BibliographicRecord(
                title=item.get("title", ""), source=self.name, authors=[a for a in authors if a],
                journal=_text(item.get("publication_title")),
                publication_date=str(item["publication_year"]) if item.get("publication_year") else None,
                doi=_doi(item.get("doi")), abstract=_text(item.get("abstract")),
                url=_text(item.get("html_url")),
                identifiers={"ieee": str(item["article_number"])} if item.get("article_number") else {},
            ))
        total = int(data.get("total_records", len(records)))
        consumed = (page - 1) * page_size + len(records)
        return SearchPage(records, total, page, page_size, page + 1 if consumed < total else None)


class ScopusAdapter(_KeyedAdapter):
    """Elsevier Scopus Search API. Requires the deployment's Scopus key and usually an institutional network."""

    source = SearchSource.SCOPUS
    name = source.value
    search_endpoint = "scopus_search"

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        self._require_key()
        page_size = min(page_size, 25)
        self.session.headers.update({"X-ELS-APIKey": self.api_key, "Accept": "application/json"})
        payload = self._get(self.endpoint, {
            "query": query, "count": page_size, "start": (page - 1) * page_size, "view": "STANDARD",
        }).json().get("search-results", {})
        records = []
        for item in payload.get("entry", []) or []:
            if item.get("error"):
                continue
            records.append(BibliographicRecord(
                title=item.get("dc:title", ""), source=self.name,
                authors=[item["dc:creator"]] if item.get("dc:creator") else [],
                journal=_text(item.get("prism:publicationName")),
                publication_date=_text(item.get("prism:coverDate")),
                doi=_doi(item.get("prism:doi")), pmid=_text(item.get("pubmed-id")),
                abstract=_text(item.get("dc:description")),
                url=_text(item.get("prism:url")),
                identifiers={"scopus": str(item["dc:identifier"])} if item.get("dc:identifier") else {},
            ))
        total = int(payload.get("opensearch:totalResults", len(records)) or 0)
        consumed = (page - 1) * page_size + len(records)
        return SearchPage(records, total, page, page_size, page + 1 if consumed < total else None)


class _ImportOnlyAdapter(SearchDatabase):
    """A database with no programmatic search KHERAD can call.

    Run the protocol query in the database's own interface and import the
    exported records; the query, source and date are recorded either way.
    Why it cannot be searched is in its configuration.
    """

    ready = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reason = self.definition.reason

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        raise RuntimeError(f"{self.name} cannot be searched programmatically: {self.reason}. "
                           f"Run the protocol query in the database and import the exported file instead.")


class AcmDigitalLibraryAdapter(_ImportOnlyAdapter):
    source = SearchSource.ACM_DL
    name = source.value


class WebOfScienceAdapter(_ImportOnlyAdapter):
    source = SearchSource.WEB_OF_SCIENCE
    name = source.value


class EmbaseAdapter(_ImportOnlyAdapter):
    source = SearchSource.EMBASE
    name = source.value


class CochraneLibraryAdapter(_ImportOnlyAdapter):
    source = SearchSource.COCHRANE_LIBRARY
    name = source.value


def _registry() -> dict[str, dict[str, Any]]:
    """Each database as the workspace describes it: label, whether it is searched from here, its key's variable."""
    found: dict[str, dict[str, Any]] = {}
    for name, source in config().search.sources.items():
        found[name.value] = {"label": source.label, "live": source.live, "key": source.credential,
                             **({"note": source.note} if source.note else {})}
    return found


#: How each source can be reached. ``live`` sources can be searched from the app;
#: the rest are import-only and must be exported from the database's own interface.
#: A view of ``search.sources`` in ``config/defaults.yaml``, which is where one is described.
SOURCES: dict[str, dict[str, Any]] = _registry()


def source_status(name: str) -> dict[str, Any]:
    """Whether this source can be searched right now, and why not if it cannot."""
    meta = dict(SOURCES.get(name) or {"label": name, "live": False, "key": None,
                                      "note": "unknown source"})
    meta["name"] = name
    if meta["live"] and meta.get("key"):
        meta["ready"] = present(meta["key"])
        if not meta["ready"]:
            meta["note"] = f"Set {meta['key']} to search this source, or import an exported file."
    else:
        meta["ready"] = bool(meta["live"])
    return meta
