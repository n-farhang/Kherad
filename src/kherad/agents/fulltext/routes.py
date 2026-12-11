"""Where a report's full text might legitimately be: the routes, and the copies they offer.

Each route is a member of ``RetrievalRoute`` and asks one service, in the order
``default_routes`` gives: the reviewer's own files, then open access, then a
licensed publisher API only where the deployment holds that publisher's key.
A route says where a copy may be; :mod:`retrieval` reads it and records what
happened, and :mod:`inspection` says whether it is the paper.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from kherad.domain.services import RetrievalRoute
from kherad.infrastructure import web
from kherad.infrastructure.config import config, credential, settings
from kherad.infrastructure.config.models import Route, Service


@dataclass
class Candidate:
    """One place the full text might legitimately be obtained from.

    ``trusted`` marks a copy the reviewer supplied themselves. Inspection treats
    those differently: a short or unrecognised document a reviewer deliberately
    placed in the review is flagged for verification, not thrown away, because
    the reviewer's choice is itself evidence. Anything fetched over the network
    has nobody vouching for it and is rejected on the same signals.
    """

    route: str
    locator: str
    kind: str = "url"  # "url" | "file"
    licence: str | None = None
    note: str | None = None
    trusted: bool = False



_SECRET_PARAM = re.compile(r"([?&](?:api[-_]?key|apikey|key|token|access[-_]?token)=)[^&#]*", re.I)


def redact(locator: str) -> str:
    """A locator as it may be written down. A key in a query string is removed.

    Defence in depth: routes attach their credentials to a session rather than a
    URL, but an attempt's locator is copied into the ledger and every export made
    from it, and one mistake there is permanent.
    """
    return _SECRET_PARAM.sub(r"\1[redacted]", locator or "")


class _Route:
    """A route is a member of ``RetrievalRoute``; what is known about it is its entry in the configuration.

    The name an attempt is recorded under, the route's licence and note, the
    service it calls and that service's addresses all come from there, so a
    route class holds how the service is asked and how its answer is read.
    """

    route: RetrievalRoute

    @property
    def name(self) -> str:
        return self.route.value

    @property
    def definition(self) -> Route:
        return config().fulltext.routes[self.route]

    @property
    def service(self) -> Service:
        """The website this route asks. Only a network route has one."""
        named = self.definition.service
        if named is None:
            raise LookupError(f"{self.name} calls no service")
        return config().service(named)


class SuppliedArtifactRoute(_Route):
    """Files the reviewer put in the review's artifacts directory. Tried first: free and certain."""

    route = RetrievalRoute.SUPPLIED_ARTIFACT

    def __init__(self, artifacts: Any) -> None:
        self.artifacts = artifacts

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        path = self.artifacts.get(record_key) if self.artifacts is not None else None
        return [Candidate(self.name, str(path), "file", note=self.definition.note,
                          trusted=True)] if path else []


class LookupFailed(RuntimeError):
    """A route could not ask its service where a copy is.

    Not the service answering that it has none. Raised, the retrieval records
    it as an error attempt for the route; answered as an empty list, it read as
    "no open-access copy" for a report whose copy sat behind a service that was
    down. The message names the status or the error's type and never the URL:
    a query can carry a key or a contact address, and the message is written
    into the ledger.
    """


class _HttpRoute(_Route):
    def __init__(self, session: Any = None) -> None:
        self.session = session if session is not None else web.session()

    @property
    def timeout(self) -> tuple[float, float]:
        return config().http.timeout

    def _json(self, url: str, params: dict[str, Any] | None = None) -> Any | None:
        """The service's JSON answer, or None where it has no record of the work.

        Unpaywall and OpenAlex answer 404 for a DOI they do not know, which is
        that answer. Anything else short of JSON is a :class:`LookupFailed`.
        """
        try:
            response = self.session.get(url, params=params or {}, timeout=self.timeout)
        except OSError as exc:  # requests' ConnectionError and Timeout are both OSErrors
            raise LookupFailed(type(exc).__name__) from exc
        status = getattr(response, "status_code", 200)
        if status in (404, 410):
            return None
        if status >= 400:
            raise LookupFailed(f"HTTP {status}")
        try:
            return response.json()
        except ValueError as exc:
            raise LookupFailed("the answer was not JSON") from exc


class EuropePmcRoute(_HttpRoute):
    """Europe PMC's open-access subset, which publishes full text for OA articles."""

    route = RetrievalRoute.EUROPE_PMC_OA

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        doi, pmid = (record.get("doi") or "").strip(), (record.get("pmid") or "").strip()
        pmcid = (record.get("identifiers") or {}).get("pmcid")
        if not pmcid:
            query = f'DOI:"{doi}"' if doi else (f"EXT_ID:{pmid}" if pmid else "")
            if not query:
                return []
            payload = self._json(self.service.endpoint("search"),
                                 {"query": query, "format": "json", "resultType": "core", "pageSize": 1})
            if payload is None:
                return []
            results = (payload.get("resultList") or {}).get("result") or []
            if not results:
                return []
            item = results[0]
            if str(item.get("isOpenAccess", "N")).upper() != "Y":
                return []
            pmcid = item.get("pmcid")
        if not pmcid:
            return []
        return [Candidate(self.name, self.service.endpoint("fulltext", pmcid=str(pmcid)),
                          licence=self.definition.licence, note=self.definition.note)]


class PmcRoute(_HttpRoute):
    """PubMed Central's full text, as NCBI's E-utilities serve it.

    Europe PMC mirrors PubMed Central, but its full-text service answered HTTP
    500 for every PMC article of five MedSR-Bench reviews on the day they ran,
    and it never serves the author manuscripts that funders' public-access
    policies deposit there. PMC's own article pages answer a program with a
    browser challenge, so a PMC link is no copy either. NCBI's ``efetch`` gives
    the same JATS for the open-access subset and those manuscripts, and for
    anything else only the article's record, which :meth:`partial` refuses.
    """

    route = RetrievalRoute.PMC_OA
    #: JATS with no ``<body>`` is the article's front matter: NCBI says in a comment
    #: that the publisher does not allow the full text, and sends the rest.
    BODY = b"<body"

    def _pmcid(self, record: dict[str, Any]) -> str | None:
        known = str((record.get("identifiers") or {}).get("pmcid") or "").upper().removeprefix("PMC")
        if known.isdigit():
            return known
        doi, pmid = (record.get("doi") or "").strip(), (record.get("pmid") or "").strip()
        term = f"{pmid}[pmid]" if pmid else (f'"{doi}"[doi]' if doi else "")
        if not term:
            return None
        payload = self._json(self.service.endpoint("esearch"), {"db": "pmc", "term": term, "retmode": "json"})
        found = ((payload or {}).get("esearchresult") or {}).get("idlist") or []
        # A DOI or PMID names one article; more than one hit is not that article.
        return str(found[0]) if len(found) == 1 and str(found[0]).isdigit() else None

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        pmcid = self._pmcid(record)
        if not pmcid:
            return []
        return [Candidate(self.name, f"{self.service.endpoint('efetch')}?db=pmc&id={pmcid}",
                          licence=self.definition.licence, note=f"{self.definition.note}, PMC{pmcid}")]

    def partial(self, headers: Any, data: bytes) -> str | None:
        """Why this answer is not the article's full text, or ``None`` when it is."""
        if self.BODY not in data:
            return "PubMed Central sent the article's record without its full text; its publisher does not allow it"
        return None


class ArxivRoute(_HttpRoute):
    """The paper as posted to arXiv, where the record carries an arXiv number. Nothing is looked up."""

    route = RetrievalRoute.ARXIV_OA

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        from kherad.agents.fulltext.identifier_lookup import arxiv_id
        number = arxiv_id(record)
        if not number:
            return []
        return [Candidate(self.name, self.service.endpoint("pdf", arxiv_id=number), licence=self.definition.licence,
                          note=self.definition.note)]


class UnpaywallRoute(_HttpRoute):
    """Unpaywall reports legal open-access locations for a DOI. Requires a contact email."""

    route = RetrievalRoute.UNPAYWALL_OA

    def __init__(self, email: str, session: Any = None) -> None:
        super().__init__(session)
        self.email = email

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        doi = (record.get("doi") or "").strip()
        if not doi:
            return []
        payload = self._json(self.service.endpoint("work", doi=doi), {"email": self.email})
        if payload is None:
            return []
        out: list[Candidate] = []
        locations = [payload.get("best_oa_location")] + list(payload.get("oa_locations") or [])
        for location in locations:
            if not location:
                continue
            # Every open copy it knows, repository and preprint versions included,
            # each named by its version so a reader knows which one was read.
            note = ", ".join(str(v) for v in (location.get("host_type"), location.get("version")) if v) or None
            for url in (location.get("url_for_pdf"), location.get("url")):
                if url and not any(candidate.locator == url for candidate in out):
                    out.append(Candidate(self.name, url, licence=location.get("license") or self.definition.licence,
                                         note=note))
        return out[:6]


class OpenAlexRoute(_HttpRoute):
    """OpenAlex records the best open-access location for a work."""

    route = RetrievalRoute.OPENALEX_OA

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        doi = (record.get("doi") or "").strip()
        if not doi:
            return []
        from kherad.agents.fulltext.identifier_lookup import openalex_params
        payload = self._json(self.service.endpoint("work_by_doi", doi=doi), openalex_params())
        if payload is None:
            return []
        if not payload.get("open_access", {}).get("is_oa"):
            return []
        # The best location first, then every other open one: a preprint server or
        # a repository often holds a copy the publisher's page will not hand over.
        locations = [payload.get("best_oa_location")] + list(payload.get("locations") or [])
        out: list[Candidate] = []
        for location in locations:
            if not location or not location.get("is_oa", True):
                continue
            source = ((location.get("source") or {}).get("display_name"))
            note = ", ".join(str(v) for v in (source, location.get("version")) if v) or None
            for url in (location.get("pdf_url"), location.get("landing_page_url")):
                if url and not any(candidate.locator == url for candidate in out):
                    out.append(Candidate(self.name, url, licence=location.get("license") or self.definition.licence,
                                         note=note))
        return out[:6]


class _KeyedRoute(_HttpRoute):
    """An HTTP route that authenticates.

    The credential is attached to this route's own session — as a header, or as
    a parameter the session merges into every request — and never to the URL a
    candidate carries. That distinction matters: the locator is written into the
    review's provenance, so a key placed there would be copied into the ledger,
    the state document and every export made from them.
    """

    def __init__(self, session: Any = None, *, headers: dict[str, str] | None = None,
                 params: dict[str, str] | None = None) -> None:
        super().__init__(session)
        if headers:
            self.session.headers.update(headers)
        if params:
            merged = dict(getattr(self.session, "params", None) or {})
            merged.update(params)
            self.session.params = merged


class ElsevierRoute(_KeyedRoute):
    """ScienceDirect article retrieval for what the key is entitled to, as Elsevier's full-text XML.

    Elsevier answers for subscribed content as well as open access, which is why
    it is worth trying after the open-access routes rather than instead of them.
    XML, not PDF: a key can be entitled to the full-text XML of an article whose
    PDF it gets only the first page of, and the XML carries its tables as text.
    """

    route = RetrievalRoute.ELSEVIER_API
    #: Where Elsevier says it cut an answer short. Without an entitlement it still
    #: answers 200 with a PDF -- of the article's first page -- and says so only
    #: here. That page was stored as the paper, confirmed by its title, and the
    #: review judged and extracted thirteen pages of trial from it.
    STATUS_HEADER = "X-ELS-Status"
    #: The element that holds the article itself. An answer without it is the
    #: article's record -- title, abstract, identifiers -- and not its text.
    FULL_TEXT = b"<originalText"

    def __init__(self, api_key: str, session: Any = None) -> None:
        super().__init__(session, headers={"X-ELS-APIKey": api_key, "Accept": "text/xml"})

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        doi = (record.get("doi") or "").strip()
        if not doi:
            return []
        return [Candidate(self.name, self.service.endpoint("article_by_doi", doi=doi),
                          licence=self.definition.licence, note=self.definition.note)]

    def partial(self, headers: Any, data: bytes) -> str | None:
        """Why this answer is only part of the article, or ``None`` when it is the whole of it."""
        status = str((headers or {}).get(self.STATUS_HEADER) or "")
        if "limited" in status.lower():
            return f"the publisher sent only part of the article: {status}"
        if not data.startswith(b"%PDF-") and self.FULL_TEXT not in data:
            return "the publisher sent the article's record without its full text"
        return None


class SpringerRoute(_KeyedRoute):
    """Springer Nature's open-access full text, as JATS XML."""

    route = RetrievalRoute.SPRINGER_OA

    def __init__(self, api_key: str, session: Any = None) -> None:
        super().__init__(session, params={"api_key": api_key})

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        doi = (record.get("doi") or "").strip()
        if not doi:
            return []
        return [Candidate(self.name, self.service.endpoint("openaccess_jats"), licence=self.definition.licence)]

    def request_params(self, record: dict[str, Any]) -> dict[str, str]:
        return {"q": f"doi:{(record.get('doi') or '').strip()}"}


class WileyRoute(_KeyedRoute):
    """Wiley's text-and-data-mining endpoint, which returns the article PDF."""

    route = RetrievalRoute.WILEY_TDM

    def __init__(self, token: str, session: Any = None) -> None:
        super().__init__(session, headers={"Wiley-TDM-Client-Token": token})

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        doi = (record.get("doi") or "").strip()
        if not doi:
            return []
        return [Candidate(self.name, self.service.endpoint("tdm_article", doi=doi),
                          licence=self.definition.licence, note=self.definition.note)]


class CoreRoute(_KeyedRoute):
    """CORE aggregates open-access copies held in institutional repositories."""

    route = RetrievalRoute.CORE_OA

    def __init__(self, api_key: str, session: Any = None) -> None:
        super().__init__(session, headers={"Authorization": f"Bearer {api_key}"})

    def candidates(self, record_key: str, record: dict[str, Any]) -> list[Candidate]:
        doi = (record.get("doi") or "").strip()
        if not doi:
            return []
        payload = self._json(self.service.endpoint("search"), {"q": f'doi:"{doi}"', "limit": 1})
        if payload is None:
            return []
        for work in (payload.get("results") or [])[:1]:
            url = work.get("downloadUrl") or (work.get("sourceFulltextUrls") or [None])[0]
            if url:
                return [Candidate(self.name, url, licence=self.definition.licence)]
        return []


def default_routes(artifacts: Any, *, session: Any = None, unpaywall_email: str | None = None,
                   enable_network: bool | None = None) -> list[Any]:
    """Supplied files first, then every route the configured credentials allow.

    Open access before licensed APIs: an open copy costs nobody an entitlement
    and is the copy a reader of the review can fetch for themselves.
    """
    routes: list[Any] = [SuppliedArtifactRoute(artifacts)]
    chosen = settings().fulltext
    email = unpaywall_email or chosen.unpaywall_email
    if enable_network is None:
        enable_network = chosen.network or bool(email)
    if not enable_network:
        return routes

    def key(route: RetrievalRoute) -> str | None:
        """The deployment's credential for a route that needs one, from the variable its configuration names."""
        return credential(config().fulltext.routes[route].credential)

    routes.append(EuropePmcRoute(session))
    routes.append(PmcRoute(session))
    routes.append(ArxivRoute(session))
    if springer := key(RetrievalRoute.SPRINGER_OA):
        routes.append(SpringerRoute(springer, session))
    if core := key(RetrievalRoute.CORE_OA):
        routes.append(CoreRoute(core, session))
    if email:
        routes.append(UnpaywallRoute(email, session))
    routes.append(OpenAlexRoute(session))
    if elsevier := key(RetrievalRoute.ELSEVIER_API):
        routes.append(ElsevierRoute(elsevier, session))
    if wiley := key(RetrievalRoute.WILEY_TDM):
        routes.append(WileyRoute(wiley, session))
    return routes
