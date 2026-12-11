"""Full-text retrieval that tries legal routes, inspects what arrived, and recovers.

The previous retriever had one route and no inspection: whatever a path pointed
at became the full text. A landing page saved as ``paper.pdf``, a truncated
download, or the wrong article all passed silently into eligibility assessment
and extraction, which is how a review ends up quoting evidence from a document
it never actually had.

This version behaves like an agent in the way that matters here. It enumerates
candidate routes for a record, tries them in order, inspects what came back,
classifies the failure, and chooses its next route accordingly. Every attempt is
recorded, so a reviewer can see what was tried and why it failed. The routes
are in :mod:`routes`, and the checks on what came back in :mod:`inspection`.

Deliberately *not* an LLM. Route ordering, HTTP status handling, content
sniffing and identity matching are mechanical decisions with correct answers; a
model would add cost, latency and non-determinism without deciding anything
better. Agency here means tool choice, result inspection and recovery, not
generation.

Access boundaries, which are not negotiable:

* Open-access routes come first. Licensed publisher APIs (Elsevier, Wiley
  TDM) are tried after them, and only when the deployment has set that
  publisher's own key or token: they return what the key is entitled to, and
  the candidate says so. Nothing here borrows credentials it was not given,
  follows an institutional proxy, or works around an access control.
* A 401 or 403 ends that route immediately. It is never retried and never
  worked around; the record is reported as not retrieved so a human decides.
* Network routes are opt-in. With none configured, only files the reviewer
  supplied are used.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin

from kherad.agents.fulltext.inspection import classify, examine
from kherad.agents.fulltext.routes import Candidate, default_routes, redact
from kherad.domain.contracts import Action, Observation
from kherad.domain.services import ExternalService, RetrievalRoute
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.config import config

MAX_BYTES = 60 * 1024 * 1024


@dataclass
class Attempt:
    route: str
    locator: str
    outcome: str  # obtained | not_found | access_denied | wrong_document | unusable | error
    reason: str | None = None
    size: int | None = None
    content_type: str | None = None

    def __post_init__(self) -> None:
        self.locator = redact(self.locator)


@dataclass
class RetrievalResult:
    available: bool
    source: str | None = None
    artifact_path: str | None = None
    artifact_hash: str | None = None
    failure_reason: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    verified: bool = False
    verification: str | None = None
    licence: str | None = None
    #: What the agents read. A PDF is converted to Markdown when it is stored;
    #: ``text_available`` is False when that failed (a scanned image), and the
    #: eligibility step then records the report as not readable rather than
    #: assessing it on noise.
    text_path: str | None = None
    text_chars: int | None = None
    text_available: bool | None = None
    text_note: str | None = None
    #: Which copy was read -- a repository's accepted manuscript, a preprint --
    #: when the route said, because it is not always the version of record.
    copy_note: str | None = None
    #: The DOI, title and abstract the document prints about itself, read from
    #: it (``details.document_details``), never copied from the record.
    document_details: dict[str, Any] | None = None
    #: Whether that is the record's paper: ``confirmed``, ``mismatch`` or
    #: ``unconfirmed``, with the reason. A mismatch is assessed with a warning.
    identity: dict[str, Any] | None = None


# ------------------------------------------------------- following a lead
#: Copies found by following another copy's page: a landing page's PDF link, or
#: the Europe PMC full text behind a PubMed Central link. Bounded per record.
MAX_DERIVED = 4
_PMC = re.compile(r"(?:pmc\.ncbi\.nlm\.nih\.gov/articles/|ncbi\.nlm\.nih\.gov/pmc/articles/|"
                  r"europepmc\.org/(?:abstract|article)/PMC/?)(PMC\d+)", re.I)
_PDF_META = (re.compile(r'<meta[^>]*name=["\']citation_pdf_url["\'][^>]*content=["\']([^"\']+)', re.I),
             re.compile(r'<meta[^>]*content=["\']([^"\']+)["\'][^>]*name=["\']citation_pdf_url', re.I),
             re.compile(r'<link[^>]*type=["\']application/pdf["\'][^>]*href=["\']([^"\']+)', re.I),
             re.compile(r'<link[^>]*href=["\']([^"\']+)["\'][^>]*type=["\']application/pdf', re.I))
_REFRESH = re.compile(r'<meta[^>]*http-equiv=["\']refresh["\'][^>]*content="[^"]*?url=\'?([^"\'>]+)', re.I)
#: The TDM Reservation Protocol (W3C TDMRep): the publisher reserves text and data
#: mining of this page. Not a login, but the same kind of signal: a program does
#: not follow such a page into the publisher's site.
_TDM_RESERVED = re.compile(r'<meta[^>]*name=["\']tdm-reservation["\'][^>]*content=["\']1', re.I)


def tdm_reserved(page: bytes) -> bool:
    return bool(_TDM_RESERVED.search(page[:200_000].decode("utf-8", errors="replace")))


def europe_pmc_copy(route: str, locator: str) -> Candidate | None:
    """The Europe PMC full text of a PubMed Central article a link points at.

    PMC's own PDF links answer a program with a browser page. Europe PMC serves
    the same article's full text from its open-access subset, and answers 404
    for anything outside it, so asking cannot reach a closed copy.
    """
    match = _PMC.search(locator or "")
    if not match:
        return None
    pmcid = match.group(1).upper()
    return Candidate(route, config().service(ExternalService.EUROPE_PMC).endpoint("fulltext", pmcid=pmcid),
                     licence=config().fulltext.routes[RetrievalRoute.EUROPE_PMC_OA].licence,
                     note=f"Europe PMC full text of {pmcid}, from {redact(locator)}")


def linked_copies(route: str, page: bytes, base: str) -> list[Candidate]:
    """The PDF a landing page names for itself, or where it redirects to.

    Publishers put the article's own PDF in ``citation_pdf_url`` for indexers;
    a redirect page names its target in a meta refresh. Nothing else on the page
    is followed: a link the page does not declare as its full text is a guess.
    """
    text = page[:400_000].decode("utf-8", errors="replace")
    found = [m.group(1) for pattern in _PDF_META for m in pattern.finditer(text)]
    found += [m.group(1).strip() for m in _REFRESH.finditer(text)]
    out: list[Candidate] = []
    for raw in found:
        url = urljoin(base, html_lib.unescape(raw.strip()))
        if url.startswith(("http://", "https://")) and url != base and all(c.locator != url for c in out):
            out.append(Candidate(route, url, note=f"linked from the landing page {redact(base)}"))
    return out[:2]


# ---------------------------------------------------------------------- tool
class FullTextRetriever:
    """Try each legal route in turn, inspect what arrives, and recover per failure."""

    name = "fulltext_retriever"

    def __init__(self, artifacts: dict[str, str | Path] | Any | None, destination: str | Path,
                 downloader: Any = None, *, routes: Iterable[Any] | None = None, session: Any = None,
                 unpaywall_email: str | None = None, enable_network: bool | None = None,
                 max_candidates: int = 6) -> None:
        if artifacts is None or isinstance(artifacts, dict):
            resolver: Any = _DictResolver({key: Path(value) for key, value in (artifacts or {}).items()})
        else:  # a resolver object with .get(record_key) -> Path | None
            resolver = artifacts
        self.artifacts = resolver
        self.destination = Path(destination)
        self.downloader = downloader
        self.max_candidates = max_candidates
        self.routes = list(routes) if routes is not None else default_routes(
            resolver, session=session, unpaywall_email=unpaywall_email, enable_network=enable_network)
        #: Identifiers found for records that had none, by record key. Shared with
        #: the copies a phase agent makes per route, so a record is looked up once.
        self._lookups: dict[str, dict[str, Any] | None] = {}

    #: The record the current retrieval is for, so a route that needs the DOI in
    #: a query parameter rather than the path can reach it without it appearing
    #: in the candidate's locator.
    _current_record: dict[str, Any] = {}

    def _record_for(self, candidate: Candidate) -> dict[str, Any]:
        return self._current_record

    # -------------------------------------------------------------- fetching
    def _read_candidate(self, candidate: Candidate) -> tuple[bytes | None, str | None, Attempt | None]:
        """Return ``(data, content_type, failed_attempt)``; exactly one of data / attempt is set."""
        if candidate.kind == "file":
            path = Path(candidate.locator)
            if not path.is_file():
                return None, None, Attempt(candidate.route, candidate.locator, "not_found",
                                           "the supplied path is not a file")
            data = path.read_bytes()[:MAX_BYTES]
            return data, None, None

        route = next((item for item in self.routes if getattr(item, "name", None) == candidate.route), None)
        session = getattr(route, "session", None)
        if session is None:
            return None, None, Attempt(candidate.route, candidate.locator, "error", "no HTTP session available")
        params = getattr(route, "request_params", None)
        query = params(self._record_for(candidate)) if callable(params) else None
        for attempt_number in range(2):
            try:
                response = session.get(candidate.locator, timeout=config().http.download_timeout, stream=False,
                                       **({"params": query} if query else {}))
            except Exception as exc:
                if attempt_number == 0:
                    time.sleep(0.5)
                    continue
                return None, None, Attempt(candidate.route, candidate.locator, "error",
                                           f"{type(exc).__name__}: {exc}")
            status = getattr(response, "status_code", 200)
            if status in (401, 403):
                # Access controls are respected, never retried and never worked around.
                return None, None, Attempt(candidate.route, candidate.locator, "access_denied",
                                           f"HTTP {status}: this copy is not openly accessible")
            if status in (404, 410):
                return None, None, Attempt(candidate.route, candidate.locator, "not_found", f"HTTP {status}")
            if status == 429 or status >= 500:
                if attempt_number == 0:
                    time.sleep(1.0)
                    continue
                return None, None, Attempt(candidate.route, candidate.locator, "error",
                                           f"HTTP {status} after a retry")
            data = getattr(response, "content", b"") or b""
            content_type = (getattr(response, "headers", {}) or {}).get("Content-Type")
            # A route that can tell part of an article from the whole says so. A
            # part is not the paper: the report is not retrieved, as on a 403.
            partial = getattr(route, "partial", None)
            cut = partial(getattr(response, "headers", {}), data) if callable(partial) else None
            if cut:
                return None, None, Attempt(candidate.route, candidate.locator, "access_denied", cut,
                                           size=len(data), content_type=content_type)
            # Where the request ended up, so a landing page's relative links resolve.
            final = getattr(response, "url", None)
            self._last_url = final if isinstance(final, str) and final else candidate.locator
            return data[:MAX_BYTES], content_type, None
        return None, None, Attempt(candidate.route, candidate.locator, "error", "unreachable")

    def _store(self, record_key: str, data: bytes, kind: str) -> tuple[str, str, dict[str, Any]]:
        self.destination.mkdir(parents=True, exist_ok=True)
        suffix = {"pdf": ".pdf", "xml": ".xml", "html": ".html"}.get(kind, ".txt")
        target = self.destination / f"{re.sub(r'[^A-Za-z0-9._-]', '_', record_key)}{suffix}"
        target.write_bytes(data)
        # The text the agents will read is produced here, once, beside the file.
        from kherad.infrastructure.documents import DocumentTextUnavailable, document_text
        try:
            doc = document_text(target, refresh=True)
            # A scan read by OCR says so, and by what: the cache beside the file
            # can be deleted or regenerated, and this entry is in the ledger.
            note = (f"read by OCR ({doc.ocr_reader or 'reader not recorded'})" if doc.ocr
                    else "converted to Markdown" if doc.converted else "plain text")
            text = {"text_path": str(doc.text_path), "text_chars": len(doc.text), "text_available": True,
                    "text_note": note}
        except DocumentTextUnavailable as exc:
            text = {"text_path": None, "text_chars": 0, "text_available": False, "text_note": str(exc)}
        return str(target), hashlib.sha256(data).hexdigest(), text

    def _accept(self, record_key: str, candidate: Candidate, data: bytes, content_type: str | None, note: str,
                attempts: list[Attempt], details: dict[str, Any] | None, match: dict[str, Any] | None,
                *, verified: bool) -> RetrievalResult:
        """Store the copy and say what it is: where it came from, what it says it is."""
        path, digest, text = self._store(record_key, data, classify(data, content_type))
        attempts.append(Attempt(candidate.route, candidate.locator, "obtained", note,
                                size=len(data), content_type=content_type))
        return RetrievalResult(True, source=candidate.route, artifact_path=path, artifact_hash=digest,
                               verified=verified, verification=note, licence=candidate.licence,
                               copy_note=candidate.note, document_details=details, identity=match, **text)

    @staticmethod
    def _expand(candidates: list[Candidate]) -> list[Candidate]:
        """Each candidate, preceded by the Europe PMC full text when it is a PMC link."""
        out: list[Candidate] = []
        for candidate in candidates:
            pmc = europe_pmc_copy(candidate.route, candidate.locator) if candidate.kind == "url" else None
            if pmc is not None and pmc.locator != candidate.locator:
                out.append(pmc)
            out.append(candidate)
        return out

    # ------------------------------------------------------------- execution
    def _look_up(self, record_key: str, record: dict[str, Any], attempts: list[Attempt]) -> dict[str, Any] | None:
        """A DOI for a record that has none, found once and recorded as an attempt."""
        from kherad.agents.fulltext.identifier_lookup import lookup, needs_lookup
        session = next((r.session for r in self.routes if getattr(r, "session", None) is not None), None)
        if not needs_lookup(record) or session is None:
            return None
        lookups = self.__dict__.setdefault("_lookups", {})
        if record_key not in lookups:
            try:
                lookups[record_key] = lookup(record, session)
            except Exception as exc:
                attempts.append(Attempt("identifier_lookup", "", "error", f"{type(exc).__name__}: {exc}"[:200]))
                return None
        found = lookups[record_key]
        attempts.append(Attempt("identifier_lookup", "", "resolved" if found else "not_found",
                                f"{found['doi']} ({found['via']})" if found else
                                "the record has no DOI or PMID, and no exact title match was found for one"))
        return found

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        from kherad.agents.fulltext.identifier_lookup import with_identifiers
        record_key = action.input["record_key"]
        record = action.input.get("record") or ((state.get(StateKey.RECORDS) or {}) or {}).get(record_key, {}) or {}
        attempts: list[Attempt] = []
        result: RetrievalResult | None = None
        found = self._look_up(record_key, record, attempts)
        if found:
            record = {**record, "resolved_identifiers": found}
        # The routes ask with the record's own identifiers, or the resolved ones.
        record = with_identifiers(record) if found else record
        self._current_record = record

        candidates: list[Candidate] = []
        for route in self.routes:
            try:
                candidates.extend(route.candidates(record_key, record))
            except Exception as exc:
                attempts.append(Attempt(getattr(route, "name", "route"), "", "error",
                                        f"looking for a copy failed: {type(exc).__name__}: {exc}"))
            if len(candidates) >= self.max_candidates:
                break

        # A legacy downloader stays supported as a last route.
        if not candidates and self.downloader is not None:
            try:
                download = self.downloader.download_pdf(record)
            except Exception as exc:
                attempts.append(Attempt("downloader", "", "error", f"{type(exc).__name__}: {exc}"))
            else:
                if getattr(download, "success", False) and getattr(download, "filepath", None):
                    candidates.append(Candidate(getattr(download, "source", None) or "downloader",
                                                str(download.filepath), "file"))
                else:
                    attempts.append(Attempt("downloader", "", "error",
                                            getattr(download, "error", None) or "download failed"))

        queue, tried, derived = self._expand(candidates[:self.max_candidates]), set(), 0
        #: The first copy that turned out to be another paper. Other routes are
        #: still tried for the record's own; if none has it, this one is assessed,
        #: with the mismatch as a warning, rather than the report going unread.
        fallback: tuple[Candidate, bytes, str | None, str, dict[str, Any], dict[str, Any]] | None = None
        while queue:
            candidate = queue.pop(0)
            if candidate.locator in tried:
                continue
            tried.add(candidate.locator)
            data, content_type, failure = self._read_candidate(candidate)
            if failure is not None:
                attempts.append(failure)
                continue
            outcome, reason, severity, details, match = examine(data or b"", content_type, record)
            accepted_with_concern = outcome != "obtained" and candidate.trusted and severity == "suspect"
            if outcome != "obtained" and not accepted_with_concern:
                attempts.append(Attempt(candidate.route, candidate.locator, outcome, reason,
                                        size=len(data or b""), content_type=content_type))
                if outcome == "wrong_document" and fallback is None and details is not None and match is not None:
                    fallback = (candidate, data or b"", content_type, reason, details, match)
                # A landing page is a lead, not a dead end: follow what it names as its
                # own full text, next. A publisher access page is not followed.
                page = data or b""
                if outcome == "unusable" and classify(page, content_type) == "html" and tdm_reserved(page):
                    attempts[-1].reason = (f"{reason}; the publisher reserves text and data mining on this page "
                                           "(TDMRep), so its links are not followed")
                    continue
                if outcome == "unusable" and classify(page, content_type) == "html" \
                        and derived < MAX_DERIVED and not candidate.trusted:
                    leads = self._expand(linked_copies(candidate.route, data or b"",
                                                       getattr(self, "_last_url", candidate.locator)))
                    leads = [c for c in leads if c.locator not in tried][:MAX_DERIVED - derived]
                    derived += len(leads)
                    queue[:0] = leads
                continue
            note = reason if not accepted_with_concern else f"accepted as supplied by the reviewer, but {reason}"
            result = self._accept(record_key, candidate, data or b"", content_type, note, attempts, details, match,
                                  verified=(not accepted_with_concern) and "identity confirmed" in reason)
            break

        if result is None and fallback is not None:
            candidate, data, content_type, reason, details, match = fallback
            result = self._accept(record_key, candidate, data, content_type,
                                  f"no copy of the record's own paper was found; assessed with a warning, {reason}",
                                  attempts, details, match, verified=False)
        if result is None:
            reasons = {item.outcome for item in attempts}
            if not attempts:
                failure_reason = "no open-access copy could be located for this record"
            elif "access_denied" in reasons:
                failure_reason = "the only copies found are behind access controls"
            elif "wrong_document" in reasons:
                failure_reason = "a copy was found but it is not this record's document"
            else:
                failure_reason = "; ".join(
                    f"{item.route}: {item.reason}" for item in attempts if item.reason)[:400] or "full text unavailable"
            result = RetrievalResult(False, source=attempts[-1].route if attempts else None,
                                     failure_reason=failure_reason)
        result.attempts = [asdict(item) for item in attempts]

        update = {
            Phase.RETRIEVAL.collection: {record_key: asdict(result)},
            # Kept on the record, beside its own fields and marked as the review's
            # inference, so the next step and the next run do not look it up again.
            **({StateKey.RECORDS: {record_key: {k: v for k, v in record.items() if k not in ("doi", "pmid")}
                                   | {"doi": None, "pmid": None, "resolved_identifiers": found}}}
               if found else {}),
            "prisma": {"retrieval_attempts": int(state.get(StateKey.PRISMA, {}).get("retrieval_attempts", 0)) + 1},
        }
        return Observation(
            True,
            result={"state_update": update, "record_key": record_key, "available": result.available,
                    "attempts": result.attempts},
            source_references=[result.artifact_path] if result.artifact_path else
                              [redact(candidate.locator) for candidate in candidates[:self.max_candidates]],
            uncertainty=result.failure_reason,
        )


class _DictResolver:
    def __init__(self, mapping: dict[str, Path]) -> None:
        self.mapping = mapping

    def get(self, key: str) -> Path | None:
        return self.mapping.get(key)
