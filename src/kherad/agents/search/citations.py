"""Citation searching over OpenAlex: a study's reference list, and the papers citing it.

PRISMA 2020 reports this under "identification of studies via other methods".
It is mechanical -- which papers a study cites, and which cite it, is a fact
OpenAlex holds, not a judgment -- so there is deliberately no model here. What
the method finds is screened like any other record.

Every record comes back with ``source="citation_chasing"``: the occurrence table
counts that source as another method, never as a database search.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kherad.agents.search.adapters import SearchDatabase, _doi, _text, abstract_from_index
from kherad.agents.search.models import BibliographicRecord
from kherad.domain.services import ExternalService
from kherad.infrastructure.config import config

#: OpenAlex's works collection, from the configuration: where it is, and what a chase cites as its source.
OPENALEX = config().service(ExternalService.OPENALEX)
WORKS = OPENALEX.endpoint("works")
SOURCE = "citation_chasing"
#: OpenAlex accepts up to 100 values in one OR filter; 50 keeps URLs short.
CHUNK = 50
FIELDS = ("id,doi,title,display_name,publication_year,publication_date,type,authorships,ids,"
          "abstract_inverted_index,primary_location")


@dataclass
class Candidate:
    """One work the citation graph returned, with the OpenAlex type a filter reads."""

    record: BibliographicRecord
    work_type: str | None = None


@dataclass
class Chase:
    """What one seed yielded in one direction."""

    seed: str
    direction: str  # backward | forward
    work_id: str | None = None
    candidates: list[Candidate] = field(default_factory=list)
    available: int | None = None
    truncated: bool = False
    error: str | None = None


def openalex_record(item: dict[str, Any], source: str = SOURCE) -> BibliographicRecord:
    ids = item.get("ids") or {}
    venue = ((item.get("primary_location") or {}).get("source") or {}).get("display_name")
    pmid = _text(ids.get("pmid"))
    if pmid:
        pmid = pmid.rstrip("/").rsplit("/", 1)[-1]
    return BibliographicRecord(
        title=str(item.get("title") or item.get("display_name") or "").strip(), source=source,
        authors=[a.get("author", {}).get("display_name", "") for a in item.get("authorships") or []],
        journal=_text(venue),
        # The full date when OpenAlex has it, so a date limit can be applied to the day.
        publication_date=_text(item.get("publication_date"))
        or (str(item["publication_year"]) if item.get("publication_year") else None),
        doi=_doi(item.get("doi")), pmid=pmid, url=_text(item.get("id")),
        abstract=abstract_from_index(item.get("abstract_inverted_index")),
        identifiers={"openalex": str(item["id"])} if item.get("id") else {},
    )


def candidate(item: dict[str, Any]) -> Candidate:
    return Candidate(openalex_record(item), _text(item.get("type")))


def _short(work_id: str) -> str:
    return str(work_id).rstrip("/").rsplit("/", 1)[-1]


class OpenAlexCitations(SearchDatabase):
    """The citation graph around one known work. Uses the adapters' retrying transport."""

    name = "openalex_citations"

    def __init__(self, *, mailto: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # OpenAlex's polite pool: faster and more reliable for callers who say who they are.
        self.mailto = mailto

    def _params(self, **params: Any) -> dict[str, Any]:
        return {**params, **({"mailto": self.mailto} if self.mailto else {})}

    def work(self, *, doi: str | None = None, pmid: str | None = None) -> dict[str, Any]:
        if doi:
            key = f"doi:{doi}"
        elif pmid:
            key = f"pmid:{pmid}"
        else:
            raise ValueError("the study has neither a DOI nor a PubMed ID to look it up by")
        return self._get(f"{WORKS}/{key}", self._params(select="id,referenced_works,cited_by_count")).json()

    def references(self, work: dict[str, Any], *, limit: int) -> tuple[list[Candidate], int, bool]:
        """The works this one cites, as far as OpenAlex matched them."""
        cited = [_short(w) for w in work.get("referenced_works") or []]
        records: list[Candidate] = []
        for start in range(0, min(len(cited), limit), CHUNK):
            chunk = cited[start:min(start + CHUNK, limit)]
            data = self._get(WORKS, self._params(filter="ids.openalex:" + "|".join(chunk),
                                                 per_page=len(chunk), select=FIELDS)).json()
            records.extend(candidate(item) for item in data.get("results") or [])
        return records, len(cited), len(cited) > limit

    def citing(self, work: dict[str, Any], *, limit: int) -> tuple[list[Candidate], int, bool]:
        """The works that cite this one, in OpenAlex's default order, up to ``limit``.

        A much-cited study can have tens of thousands; the cap is reported, never hidden.
        """
        records: list[Candidate] = []
        # One page size throughout: OpenAlex places page n at (n - 1) * per_page, so
        # shrinking the last request re-fetches rows already held and skips others.
        size, total, page = min(200, limit), 0, 1
        while len(records) < limit:
            data = self._get(WORKS, self._params(filter=f"cites:{_short(work['id'])}", per_page=size,
                                                 page=page, select=FIELDS)).json()
            total = int((data.get("meta") or {}).get("count") or 0)
            batch = data.get("results") or []
            records.extend(candidate(item) for item in batch)
            if len(batch) < size or page * size >= total:
                break
            page += 1
        records = records[:limit]
        return records, total, total > len(records)

    def chase(self, seed: str, record: dict[str, Any], directions: list[str], *,
              max_references: int, max_citing: int) -> list[Chase]:
        """Every requested direction for one seed; a failure is reported, not raised."""
        try:
            work = self.work(doi=_doi(record.get("doi")), pmid=_text(record.get("pmid")))
        except Exception as exc:
            return [Chase(seed, d, error=f"not found in OpenAlex: {exc}"[:300]) for d in directions]
        results = []
        for direction in directions:
            chase = Chase(seed, direction, work_id=_short(work.get("id") or ""))
            try:
                fetch = self.references if direction == "backward" else self.citing
                limit = max_references if direction == "backward" else max_citing
                chase.candidates, chase.available, chase.truncated = fetch(work, limit=limit)
            except Exception as exc:
                chase.error = f"{type(exc).__name__}: {exc}"[:300]
            results.append(chase)
        return results
