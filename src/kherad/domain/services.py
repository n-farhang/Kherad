"""The names of what a review reaches outside itself, as closed sets.

A route's or a database's name is written into provenance and into every
review's state, so it is vocabulary, not configuration: adding one is adding
code that talks to it. What is *configurable* about each -- its label, its
addresses, which credential it wants -- is in
``infrastructure/config/defaults.yaml``, keyed by these names, and the loader
refuses a file that names one this module does not have, or leaves one out.

``StrEnum``, so a member is the string that is already stored: a review
written before these existed reads the same, and JSON needs no encoder.
"""
from __future__ import annotations

import re
from enum import StrEnum


class ExternalService(StrEnum):
    """A website or API something here talks to. Each has one entry in the configuration."""

    NCBI_EUTILS = "ncbi_eutils"
    EUROPE_PMC = "europe_pmc"
    OPENALEX = "openalex"
    CROSSREF = "crossref"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    #: The preprint server most of computer science, physics and mathematics is first posted to.
    ARXIV = "arxiv"
    IEEE_XPLORE = "ieee_xplore"
    ELSEVIER = "elsevier"
    SPRINGER_NATURE = "springer_nature"
    WILEY = "wiley"
    CORE = "core"
    UNPAYWALL = "unpaywall"
    #: A trial's registry record: what it said it would measure, and when it said so.
    CLINICALTRIALS_GOV = "clinicaltrials_gov"


class RetrievalRoute(StrEnum):
    """A way a full text can be had. The name is what an attempt is recorded under."""

    SUPPLIED_ARTIFACT = "supplied_artifact"
    EUROPE_PMC_OA = "europe_pmc_oa"
    PMC_OA = "pmc_oa"
    ARXIV_OA = "arxiv_oa"
    SPRINGER_OA = "springer_oa"
    CORE_OA = "core_oa"
    UNPAYWALL_OA = "unpaywall_oa"
    OPENALEX_OA = "openalex_oa"
    ELSEVIER_API = "elsevier_api"
    WILEY_TDM = "wiley_tdm"


class RouteAccess(StrEnum):
    """Whose copy a route returns: the reviewer's own, an open one, or what a licence entitles a key to."""

    SUPPLIED = "supplied"
    OPEN = "open"
    LICENSED = "licensed"


class SearchSource(StrEnum):
    """A bibliographic database a protocol may name. Some are searched from here; the rest are import-only."""

    PUBMED = "pubmed"
    EUROPE_PMC = "europe_pmc"
    OPENALEX = "openalex"
    CROSSREF = "crossref"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    ARXIV = "arxiv"
    IEEE_XPLORE = "ieee_xplore"
    SCOPUS = "scopus"
    ACM_DL = "acm_dl"
    WEB_OF_SCIENCE = "web_of_science"
    EMBASE = "embase"
    COCHRANE_LIBRARY = "cochrane_library"


#: Where a DOI resolves. The DOI system's own address, the same for every paper
#: and every deployment, which is why it is a constant and not a setting.
DOI_RESOLVER = "https://doi.org/"
#: The address DOIs were written with before 2011; still found in exported records.
LEGACY_DOI_RESOLVER = "http://dx.doi.org/"
_DOI_PREFIX = re.compile(r"^https?://(dx\.)?doi\.org/")


def doi_url(doi: str) -> str:
    """The address a DOI resolves at; a DOI already written as an address is not doubled."""
    return DOI_RESOLVER + _DOI_PREFIX.sub("", doi)


def pubmed_url(pmid: str) -> str:
    """A PubMed record's page."""
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
