"""A record without a DOI or PMID gets one looked up before retrieval, conservatively."""
import tempfile
import unittest

from kherad.agents.fulltext.identifier_lookup import arxiv_id, lookup, needs_lookup, with_identifiers
from kherad.agents.fulltext.retrieval import FullTextRetriever
from kherad.agents.fulltext.routes import Candidate
from kherad.domain.contracts import Action
from kherad.domain.state.keys import Phase, StateKey

TITLE = "SensorLM: Learning the Language of Wearable Sensors"


class Response:
    def __init__(self, payload):
        self.payload, self.status_code = payload, 200

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


class OpenAlex:
    def __init__(self, results):
        self.results, self.asked = results, []

    def get(self, url, params=None, timeout=None):
        self.asked.append(params)
        return Response({"results": self.results})


class Lookup(unittest.TestCase):
    def test_an_arxiv_number_on_the_record_names_the_paper(self):
        record = {"title": TITLE, "journal": "arXiv preprint arXiv:2506.09108"}
        self.assertEqual(arxiv_id(record), "2506.09108")
        found = lookup(record, OpenAlex([]))
        self.assertEqual((found["doi"], found["arxiv"]), ("10.48550/arxiv.2506.09108", "2506.09108"))

    def test_only_an_exact_title_within_a_year_is_accepted(self):
        record = {"title": "Geriatric depression screening via deep learning using activity tracking",
                  "publication_date": "2022"}
        near = {"title": "Geriatric depression screening via deep learning", "doi": "https://doi.org/10.1/near",
                "publication_year": 2022}
        late = {**near, "title": record["title"], "doi": "https://doi.org/10.1/late", "publication_year": 2025}
        exact = {**near, "title": record["title"].upper() + ".", "doi": "https://doi.org/10.1/right",
                 "publication_year": 2023, "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/123"}}
        self.assertIsNone(lookup(record, OpenAlex([near, late])))
        found = lookup(record, OpenAlex([near, late, exact]))
        self.assertEqual((found["doi"], found["pmid"]), ("10.1/right", "123"))
        self.assertIn("exact title", found["via"])

    def test_a_record_with_its_own_identifier_is_not_looked_up(self):
        self.assertFalse(needs_lookup({"doi": "10.1/x"}))
        self.assertFalse(needs_lookup({"pmid": "1"}))
        self.assertTrue(needs_lookup({"title": TITLE}))
        self.assertEqual(with_identifiers({"doi": "10.1/own", "resolved_identifiers": {"doi": "10.1/other"}})["doi"],
                         "10.1/own")


class RetrieverUsesIt(unittest.TestCase):
    def test_the_routes_ask_with_the_found_doi_and_the_record_keeps_it_apart(self):
        asked = []

        class Route:
            name = "openalex_oa"
            session = OpenAlex([])

            def candidates(self, key, record):
                asked.append(record.get("doi"))
                return []

        record = {"title": TITLE, "journal": "arXiv preprint arXiv:2506.09108", "doi": None, "pmid": None}
        with tempfile.TemporaryDirectory() as tmp:
            tool = FullTextRetriever(None, tmp, routes=[Route()])
            obs = tool.execute({StateKey.RECORDS: {"bib:1": record}},
                               Action("retrieve_full_text", tool.name, {"record_key": "bib:1", "record": record}))
        self.assertEqual(asked, ["10.48550/arxiv.2506.09108"])
        stored = obs.result.state_update[StateKey.RECORDS]["bib:1"]
        self.assertIsNone(stored["doi"])  # the source said none; the review's inference is kept apart
        self.assertEqual(stored["resolved_identifiers"]["arxiv"], "2506.09108")
        attempts = obs.result.state_update[Phase.RETRIEVAL.collection]["bib:1"]["attempts"]
        self.assertEqual((attempts[0]["route"], attempts[0]["outcome"]), ("identifier_lookup", "resolved"))

    def test_a_record_that_had_nothing_says_why_nothing_was_sought(self):
        class Route:
            name = "openalex_oa"
            session = OpenAlex([])

            def candidates(self, key, record):
                return [] if not record.get("doi") else [Candidate(self.name, "https://x.example/p.pdf")]

        record = {"title": "An untitled working paper with a long enough title to search", "doi": None}
        with tempfile.TemporaryDirectory() as tmp:
            tool = FullTextRetriever(None, tmp, routes=[Route()])
            obs = tool.execute({}, Action("retrieve_full_text", tool.name, {"record_key": "bib:2", "record": record}))
        entry = obs.result.state_update[Phase.RETRIEVAL.collection]["bib:2"]
        self.assertIn("no DOI or PMID", entry["failure_reason"])
        self.assertNotIn(StateKey.RECORDS, obs.result.state_update)


if __name__ == "__main__":
    unittest.main()
