"""A record from a general database keeps its abstract.

OpenAlex and Crossref return one and the search adapters did not read it, so a record
from either was screened on its title alone, which a record from PubMed never is: the
databases a review outside health depends on gave the screeners less to judge.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from kherad.agents.search.adapters import ArxivAdapter, CrossrefAdapter, OpenAlexAdapter, plain_abstract


class Answering:
    """An adapter's HTTP call, answered from here; a test touches no network."""

    def __init__(self, payload):
        self.payload = payload

    def __call__(self, url, params=None, **kwargs):
        self.params = params
        return SimpleNamespace(json=lambda: self.payload, text=self.payload)


def asked(adapter_class, payload):
    adapter = adapter_class.__new__(adapter_class)
    adapter._get = Answering(payload)
    adapter.__class__ = type("Offline", (adapter_class,), {"service": SimpleNamespace(endpoint=lambda name: "x")})
    return adapter.search("q").records


class TheAbstractIsKept(unittest.TestCase):
    def test_openalex_gives_words_by_position_and_they_are_put_back_in_order(self):
        work = {"id": "https://openalex.org/W1", "title": "GaN converters", "publication_year": 2024,
                "primary_location": {"source": {"display_name": "IEEE Trans. Power Electron."}},
                "abstract_inverted_index": {"a": [1], "We": [0], "converter.": [3], "GaN": [2]}}
        (with_one, without) = asked(OpenAlexAdapter, {"results": [work, {"id": "W2", "title": "No abstract"}], "meta": {"count": 2}})
        self.assertEqual(with_one.abstract, "We a GaN converter.")
        self.assertEqual(with_one.journal, "IEEE Trans. Power Electron.")
        self.assertIsNone(without.abstract)

    def test_crossref_gives_markup_and_the_text_is_kept(self):
        item = {"title": ["Defect prediction"], "DOI": "10.1/X",
                "abstract": "<jats:title>Abstract</jats:title><jats:p>We test <jats:italic>models</jats:italic> &amp; data.</jats:p>"}
        (with_one, without) = asked(CrossrefAdapter, {"message": {"items": [item, {"title": ["None"]}], "total-results": 2}})
        self.assertEqual(with_one.abstract, "We test models & data.")
        self.assertIsNone(without.abstract)

    def test_nothing_to_read_is_no_abstract(self):
        for value in (None, "", "  ", "<jats:p> </jats:p>", 5):
            with self.subTest(value=value):
                self.assertIsNone(plain_abstract(value))


FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="NS-ATOM" xmlns:opensearch="NS-SEARCH" xmlns:arxiv="NS-ARXIV">
  <opensearch:totalResults>250</opensearch:totalResults>
  <entry><id>http://arxiv.org/abs/2506.09108v2</id><published>2025-06-10T12:00:00Z</published>
    <title>Detecting vulnerabilities
      with graph networks</title><summary>  We train a model
      on source code. </summary>
    <author><name>Ada Lovelace</name></author><author><name>C Babbage</name></author>
    <arxiv:journal_ref>ICSE 2026</arxiv:journal_ref></entry>
  <entry><id>http://arxiv.org/abs/2401.00001v1</id><published>2024-01-01T00:00:00Z</published>
    <title>Published elsewhere</title><summary>s</summary><arxiv:doi>10.1109/TSE.2024.1</arxiv:doi></entry>
  <entry><id>http://arxiv.org/api/errors#incorrect_id</id><title></title><summary>bad query</summary></entry>
</feed>"""


class ArxivIsSearched(unittest.TestCase):
    """The server most of computer science and physics is first posted to was not searched at all."""

    def test_a_record_carries_its_number_its_abstract_and_a_doi(self):
        first, second = asked(ArxivAdapter, FEED)
        self.assertEqual((first.title, first.abstract), ("Detecting vulnerabilities with graph networks", "We train a model on source code."))
        self.assertEqual((first.authors, first.journal, first.publication_date),
                         (["Ada Lovelace", "C Babbage"], "ICSE 2026", "2025-06-10"))
        self.assertEqual((first.identifiers, first.doi), ({"arxiv": "2506.09108"}, "10.48550/arxiv.2506.09108"),
                         "the version is not part of the number, and arXiv's own DOI stands where no other is given")
        self.assertEqual(second.doi, "10.1109/tse.2024.1", "the published version's DOI where arXiv knows it")

    def test_the_route_to_its_full_text_follows_from_the_number(self):
        from kherad.agents.fulltext.routes import ArxivRoute
        route = ArxivRoute(session=object())
        for record in ({"identifiers": {"arxiv": "2506.09108"}}, {"doi": "10.48550/arxiv.2506.09108"},
                       {"url": "https://arxiv.org/abs/2506.09108v2"}, {"journal": "arXiv:2506.09108"}):
            with self.subTest(record=record):
                (candidate,) = route.candidates("k", record)
                self.assertTrue(candidate.locator.endswith("/pdf/2506.09108"), candidate.locator)
        self.assertEqual(route.candidates("k", {"doi": "10.1109/tse.2024.1", "title": "Not on arXiv"}), [])


if __name__ == "__main__":
    unittest.main()
