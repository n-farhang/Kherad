"""Citation searching from the included studies: counted as another method, screened like any record."""
import json
import tempfile
import unittest
from pathlib import Path

from kherad.agents.search.citations import OpenAlexCitations, abstract_from_index
from kherad.agents.search.models import BibliographicRecord
from kherad.application.service import HumanReviewService
from kherad.application.service.citations import filter_reason
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.store import ReviewStateStore

CONFIG = {"review_id": "r", "research_question": "q", "inclusion_criteria": ["adults"],
          "exclusion_criteria": [], "search_sources": ["pubmed"], "search_strategy": {}}


#: W2 is a book and W3 was published in 2010; the rest are 2020 research articles.
KIND = {2: "book"}
DATE = {3: "2010-06-01"}


def work(n, doi=None, **extra):
    return {"id": f"https://openalex.org/W{n}", "doi": f"https://doi.org/{doi or f'10.9/w{n}'}",
            "title": f"Work {n}", "publication_year": 2020, "publication_date": DATE.get(n, "2020-03-01"),
            "type": KIND.get(n, "article"), "ids": {"pmid": f"https://pubmed.ncbi.nlm.nih.gov/{n}"},
            "authorships": [{"author": {"display_name": "A. Author"}}],
            "abstract_inverted_index": {"Sleep": [0], "matters": [1]}, **extra}


class Response:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code}")


class FakeOpenAlex:
    """Seed W1 cites W2..W4 and is cited by W5..W9; any other lookup is a 404."""

    def __init__(self, citing=5):
        self.calls = []
        self.citing = citing

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if url.endswith("/doi:10.1/seed"):
            return Response({"id": "https://openalex.org/W1", "cited_by_count": 5,
                             "referenced_works": [f"https://openalex.org/W{n}" for n in (2, 3, 4)]})
        if url.endswith("/works") and params["filter"].startswith("ids.openalex:"):
            wanted = params["filter"].split(":", 1)[1].split("|")
            return Response({"results": [work(int(w[1:])) for w in wanted]})
        if url.endswith("/works") and params["filter"] == "cites:W1":
            everything = [work(n) for n in range(5, 5 + self.citing)]
            start = (params["page"] - 1) * params["per_page"]
            return Response({"meta": {"count": self.citing},
                             "results": everything[start:start + params["per_page"]]})
        return Response({}, 404)


def service(tmp, records, eligibility=None):
    store = ReviewStateStore(str(Path(tmp) / "review.sqlite3"))
    store.create("r", 1, {"review_config": CONFIG, "records": records, "screening": {},
                          Phase.ELIGIBILITY.collection: eligibility or {}, "status": "running",
                          StateKey.SCREENING_COMPLETE: True})
    svc = HumanReviewService(store=store, review_id="r", default_reviewer="me")
    svc.citation_client = OpenAlexCitations(session=FakeOpenAlex(), max_retries=0)
    return svc


SEED = {"record_key": "10.1/seed", "title": "The seed study", "doi": "10.1/seed"}
INCLUDED = {"10.1/seed": {"report_id": "10.1/seed", StateKey.HUMAN_FINAL_DECISION: {"decision": "include"}}}


class Client(unittest.TestCase):
    def test_references_are_fetched_in_chunks_and_citing_articles_are_capped(self):
        client = OpenAlexCitations(session=FakeOpenAlex(), max_retries=0)
        backward, forward = client.chase("s", SEED, ["backward", "forward"], max_references=2, max_citing=3)
        self.assertEqual([c.record.title for c in backward.candidates], ["Work 2", "Work 3"])
        self.assertEqual((backward.available, backward.truncated), (3, True))
        self.assertEqual([c.record.title for c in forward.candidates], ["Work 5", "Work 6", "Work 7"])
        self.assertEqual((forward.available, forward.truncated), (5, True))
        found = backward.candidates[1]
        self.assertEqual((found.record.source, found.record.doi, found.record.pmid), ("citation_chasing", "10.9/w3", "3"))
        self.assertEqual((found.work_type, found.record.publication_date), ("article", "2010-06-01"))
        self.assertEqual(found.record.abstract, "Sleep matters")

    def test_citing_articles_past_one_page_are_neither_repeated_nor_skipped(self):
        client = OpenAlexCitations(session=FakeOpenAlex(citing=450), max_retries=0)
        (forward,) = client.chase("s", SEED, ["forward"], max_references=10, max_citing=300)
        self.assertEqual([c.record.title for c in forward.candidates], [f"Work {n}" for n in range(5, 305)])
        self.assertEqual((forward.available, forward.truncated), (450, True))

    def test_a_study_openalex_does_not_know_is_reported_not_raised(self):
        client = OpenAlexCitations(session=FakeOpenAlex(), max_retries=0)
        chases = client.chase("x", {"doi": "10.1/unknown"}, ["backward", "forward"],
                              max_references=10, max_citing=10)
        self.assertTrue(all(c.error and "not found" in c.error for c in chases))
        no_id = client.chase("y", {"title": "no identifiers"}, ["backward"], max_references=10, max_citing=10)
        self.assertIn("neither a DOI", no_id[0].error)

    def test_abstracts_are_rebuilt_in_word_order(self):
        self.assertEqual(abstract_from_index({"b": [1, 3], "a": [0], "c": [2]}), "a b c b")
        self.assertIsNone(abstract_from_index(None))


class Filters(unittest.TestCase):
    SETTINGS = {"include_types": ["article"], "date_from": "2015", "date_to": "2021-06-30"}

    def test_a_type_not_asked_for_is_dropped_and_named(self):
        self.assertEqual(filter_reason("book", "2020", self.SETTINGS), "type: book")
        self.assertEqual(filter_reason("review", "2020", self.SETTINGS), "type: review")
        self.assertIsNone(filter_reason(None, "2020", self.SETTINGS))  # no type is not a reason

    def test_dates_are_compared_at_the_coarser_precision(self):
        self.assertEqual(filter_reason("article", "2014-12-31", self.SETTINGS), "outside the date limits")
        self.assertEqual(filter_reason("article", "2021-07-01", self.SETTINGS), "outside the date limits")
        for inside in ("2015-01-01", "2021-06-30", "2021", "2015"):
            self.assertIsNone(filter_reason("article", inside, self.SETTINGS), inside)
        self.assertIsNone(filter_reason("article", None, self.SETTINGS))


class Chasing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_preview_writes_nothing_and_filters_by_reason(self):
        svc = service(self.tmp.name, {"10.1/seed": SEED}, INCLUDED)
        before = svc.store.event_count("r")
        preview = svc.preview_citations({})
        self.assertEqual(preview["settings"]["directions"], ["backward"])  # citing articles are opt-in
        self.assertEqual(preview["retrieved"], 3)
        self.assertEqual(preview["dropped"], {"type: book": 1})
        self.assertEqual([c["title"] for c in preview["candidates"]], ["Work 3", "Work 4"])
        self.assertEqual(svc.store.event_count("r"), before)
        dated = svc.preview_citations({"date_from": "2015"})
        self.assertEqual(dated["dropped"], {"type: book": 1, "outside the date limits": 1})

    def test_the_review_search_dates_are_the_default_window(self):
        svc = service(self.tmp.name, {"10.1/seed": SEED}, INCLUDED)
        svc.store.record_event("r", event_id="d", action="dates",
                               state_update={"search_dates": {"from": "2019-01-01", "to": None}})
        self.assertEqual(svc.preview_citations({})["dropped"]["outside the date limits"], 1)
        self.assertNotIn("outside the date limits", svc.preview_citations({"date_from": ""})["dropped"])

    def test_only_what_the_reviewer_ticks_is_imported_and_the_rest_is_recorded(self):
        svc = service(self.tmp.name, {"10.1/seed": SEED}, INCLUDED)
        preview = svc.preview_citations({"directions": ["backward", "forward"]})
        keep = [c["key"] for c in preview["candidates"] if c["title"] in ("Work 3", "Work 6")]
        result = svc.import_citations({"preview_id": preview["preview_id"], "selected": keep})
        self.assertEqual((result["new_records"], result["set_aside"]), (2, 5))
        state = svc.store.get_state("r")
        self.assertEqual(len(state[StateKey.RECORDS]), 3)
        self.assertEqual(state[StateKey.PRISMA]["identified_from_hand_search"], 2)
        self.assertEqual(state[StateKey.PRISMA]["identified_from_databases"], 0)
        self.assertFalse(state[StateKey.SCREENING_COMPLETE])  # new records go to screening
        self.assertEqual(len(state["screening_reopened_for"]), 2)
        self.assertFalse(state.get("search_truncated"))
        self.assertTrue(all("The seed study" in e["query"] and "OpenAlex W1" in e["query"]
                            for e in state[StateKey.SEARCH_HISTORY]))
        event = [e for e in svc.store.events("r") if e["action"] == "citations_chased"][-1]
        recorded = json.loads(event["input_json"])
        self.assertEqual((recorded["retrieved"], recorded["dropped_by_filter"]), (8, {"type: book": 1}))
        self.assertEqual(len(json.loads(event["output_json"])["set_aside"]), 5)
        with self.assertRaisesRegex(ValueError, "no longer held"):
            svc.import_citations({"preview_id": preview["preview_id"], "selected": keep})

    def test_a_candidate_already_in_the_review_is_recorded_not_added(self):
        existing = {"record_key": "10.9/w3", "title": "Work 3", "doi": "10.9/w3"}
        svc = service(self.tmp.name, {"10.1/seed": SEED, "10.9/w3": existing}, INCLUDED)
        svc._repository().ingest([BibliographicRecord(title="Work 3", source="pubmed", doi="10.9/w3")],
                                 "database query")
        preview = svc.preview_citations({})
        self.assertEqual((preview["new"], preview["already_in_review"]), (1, 1))
        result = svc.import_citations({"preview_id": preview["preview_id"], "selected": []})
        self.assertEqual((result["imported"], result["new_records"], result["set_aside"]), (1, 0, 1))
        occurrences = svc._repository().occurrences_for("10.9/w3")
        self.assertEqual(sorted(o["source"] for o in occurrences), ["citation_chasing", "pubmed"])

    def test_bad_requests_are_refused_before_any_request(self):
        svc = service(self.tmp.name, {"10.1/seed": SEED})
        with self.assertRaisesRegex(ValueError, "no study has been included"):
            svc.preview_citations({})
        for payload, message in (({"seeds": ["nope"]}, "not records in this review"),
                                 ({"seeds": ["10.1/seed"], "directions": ["sideways"]}, "directions"),
                                 ({"seeds": ["10.1/seed"], "max_citing": 0}, "between"),
                                 ({"seeds": ["10.1/seed"], "include_types": ["book"]}, "include_types"),
                                 ({"seeds": ["10.1/seed"], "date_from": "last year"}, "YYYY"),
                                 ({"seeds": ["10.1/seed"], "date_from": "2022", "date_to": "2020"}, "after")):
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, message):
                svc.preview_citations(payload)
        self.assertEqual(svc.citation_client.session.calls, [])

    def test_an_unknown_candidate_key_is_refused(self):
        svc = service(self.tmp.name, {"10.1/seed": SEED}, INCLUDED)
        preview = svc.preview_citations({})
        with self.assertRaisesRegex(ValueError, "not candidates"):
            svc.import_citations({"preview_id": preview["preview_id"], "selected": ["10.1/elsewhere"]})

    def test_a_completed_review_is_refused(self):
        svc = service(self.tmp.name, {"10.1/seed": SEED}, INCLUDED)
        svc.store.record_event("r", event_id="done", action="done", state_update={"status": "completed"})
        with self.assertRaises(RuntimeError):
            svc.preview_citations({})
        self.assertEqual(svc.citation_client.session.calls, [])

    def test_a_seed_that_fails_is_reported_and_the_rest_are_kept(self):
        other = {"record_key": "10.1/unknown", "title": "Unknown", "doi": "10.1/unknown"}
        svc = service(self.tmp.name, {"10.1/seed": SEED, "10.1/unknown": other})
        preview = svc.preview_citations({"seeds": ["10.1/seed", "10.1/unknown"]})
        self.assertEqual(preview["failed_seeds"], ["10.1/unknown"])
        self.assertEqual(preview["new"], 2)


if __name__ == "__main__":
    unittest.main()
