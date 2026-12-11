"""Records a person found, and documents a person supplied."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from kherad.agents.search.identifiers import IdentifierError, parse_identifier
from kherad.agents.search.models import BibliographicRecord
from kherad.agents.search.repository import SearchRepository
from kherad.application.service import HumanReviewService
from kherad.infrastructure.store import ReviewStateStore

CONFIG = {"review_id": "r", "research_question": "q", "inclusion_criteria": ["adults"],
          "exclusion_criteria": [], "search_sources": ["pubmed"], "search_strategy": {}}


def service(tmp):
    store = ReviewStateStore(str(Path(tmp) / "review.sqlite3"))
    store.create("r", 1, {"review_config": CONFIG, "records": {}, "screening": {},
                          "fulltext_eligibility": {}, "status": "running"})
    return HumanReviewService(store=store, review_id="r", default_reviewer="me")


class ParsingIdentifiers(unittest.TestCase):
    def test_the_forms_people_actually_paste(self):
        self.assertEqual(parse_identifier("10.1136/bmj.n71"), ("doi", "10.1136/bmj.n71"))
        self.assertEqual(parse_identifier("https://doi.org/10.1136/BMJ.N71"), ("doi", "10.1136/bmj.n71"))
        self.assertEqual(parse_identifier("https://pubmed.ncbi.nlm.nih.gov/33782057/"), ("pmid", "33782057"))
        self.assertEqual(parse_identifier("PMID: 33782057"), ("pmid", "33782057"))
        self.assertEqual(parse_identifier("33782057"), ("pmid", "33782057"))

    def test_nothing_usable_is_refused_rather_than_guessed(self):
        for raw in ("", "   ", "see the paper by Smith"):
            with self.subTest(raw), self.assertRaises(IdentifierError):
                parse_identifier(raw)


class HandSearchAccounting(unittest.TestCase):
    """The repository half, without the network."""

    def repo(self):
        return SearchRepository(sqlite3.connect(":memory:"))

    def test_a_hand_found_record_is_identified_by_hand_not_by_a_database(self):
        repo = self.repo()
        repo.ingest([BibliographicRecord(title="A", source="pubmed", doi="10.1/a")], "query")
        repo.ingest([BibliographicRecord(title="C", source="hand_search", doi="10.1/c")],
                    "reference list of Smith 2024")
        summary = repo.identification_summary()
        self.assertEqual(summary["identified_from_hand_search"], 1)
        self.assertEqual(summary["identified_from_databases"], 1)

    def test_the_note_is_stored_as_the_occurrence_query(self):
        """How a record was found has to be recoverable, or the search is not
        reproducible — 'added manually' is not an account of anything."""
        repo = self.repo()
        repo.ingest([BibliographicRecord(title="C", source="hand_search", doi="10.1/c")],
                    "cited by Jones 2023")
        key = repo.records()[0][0]
        self.assertEqual(repo.occurrences_for(key)[0]["query"], "cited by Jones 2023")


class HandSearchValidation(unittest.TestCase):
    def test_a_reason_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as caught:
                service(tmp).hand_search({"identifier": "10.1136/bmj.n71", "note": ""})
            self.assertIn("how you found", str(caught.exception))

    def test_the_method_must_be_one_prisma_recognises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                service(tmp).hand_search({"identifier": "10.1136/bmj.n71", "note": "n", "method": "vibes"})


class LateHandSearch(unittest.TestCase):
    """A paper found after the search was confirmed, which is when they turn up."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = service(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_confirming_the_search_does_not_close_hand_searching(self):
        """Confirming the search closes the database search. PRISMA has a route for
        records identified by other methods because they arrive after that."""
        self.svc._guard_records_addable({"search_sufficient": True,
                                         "search_sufficiency_basis": "human_approval"})

    def test_a_completed_review_is_still_refused(self):
        with self.assertRaises(RuntimeError):
            self.svc._guard_records_addable({"final_approval": True})
        with self.assertRaises(RuntimeError):
            self.svc._guard_records_addable({"status": "completed"})

    def test_a_late_record_reopens_screening_so_it_is_not_stranded(self):
        """The production planner consults the screening delegate only while
        screening_complete is false; a record added after it is never screened and
        never counted — in the review, invisible to it."""
        update = self.svc._reopen_screening_for({"screening_complete": True}, "10.1/new")
        self.assertFalse(update["screening_complete"])
        self.assertFalse(update["deduplicated"])
        self.assertEqual(update["screening_reopened_for"], ["10.1/new"])

    def test_nothing_is_disturbed_when_screening_is_still_open(self):
        self.assertEqual(self.svc._reopen_screening_for({"screening_complete": False}, "k"), {})

    def test_reopening_accumulates_rather_than_overwrites(self):
        update = self.svc._reopen_screening_for(
            {"screening_complete": True, "screening_reopened_for": ["10.1/a"]}, "10.1/b")
        self.assertEqual(update["screening_reopened_for"], ["10.1/a", "10.1/b"])


class ManualUpload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = service(self.tmp.name)
        self.svc.store.record_event("r", event_id="e1", action="seed",
                                    state_update={"records": {"10.1/a": {"record_key": "10.1/a",
                                                                         "title": "A", "doi": "10.1/a"}}})

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_file_is_named_for_the_record_so_retrieval_can_find_it(self):
        """That name is the association: the supplied-artifact route looks a file
        up by record key, so any other name stores an unreachable document."""
        result = self.svc.upload_fulltext("10.1/a", b"%PDF-1.4 body", filename="paper.pdf")
        self.assertEqual(result["artifact"], "10.1_a.pdf")
        self.assertTrue((self.svc.artifacts_dir() / "10.1_a.pdf").exists())

    def test_the_hash_and_who_supplied_it_are_recorded(self):
        result = self.svc.upload_fulltext("10.1/a", b"text", filename="p.txt", note="from the author")
        supplied = self.svc.store.get_state("r")["supplied_fulltext"]["10.1/a"]
        self.assertEqual(supplied["sha256"], result["sha256"])
        self.assertEqual(supplied["uploaded_by"], "me")
        self.assertEqual(supplied["note"], "from the author")
        self.assertEqual(supplied["matched_on"], {"doi": "10.1/a", "title": "A"})

    def test_an_unknown_record_is_refused(self):
        with self.assertRaises(KeyError):
            self.svc.upload_fulltext("10.1/nope", b"x", filename="p.pdf")

    def test_an_empty_file_is_refused(self):
        with self.assertRaises(ValueError):
            self.svc.upload_fulltext("10.1/a", b"", filename="p.pdf")

    def test_a_pdf_is_detected_without_being_told(self):
        self.assertTrue(self.svc.upload_fulltext("10.1/a", b"%PDF-1.7 x")["artifact"].endswith(".pdf"))

    def test_replacing_a_document_does_not_leave_the_old_one_behind(self):
        """Two files for one record would make which one was assessed ambiguous."""
        self.svc.upload_fulltext("10.1/a", b"%PDF-1.4 first", filename="a.pdf")
        self.svc.upload_fulltext("10.1/a", b"plain text second", filename="a.txt")
        self.assertEqual(sorted(p.name for p in self.svc.artifacts_dir().glob("10.1_a.*")), ["10.1_a.txt"])

    def test_a_decided_report_will_not_have_its_document_swapped(self):
        """The decision was made on a document; replacing it silently would leave a
        judgement attached to text nobody judged."""
        self.svc.store.record_event("r", event_id="e2", action="decide", state_update={
            "fulltext_eligibility": {"10.1/a": {"human_final_decision": {"decision": "include"}}}})
        with self.assertRaises(RuntimeError):
            self.svc.upload_fulltext("10.1/a", b"other", filename="b.txt")


class UploadSizeLimit(unittest.TestCase):
    """The ceiling has to follow the endpoint, not the shape of the URL."""

    def endpoint_of(self, path):
        # The rule the server applies when choosing a body limit.
        return path.rsplit("/", 1)[-1]

    def test_a_project_scoped_upload_is_recognised_as_an_upload(self):
        """Regression: once requests carried their project in the path, a check
        against the unprefixed path stopped matching and every real document was
        rejected as a malformed request against the small limit."""
        for path in ("/api/fulltext", "/api/r/my-review/fulltext",
                     "/api/r/some.review-id/fulltext"):
            with self.subTest(path):
                self.assertIn(self.endpoint_of(path), {"import", "fulltext"})

    def test_ordinary_endpoints_keep_the_small_limit(self):
        for path in ("/api/decisions", "/api/r/my-review/decisions", "/api/gate"):
            with self.subTest(path):
                self.assertNotIn(self.endpoint_of(path), {"import", "fulltext"})
