"""A full text is read for what it says it is, and prepared for the assessors.

Its DOI, title and abstract come from the document, never from the record it
was retrieved for; the comparison with the record is a warning, not a gate.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pymupdf

from kherad.agents.fulltext import inspection as inspection_module
from kherad.agents.fulltext.agent import FullTextAgent
from kherad.agents.fulltext.details import document_details, identity
from kherad.agents.fulltext.retrieval import FullTextRetriever
from kherad.agents.fulltext.routes import Candidate
from kherad.agents.fulltext.tool import (
    FULL_TEXT_MARKER,
    DocumentDetailsTool,
    EligibilityDecision,
    Evidence,
    FullTextEligibilityTool,
    prepared_for_review,
)
from kherad.domain.contracts import Action
from kherad.domain.derivations.stages import retrieval as retrieval_stage

TITLE = "Early mobilisation after hip fracture surgery: a randomised controlled trial"
DOI = "10.1234/jot.2021.0042"
ABSTRACT = ("Background: older adults who were mobilised early after surgery recovered sooner. "
            "Methods: a randomised trial in twelve hospitals. Results: walking at thirty days improved. ") * 2
BODY = "Methods and results of the trial in detail. " * 60


def pdf(*, title=TITLE, doi=DOI, abstract=True, metadata=None, references=None) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    page.insert_text((72, y), "Journal of Things 2021;12:1-9", fontsize=8)
    for line in ([title[:46], title[46:]] if title else []):
        y += 24; page.insert_text((72, y), line, fontsize=18)
    if doi:
        y += 24; page.insert_text((72, y), f"https://doi.org/{doi}", fontsize=9)
    if abstract:
        y += 24; page.insert_text((72, y), "Abstract", fontsize=11)
        for chunk in [ABSTRACT[i:i + 90] for i in range(0, len(ABSTRACT), 90)]:
            y += 13; page.insert_text((72, y), chunk, fontsize=9)
        y += 20; page.insert_text((72, y), "Keywords: hip fracture; mobilisation", fontsize=9)
    y += 30; page.insert_text((72, y), "1. Introduction", fontsize=11)
    for chunk in [BODY[i:i + 90] for i in range(0, 1800, 90)]:
        y += 13; page.insert_text((72, y), chunk, fontsize=9)
    second = doc.new_page()
    second.insert_text((72, 72), "References", fontsize=11)
    second.insert_text((72, 90), references or "1. Smith J. Another trial. doi:10.9999/other.paper", fontsize=9)
    if metadata:
        doc.set_metadata(metadata)
    return doc.tobytes()


class ReadingTheDocument(unittest.TestCase):
    def test_the_doi_title_and_abstract_are_read_from_the_first_page(self):
        d = document_details(pdf())
        self.assertEqual((d["doi"], d["title"]), (DOI, TITLE))
        self.assertTrue(d["abstract"].startswith("Background: older adults"))
        self.assertNotIn("Keywords", d["abstract"])
        self.assertEqual(d["year"], "2021")
        # Not printed on this page, so not claimed.
        # A PMID is not printed either, and is not called missing: a paper
        # outside the biomedical index has none, and every one read as incomplete.
        self.assertIsNone(d["pmid"])
        self.assertEqual(d["missing"], ["authors", "journal"])

    def test_the_reference_list_is_never_read_as_the_papers_doi(self):
        self.assertIsNone(document_details(pdf(doi=None))["doi"])

    def test_embedded_metadata_is_used_when_it_reads_as_a_title(self):
        d = document_details(pdf(metadata={"title": "A different title set by the publisher here",
                                           "subject": "doi:10.5555/meta.1"}))
        self.assertEqual((d["title"], d["found_in"]["title"]), ("A different title set by the publisher here",
                                                               "embedded metadata"))
        self.assertEqual(d["doi"], "10.5555/meta.1")

    def test_a_file_name_in_the_title_field_is_not_a_title(self):
        d = document_details(pdf(metadata={"title": "Microsoft Word - manuscript_v3.docx"}))
        self.assertEqual((d["title"], d["found_in"]["title"]), (TITLE, "first page"))

    def test_a_typesetters_job_code_is_not_a_title(self):
        d = document_details(pdf(metadata={"title": "MSSE_220529 837..846"}))
        self.assertEqual((d["title"], d["found_in"]["title"]), (TITLE, "first page"))

    def test_what_the_document_does_not_state_is_missing_not_borrowed(self):
        d = document_details(pdf(doi=None, abstract=False))
        self.assertEqual(d["missing"][:2], ["doi", "abstract"])
        self.assertIsNone(d["abstract"])

    def test_plain_text_is_read_too(self):
        text = f"doi: {DOI}\n\nAbstract\n{ABSTRACT}\n\nIntroduction\n{BODY}"
        d = document_details(text.encode(), text)
        self.assertEqual(d["doi"], DOI)
        self.assertTrue(d["abstract"].startswith("Background"))


class IsItTheRecordsPaper(unittest.TestCase):
    def setUp(self):
        self.data = pdf()
        self.details = document_details(self.data)

    def check(self, record):
        return identity(self.details, record, self.data)

    def test_the_same_doi_confirms_it(self):
        self.assertEqual(self.check({"doi": DOI.upper()})["status"], "confirmed")

    def test_a_preprint_with_its_own_doi_is_confirmed_by_its_title(self):
        self.assertEqual(self.check({"doi": "10.1101/2020.01.01.1", "title": TITLE})["status"], "confirmed")

    def test_another_doi_and_title_is_a_mismatch_with_the_reason(self):
        match = self.check({"doi": "10.9999/other.paper", "title": "Knee replacement outcomes in a registry study"})
        self.assertEqual(match["status"], "mismatch")
        self.assertIn(DOI, match["reason"])

    def test_a_contents_line_naming_the_references_does_not_end_the_first_page(self):
        """A review prints its contents on page 1: "References . . . 1071" is a line of them, and the DOI is below."""
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 60), "Viral zoonoses in Europe", fontsize=18)
        page.insert_text((72, 90), "Contents", fontsize=11)
        page.insert_text((72, 104), "1. Introduction . . . . . . . . . . . . . . . 1052", fontsize=9)
        page.insert_text((72, 117), "References. . . . . . . . . . . . . . . . . . 1071", fontsize=9)
        page.insert_text((72, 700), f"doi:{DOI}", fontsize=8)
        data = doc.tobytes()
        match = identity(document_details(data), {"doi": DOI, "title": "Viral zoonoses in Europe"}, data)
        self.assertEqual(match["status"], "confirmed")

    def test_nothing_to_compare_is_unconfirmed(self):
        self.assertEqual(identity({"doi": None, "title": None}, {"title": "Short"}, b"", "x")["status"],
                         "unconfirmed")


class Retrieval(unittest.TestCase):
    def test_what_the_document_says_is_stored_with_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.write_bytes(pdf())
            route = type("Route", (), {"name": "supplied_artifact", "candidates": lambda self, key, record: [
                Candidate("supplied_artifact", str(path), "file", trusted=True)]})()
            tool = FullTextRetriever(None, Path(directory) / "out", routes=[route])
            with mock.patch.object(inspection_module, "MIN_PDF_BYTES", 1000):
                obs = tool.execute({}, Action("retrieve_full_text", tool.name, {"record_key": "r", "record": {
                    "doi": "10.9999/other.paper", "title": "Knee replacement registry outcomes"}}))
            entry = obs.result["state_update"]["retrieval"]["r"]
            # The reviewer's own file, and another paper: stored, read, and flagged.
            self.assertTrue(entry["available"])
            self.assertFalse(entry["verified"])
            self.assertEqual(entry["document_details"]["doi"], DOI)
            self.assertEqual(entry["identity"]["status"], "mismatch")


def evaluator_quoting(span):
    seen = []

    def evaluate(document, criteria, report_id, digest):
        seen.append(document)
        return EligibilityDecision(report_id, "include", criteria, [Evidence("population", span, span)],
                                   "fits", "low", document_hash=digest)
    evaluate.seen = seen
    return evaluate


class WhatTheAssessorsRead(unittest.TestCase):
    def state(self, directory, details):
        path = Path(directory) / "r.txt"
        path.write_text(BODY, encoding="utf-8")
        return {"retrieval": {"r": {"available": True, "artifact_path": str(path), "document_details": details,
                                    "identity": {"status": "mismatch", "reason": "neither the DOI nor the title of this record appears on the document's first pages"}}},
                "fulltext_eligibility": {}}

    def test_the_paper_is_headed_by_what_it_says_it_is(self):
        text = prepared_for_review("body", {"doi": DOI, "title": None, "abstract": "An abstract."})
        self.assertIn(f"DOI: {DOI}", text)
        self.assertIn("Title: not found in the document", text)
        self.assertTrue(text.endswith(FULL_TEXT_MARKER + "body"))

    def test_the_assessors_get_the_header_and_their_quotes_are_checked_against_the_paper(self):
        with tempfile.TemporaryDirectory() as directory:
            evaluate = evaluator_quoting("Document details, as printed in this document:")
            tool = FullTextEligibilityTool(evaluate, human_required=True, deliberate=False)
            obs = tool.execute(self.state(directory, {"doi": DOI, "title": TITLE, "abstract": None}),
                               Action("assess_fulltext_eligibility", tool.name, {"report_id": "r", "criteria": []}))
            self.assertTrue(evaluate.seen[0].startswith("Document details"))
            vote = obs.result["decision"]["agent_decision_a"]
            # A quote of the header is not a quote of the paper: the vote is voided, and a
            # vote that showed nothing keeps the report, flagged, rather than excluding it.
            self.assertEqual(vote["decision"], "include")
            self.assertTrue(vote["not_established"])
            self.assertFalse(vote["verification"]["valid"])
            self.assertEqual(obs.result["decision"]["document_identity"]["status"], "mismatch")


class AskingAModelForWhatTheRulesMissed(unittest.TestCase):
    def run_tool(self, reader, data=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "r.pdf"
            path.write_bytes(data or pdf(abstract=False))
            details = document_details(path.read_bytes())
            state = {"records": {"r": {"doi": DOI}},
                     "retrieval": {"r": {"available": True, "verified": True, "artifact_path": str(path),
                                         "document_details": details}}}
            return DocumentDetailsTool(reader).execute(state, Action("read_document_details", "document_details",
                                                                    {"report_id": "r"}))

    def test_a_value_found_in_the_text_is_kept_and_an_invented_one_is_not(self):
        def reader(front, missing):
            asked.extend(missing)
            return {"abstract": "A summary this model wrote itself, which the paper never printed anywhere."}
        asked = []
        reader.model_version = "stub/document-details-v1"
        obs = self.run_tool(reader)
        entry = obs.result["state_update"]["retrieval"]["r"]
        self.assertIn("abstract", asked)
        self.assertEqual(entry["details_reading"]["rejected"], {"abstract": "not found in the document's first pages"})
        self.assertIn("abstract", entry["document_details"]["missing"])

    def test_only_the_printed_authors_are_kept(self):
        data = pdf(abstract=False, title="Trial by Jane Smith and Ali Khan of hip fracture mobilisation")
        obs = self.run_tool(lambda front, missing: {"authors": ["Jane Smith", "Invented Person"]}, data)
        self.assertEqual(obs.result["state_update"]["retrieval"]["r"]["document_details"]["authors"], ["Jane Smith"])

    def test_a_copied_value_fills_the_gap_and_says_so(self):
        obs = self.run_tool(lambda front, missing: {"abstract": "Journal of Things 2021;12:1-9"})
        details = obs.result["state_update"]["retrieval"]["r"]["document_details"]
        self.assertEqual(details["abstract"], "Journal of Things 2021;12:1-9")
        self.assertEqual(details["found_in"]["abstract"], "read by a model, found in the text")

    def test_a_failing_model_is_recorded_and_does_not_hold_the_paper_back(self):
        def broken(front, missing):
            raise TimeoutError("no answer")
        obs = self.run_tool(broken)
        self.assertTrue(obs.success)
        self.assertIn("TimeoutError", obs.result["state_update"]["retrieval"]["r"]["details_reading"]["skipped"])


class ThePlanner(unittest.TestCase):
    STATE = {"screening": {"r": {"human_final_decision": {"decision": "include"}}},
             "records": {"r": {}}, "fulltext_eligibility": {},
             "retrieval": {"r": {"available": True, "document_details": {"missing": ["abstract"]}}}}

    def test_a_missing_detail_is_read_before_the_paper_is_assessed(self):
        action = FullTextAgent(None, [], [], read_details=True).choose_action(self.STATE)
        self.assertEqual((action.name, action.tool), ("read_document_details", "document_details"))

    def test_without_a_model_or_once_read_the_paper_goes_to_the_assessors(self):
        self.assertEqual(FullTextAgent(None, [], []).choose_action(self.STATE).name, "assess_fulltext_eligibility")
        read = {**self.STATE, "retrieval": {"r": {**self.STATE["retrieval"]["r"], "details_reading": {"asked": []}}}}
        self.assertEqual(FullTextAgent(None, [], [], read_details=True).choose_action(read).name,
                         "assess_fulltext_eligibility")


class TheStageSaysSo(unittest.TestCase):
    def test_another_paper_is_warned_about_apart_from_an_unconfirmed_one(self):
        retrieval = {"a": {"available": True, "verified": False, "identity": {"status": "mismatch"}},
                     "b": {"available": True, "verified": False, "identity": {"status": "unconfirmed"}},
                     "c": {"available": True, "verified": True, "identity": {"status": "confirmed"}}}
        context = type("Context", (), {"included_for_fulltext": ["a", "b", "c"], "retrieval": retrieval,
                                       "awaiting_read": [], "awaiting_screening": [],
                                       "missing": 0, "obtained": 3, "failed_stage": None, "status": "running"})()
        stage = retrieval_stage.build(context)
        self.assertEqual((stage["metrics"]["mismatched"], stage["metrics"]["unverified"]), (1, 1))
        self.assertTrue(any("not their record's" in w for w in stage["warnings"]))


if __name__ == "__main__":
    unittest.main()


class MoreThanTheTitle(unittest.TestCase):
    def test_authors_year_journal_and_pmid_are_read_where_printed(self):
        doc = pymupdf.open(); page = doc.new_page()
        page.insert_text((72, 60), "Journal of Things 2021;12:1-9   PMID: 33782057", fontsize=8)
        page.insert_text((72, 100), "Early mobilisation after hip fracture surgery", fontsize=18)
        doc.set_metadata({"author": "Jane Smith; Ali Khan", "subject": "Journal of Things, 12 (2021) 1-9"})
        d = document_details(doc.tobytes())
        self.assertEqual((d["authors"], d["year"], d["journal"], d["pmid"]),
                         (["Jane Smith", "Ali Khan"], "2021", "Journal of Things", "33782057"))

    def test_a_user_name_in_the_author_field_is_not_an_author(self):
        doc = pymupdf.open(); doc.new_page().insert_text((72, 72), "text")
        doc.set_metadata({"author": "jsmith"})
        self.assertIsNone(document_details(doc.tobytes())["authors"])

    def test_the_same_pmid_confirms_the_record(self):
        self.assertEqual(identity({"pmid": "33782057"}, {"pmid": "33782057", "title": "x"})["status"], "confirmed")
