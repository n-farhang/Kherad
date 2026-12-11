"""Retrieval that tries routes, inspects what arrived, and recovers per failure.

No network is used: routes and HTTP sessions are supplied, so ordering, content
inspection and recovery are all exercised deterministically.
"""
import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext.inspection import classify, identity_matches, inspect
from kherad.agents.fulltext.retrieval import FullTextRetriever
from kherad.agents.fulltext.routes import Candidate, SuppliedArtifactRoute, default_routes
from kherad.domain.contracts import Action

RECORD = {"title": "Deep learning on wrist accelerometry predicts incident type 2 diabetes",
          "doi": "10.1000/demo.1"}
FULL_TEXT = ("Deep learning on wrist accelerometry predicts incident type 2 diabetes. "
             "Methods. We trained a convolutional neural network on accelerometer data. " * 40)
PAYWALL_HTML = "<!doctype html><html><body>Access through your institution to read this article.</body></html>"


class Response:
    def __init__(self, content=b"", status_code=200, content_type=None):
        self.content = content if isinstance(content, bytes) else content.encode()
        self.status_code = status_code
        self.headers = {"Content-Type": content_type} if content_type else {}


class Session:
    """Serves canned responses by URL and counts requests."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        value = self.responses.get(url)
        if isinstance(value, Exception):
            raise value
        if value is None:
            return Response(b"", 404)
        return value


class StaticRoute:
    def __init__(self, name, candidates, session=None):
        self.name = name
        self._candidates = candidates
        self.session = session

    def candidates(self, record_key, record):
        return list(self._candidates)


class InspectionTests(unittest.TestCase):
    def test_classifies_what_actually_arrived(self):
        self.assertEqual(classify(b"%PDF-1.7 ..."), "pdf")
        self.assertEqual(classify(PAYWALL_HTML.encode()), "html")
        self.assertEqual(classify(b"<?xml version='1.0'?><article/>"), "xml")
        self.assertEqual(classify(b"plain words here"), "text")
        self.assertEqual(classify(b""), "empty")

    def test_a_publisher_access_page_is_not_a_full_text(self):
        outcome, reason, severity = inspect(PAYWALL_HTML.encode(), "text/html", RECORD)
        self.assertEqual(severity, "fatal")
        self.assertEqual(outcome, "access_denied")
        self.assertIn("access page", reason)

    def test_an_html_page_without_paywall_wording_is_still_unusable(self):
        outcome, _, _ = inspect(b"<html><body>Some landing page</body></html>", "text/html", RECORD)
        self.assertEqual(outcome, "unusable")

    def test_a_truncated_pdf_is_rejected(self):
        self.assertEqual(inspect(b"%PDF-1.7 tiny", "application/pdf", RECORD)[0], "unusable")
        # Large enough, but no text layer: the agents could not read it, so it is
        # not "obtained" — it used to be, on size alone.
        big = b"%PDF-1.7" + b"0" * 20000
        outcome, reason, severity = inspect(big, "application/pdf", RECORD)
        self.assertEqual((outcome, severity), ("unusable", "suspect"))
        self.assertIn("extractable text", reason)

    def test_a_pdf_with_a_text_layer_is_obtained_and_identity_checked(self):
        from unittest import mock

        import pymupdf

        from kherad.agents.fulltext import inspection as inspection_module
        doc = pymupdf.open(); page = doc.new_page(); y = 60
        for line in ["doi: 10.1000/demo.1"] + [FULL_TEXT[:90]] * 44:
            page.insert_text((40, y), line, fontsize=9); y += 15
        data = doc.tobytes(); doc.close()
        with mock.patch.object(inspection_module, "MIN_PDF_BYTES", 1000):
            outcome, reason, _ = inspect(data, "application/pdf", RECORD)
        self.assertEqual(outcome, "obtained", reason)
        self.assertIn("identity confirmed", reason)

    def test_the_wrong_article_is_detected_from_its_own_text(self):
        other = "Sleep staging with wearable sensors in adolescents. " * 80
        outcome, reason, _ = inspect(other.encode(), "text/plain", RECORD)
        self.assertEqual(outcome, "wrong_document")
        self.assertIn("DOI nor the title", reason)

    def test_identity_is_confirmed_by_doi_or_title(self):
        self.assertTrue(identity_matches("... doi 10.1000/demo.1 ...", RECORD))
        self.assertTrue(identity_matches(FULL_TEXT, RECORD))
        self.assertIsNone(identity_matches("", RECORD))
        self.assertIsNone(identity_matches("some text", {"title": "Short"}))

    def test_an_empty_or_short_document_is_unusable(self):
        self.assertEqual(inspect(b"", None, RECORD)[0], "unusable")
        self.assertEqual(inspect(b"too short", "text/plain", RECORD)[0], "unusable")


class RouteSelectionTests(unittest.TestCase):
    def test_supplied_files_come_first_and_network_is_off_by_default(self):
        routes = default_routes(SuppliedArtifactRoute(None).artifacts, enable_network=False)
        self.assertEqual([r.name for r in routes], ["supplied_artifact"])

    def test_open_access_routes_are_added_when_enabled(self):
        names = [r.name for r in default_routes(None, session=Session({}), enable_network=True,
                                                unpaywall_email="me@example.org")]
        self.assertEqual(names, ["supplied_artifact", "europe_pmc_oa", "pmc_oa", "arxiv_oa", "unpaywall_oa", "openalex_oa"])

    def test_unpaywall_is_skipped_without_a_contact_email(self):
        names = [r.name for r in default_routes(None, session=Session({}), enable_network=True)]
        self.assertNotIn("unpaywall_oa", names)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name) / "retrieved"

    def _run(self, routes, record=RECORD, key="10.1000/demo.1", state=None):
        tool = FullTextRetriever(None, self.dest, routes=routes)
        return tool.execute(state or {"prisma": {}},
                            Action("retrieve", "fulltext_retriever", {"record_key": key, "record": record}))

    def test_a_supplied_file_is_used_and_hashed(self):
        path = Path(self.tmp.name) / "paper.txt"
        path.write_text(FULL_TEXT, encoding="utf-8")
        obs = self._run([StaticRoute("supplied_artifact", [Candidate("supplied_artifact", str(path), "file")])])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertTrue(entry["available"])
        self.assertTrue(entry["artifact_hash"])
        self.assertTrue(Path(entry["artifact_path"]).is_file())
        self.assertTrue(entry["verified"])
        self.assertEqual(entry["attempts"][0]["outcome"], "obtained")

    def test_it_moves_to_the_next_route_when_the_first_is_paywalled(self):
        session = Session({"https://publisher/paper": Response(PAYWALL_HTML, 200, "text/html"),
                           "https://repo/paper.txt": Response(FULL_TEXT, 200, "text/plain")})
        obs = self._run([
            StaticRoute("publisher", [Candidate("publisher", "https://publisher/paper")], session),
            StaticRoute("repository", [Candidate("repository", "https://repo/paper.txt")], session),
        ])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertTrue(entry["available"])
        self.assertEqual(entry["source"], "repository")
        self.assertEqual([a["outcome"] for a in entry["attempts"]], ["access_denied", "obtained"])

    def test_a_403_is_not_retried_and_not_worked_around(self):
        session = Session({"https://publisher/paper": Response(b"", 403)})
        obs = self._run([StaticRoute("publisher", [Candidate("publisher", "https://publisher/paper")], session)])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertFalse(entry["available"])
        self.assertEqual(session.calls, ["https://publisher/paper"])  # exactly one request
        self.assertEqual(entry["attempts"][0]["outcome"], "access_denied")
        self.assertIn("access controls", entry["failure_reason"])

    def test_a_transient_error_is_retried_once_then_abandoned(self):
        session = Session({"https://repo/paper.txt": Response(b"", 503)})
        obs = self._run([StaticRoute("repository", [Candidate("repository", "https://repo/paper.txt")], session)])
        self.assertEqual(len(session.calls), 2)  # one retry, not endless
        self.assertEqual(obs.result["state_update"]["retrieval"]["10.1000/demo.1"]["attempts"][0]["outcome"], "error")

    def test_the_only_copy_of_another_paper_is_assessed_with_a_warning(self):
        """Not rejected: the reviewer decided a mismatched paper is read and
        flagged, not left unread. It is stored unverified, with the reason."""
        wrong = "An entirely different paper about sleep staging in adolescents. " * 60
        session = Session({"https://repo/wrong.txt": Response(wrong, 200, "text/plain")})
        obs = self._run([StaticRoute("repository", [Candidate("repository", "https://repo/wrong.txt")], session)])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertTrue(entry["available"])
        self.assertFalse(entry["verified"])
        self.assertEqual(entry["identity"]["status"], "mismatch")
        self.assertEqual([a["outcome"] for a in entry["attempts"]], ["wrong_document", "obtained"])
        self.assertIn("assessed with a warning", entry["verification"])

    def test_the_records_own_paper_from_a_later_route_wins_over_another_paper(self):
        wrong = "An entirely different paper about sleep staging in adolescents. " * 60
        session = Session({"https://repo/wrong.txt": Response(wrong, 200, "text/plain"),
                           "https://oa/right.txt": Response(FULL_TEXT, 200, "text/plain")})
        obs = self._run([StaticRoute("repository", [Candidate("repository", "https://repo/wrong.txt")], session),
                         StaticRoute("oa", [Candidate("oa", "https://oa/right.txt")], session)])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertEqual((entry["source"], entry["verified"], entry["identity"]["status"]), ("oa", True, "confirmed"))

    def test_a_short_file_the_reviewer_supplied_is_kept_but_flagged(self):
        path = Path(self.tmp.name) / "short.txt"
        path.write_text("Population: adults\nAUROC: 0.81\nStudy design: prediction model\n", encoding="utf-8")
        obs = self._run([StaticRoute("supplied_artifact",
                                     [Candidate("supplied_artifact", str(path), "file", trusted=True)])])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertTrue(entry["available"])          # the reviewer chose this file
        self.assertFalse(entry["verified"])          # but it is not vouched for
        self.assertIn("accepted as supplied by the reviewer", entry["verification"])

    def test_the_same_short_document_fetched_from_the_network_is_rejected(self):
        session = Session({"https://repo/short.txt": Response("Population: adults", 200, "text/plain")})
        obs = self._run([StaticRoute("repository", [Candidate("repository", "https://repo/short.txt")], session)])
        self.assertFalse(obs.result["state_update"]["retrieval"]["10.1000/demo.1"]["available"])

    def test_a_paywall_page_is_refused_even_if_the_reviewer_supplied_it(self):
        path = Path(self.tmp.name) / "saved.html"
        path.write_text(PAYWALL_HTML, encoding="utf-8")
        obs = self._run([StaticRoute("supplied_artifact",
                                     [Candidate("supplied_artifact", str(path), "file", trusted=True)])])
        self.assertFalse(obs.result["state_update"]["retrieval"]["10.1000/demo.1"]["available"])

    def test_a_missing_supplied_file_is_reported_not_crashed(self):
        obs = self._run([StaticRoute("supplied_artifact",
                                     [Candidate("supplied_artifact", "/no/such/file.pdf", "file")])])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertFalse(entry["available"])
        self.assertEqual(entry["attempts"][0]["outcome"], "not_found")

    def test_with_no_route_at_all_the_record_is_reported_unavailable(self):
        obs = self._run([StaticRoute("supplied_artifact", [])])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertFalse(entry["available"])
        self.assertEqual(entry["attempts"], [])
        self.assertIn("no open-access copy", entry["failure_reason"])
        self.assertTrue(obs.success)  # a failed retrieval is not a tool failure

    def test_a_route_that_raises_while_searching_does_not_stop_the_others(self):
        session = Session({"https://repo/paper.txt": Response(FULL_TEXT, 200, "text/plain")})

        class Broken:
            name = "broken"
            session = None

            def candidates(self, record_key, record):
                raise RuntimeError("lookup service down")

        obs = self._run([Broken(), StaticRoute("repository", [Candidate("repository", "https://repo/paper.txt")], session)])
        entry = obs.result["state_update"]["retrieval"]["10.1000/demo.1"]
        self.assertTrue(entry["available"])
        self.assertEqual(entry["attempts"][0]["outcome"], "error")

    def test_prisma_retrieval_attempts_are_counted(self):
        obs = self._run([StaticRoute("supplied_artifact", [])], state={"prisma": {"retrieval_attempts": 4}})
        self.assertEqual(obs.result["state_update"]["prisma"]["retrieval_attempts"], 5)

    def test_the_legacy_downloader_still_works_as_a_last_route(self):
        path = Path(self.tmp.name) / "downloaded.txt"
        path.write_text(FULL_TEXT, encoding="utf-8")

        class Download:
            success, filepath, source, error = True, str(path), "legacy", None

        class Downloader:
            def download_pdf(self, record):
                return Download()

        tool = FullTextRetriever({}, self.dest, Downloader(), routes=[StaticRoute("supplied_artifact", [])])
        obs = tool.execute({"prisma": {}}, Action("retrieve", "fulltext_retriever",
                                                 {"record_key": "10.1000/demo.1", "record": RECORD}))
        self.assertTrue(obs.result["state_update"]["retrieval"]["10.1000/demo.1"]["available"])

    def test_the_dict_and_resolver_forms_of_artifacts_both_work(self):
        path = Path(self.tmp.name) / "paper.txt"
        path.write_text(FULL_TEXT, encoding="utf-8")
        tool = FullTextRetriever({"10.1000/demo.1": path}, self.dest, enable_network=False)
        obs = tool.execute({"prisma": {}}, Action("r", "t", {"record_key": "10.1000/demo.1", "record": RECORD}))
        self.assertTrue(obs.result["state_update"]["retrieval"]["10.1000/demo.1"]["available"])

        class Resolver:
            def get(self, key):
                return path

        tool = FullTextRetriever(Resolver(), self.dest, enable_network=False)
        obs = tool.execute({"prisma": {}}, Action("r", "t", {"record_key": "x", "record": RECORD}))
        self.assertTrue(obs.result["state_update"]["retrieval"]["x"]["available"])


if __name__ == "__main__":
    unittest.main()
