"""Retrieval over publisher and aggregator APIs, and what must never leak.

No test here touches the network: each route is given a session that records
what it was asked for and answers from a script.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from kherad.agents.fulltext.retrieval import Attempt, FullTextRetriever
from kherad.agents.fulltext.routes import (
    CoreRoute,
    ElsevierRoute,
    EuropePmcRoute,
    LookupFailed,
    OpenAlexRoute,
    PmcRoute,
    SpringerRoute,
    UnpaywallRoute,
    WileyRoute,
    default_routes,
    redact,
)
from kherad.domain.contracts import Action
from kherad.infrastructure import env as env_module


class Response:
    def __init__(self, payload=None, content=b"", status=200, content_type="application/json"):
        self._payload, self.content, self.status_code = payload, content, status
        self.headers = {"Content-Type": content_type}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class Session:
    """A requests-shaped session that records calls instead of making them."""

    def __init__(self, answers=None):
        self.headers, self.params, self.calls, self.answers = {}, {}, [], answers or {}

    def get(self, url, **kwargs):
        self.calls.append({"url": url, "headers": dict(self.headers), "params": {**self.params, **(kwargs.get("params") or {})}})
        for prefix, response in self.answers.items():
            if url.startswith(prefix):
                return response
        return Response({}, b"")


RECORD = {"doi": "10.1000/demo.1", "title": "A paper"}

#: Elsevier's full-text XML in its own shape: a record of identifiers, then the article.
ELSEVIER_XML = (
    b'<full-text-retrieval-response xmlns="http://www.elsevier.com/xml/svapi/article/dtd">'
    b"<coredata><prism:url>https://api.elsevier.com/content/article/pii/S1</prism:url>"
    b"<prism:doi>10.1000/demo.1</prism:doi><dc:title>A paper</dc:title>"
    b"<dc:description>Background We asked a question.</dc:description><prism:publisher>Elsevier</prism:publisher>"
    b"<dc:creator>Author, A</dc:creator></coredata><originalText><xocs:doc><xocs:meta><xocs:eid>1-s2.0</xocs:eid>"
    b"</xocs:meta><xocs:serial-item><article><head><ce:title>A paper</ce:title></head><body><ce:sections>"
    b"<ce:section><ce:section-title>Results</ce:section-title><ce:para>"
    + b"Patients were randomised and followed for a year. " * 40 +
    b"</ce:para><ce:table><ce:caption><ce:simple-para>Adverse events</ce:simple-para></ce:caption>"
    b"<tgroup><tbody><row>\n<entry>Injury: barotrauma</entry>\n<entry>4 (10%)</entry>\n<entry>0</entry>\n</row>"
    b"</tbody></tgroup></ce:table></ce:section></ce:sections></body><tail><ce:bibliography><ce:bib-reference>"
    b"Smith J, et al. An earlier trial.</ce:bib-reference></ce:bibliography></tail></article></xocs:serial-item>"
    b"</xocs:doc></originalText></full-text-retrieval-response>")


class Credentials(unittest.TestCase):
    def test_a_key_is_carried_on_the_session_not_in_the_url(self):
        for route, expected_header in (
                (ElsevierRoute("ELS-SECRET", Session()), ("X-ELS-APIKey", "ELS-SECRET")),
                (WileyRoute("WILEY-SECRET", Session()), ("Wiley-TDM-Client-Token", "WILEY-SECRET")),
                (CoreRoute("CORE-SECRET", Session()), ("Authorization", "Bearer CORE-SECRET"))):
            self.assertEqual(route.session.headers.get(expected_header[0]), expected_header[1])
        springer = SpringerRoute("SPRINGER-SECRET", Session())
        self.assertEqual(springer.session.params.get("api_key"), "SPRINGER-SECRET")
        for route in (ElsevierRoute("ELS-SECRET", Session()), WileyRoute("W", Session()),
                      SpringerRoute("SPRINGER-SECRET", Session())):
            for candidate in route.candidates("10.1000/demo.1", RECORD):
                self.assertNotIn("SECRET", candidate.locator, route.name)

    def test_a_key_that_reaches_a_locator_is_redacted_before_it_is_recorded(self):
        leaked = "https://api.example.org/x?doi=10.1/a&api_key=SECRET&format=pdf"
        self.assertEqual(redact(leaked), "https://api.example.org/x?doi=10.1/a&api_key=[redacted]&format=pdf")
        self.assertNotIn("SECRET", Attempt("r", leaked, "error").locator)
        self.assertNotIn("TOK", redact("https://x/y?access_token=TOK"))
        self.assertEqual(redact("https://x/y?page=2"), "https://x/y?page=2")


class Routes(unittest.TestCase):
    def test_elsevier_asks_for_the_article_by_doi(self):
        route = ElsevierRoute("k", Session())
        candidate = route.candidates("10.1000/demo.1", RECORD)[0]
        self.assertEqual(candidate.locator, "https://api.elsevier.com/content/article/doi/10.1000/demo.1")
        self.assertEqual(route.session.headers["Accept"], "text/xml")
        self.assertEqual(route.candidates("x", {"title": "no doi"}), [])

    def test_elsevier_first_page_is_not_the_paper(self):
        """Without an entitlement Elsevier answers 200 with the first page, and says so in a header."""
        def retrieve(status):
            answer = Response(content=b"%PDF-1.4 first page only", content_type="application/pdf")
            answer.headers["X-ELS-Status"] = status
            route = ElsevierRoute("k", Session({"https://api.elsevier.com": answer}))
            with tempfile.TemporaryDirectory() as directory:
                tool = FullTextRetriever(None, directory, routes=[route])
                observation = tool.execute({"prisma": {}}, Action("retrieve", "fulltext_retriever",
                                                                   {"record_key": "r", "record": RECORD}))
            return observation.result["state_update"]["retrieval"]["r"]
        limited = retrieve("WARNING - Response limited to first page because requestor not entitled to resource")
        self.assertFalse(limited["available"])
        [attempt] = limited["attempts"]
        self.assertEqual((attempt["route"], attempt["outcome"]), ("elsevier_api", "access_denied"))
        self.assertIn("limited to first page", attempt["reason"])
        whole = retrieve("OK")
        self.assertNotEqual(whole["attempts"][0]["outcome"], "access_denied", "an answer Elsevier calls whole is read")

    def test_elsevier_xml_is_read_as_the_article(self):
        from kherad.infrastructure.markup import is_markup, markup_to_text
        text = ELSEVIER_XML.decode()
        self.assertTrue(is_markup(text))
        read = markup_to_text(text)
        self.assertIn("# A paper", read)
        self.assertIn("## Abstract", read)
        self.assertIn("Background We asked a question.", read)
        self.assertIn("Results", read)
        self.assertIn("| Injury: barotrauma | 4 (10%) | 0 |", read, "a table row is one line")
        for left_out in ("api.elsevier.com", "Elsevier", "Author, A", "1-s2.0", "Smith J"):
            self.assertNotIn(left_out, read)

    def test_a_pmc_table_beside_its_image_is_read(self):
        """PMC wraps a table and its picture in <alternatives>; skipping that dropped every cell."""
        from kherad.infrastructure.markup import markup_to_text
        read = markup_to_text(
            "<article><body><sec><title>Results</title><table-wrap id='t1'><caption><title>Table 1</title></caption>"
            "<alternatives><graphic xlink:href='t1.jpg'/><table><tr><td>Onset to presentation (days)</td>"
            "<td>6.5 (4-10)</td></tr></table></alternatives><table-wrap-foot><p>a Median.</p></table-wrap-foot>"
            "</table-wrap><p>After the table.</p></sec></body></article>")
        self.assertIn("| Onset to presentation (days) | 6.5 (4-10) |", read)
        self.assertIn("a Median.", read)
        self.assertIn("After the table.", read)

    def test_a_formula_given_in_several_forms_is_read_once(self):
        from kherad.infrastructure.markup import markup_to_text
        read = markup_to_text(
            "<article><body><p>The rate <inline-formula><alternatives><tex-math>\\beta</tex-math>"
            "<mml:math><mml:mi>beta-in-mathml</mml:mi></mml:math></alternatives></inline-formula> was fixed.</p>"
            "</body></article>")
        self.assertNotIn("beta-in-mathml", read)
        self.assertIn("was fixed.", read)

    def test_elsevier_full_text_xml_is_retrieved_and_its_record_alone_is_not(self):
        def retrieve(content):
            answer = Response(content=content, content_type="text/xml")
            answer.headers["X-ELS-Status"] = "OK"
            route = ElsevierRoute("k", Session({"https://api.elsevier.com": answer}))
            with tempfile.TemporaryDirectory() as directory:
                tool = FullTextRetriever(None, directory, routes=[route])
                observation = tool.execute({"prisma": {}}, Action("retrieve", "fulltext_retriever",
                                                                   {"record_key": "r", "record": RECORD}))
                entry = observation.result["state_update"]["retrieval"]["r"]
                read = Path(entry["text_path"]).read_text(encoding="utf-8") if entry.get("text_path") else ""
            return entry, read
        whole, read = retrieve(ELSEVIER_XML)
        self.assertTrue(whole["available"], whole["attempts"])
        self.assertTrue(whole["artifact_path"].endswith(".xml"))
        self.assertIn("| Injury: barotrauma | 4 (10%) | 0 |", read)
        record_only, _ = retrieve(ELSEVIER_XML.split(b"<originalText>")[0] + b"</full-text-retrieval-response>")
        self.assertFalse(record_only["available"])
        self.assertEqual(record_only["attempts"][0]["outcome"], "access_denied")
        self.assertIn("without its full text", record_only["attempts"][0]["reason"])

    def test_springer_passes_the_doi_as_a_query_the_session_merges(self):
        route = SpringerRoute("k", Session())
        candidate = route.candidates("10.1000/demo.1", RECORD)[0]
        self.assertEqual(candidate.locator, "https://api.springernature.com/openaccess/jats")
        self.assertEqual(route.request_params(RECORD), {"q": "doi:10.1000/demo.1"})

    def test_core_reads_the_download_url_from_its_search(self):
        session = Session({"https://api.core.ac.uk": Response({"results": [{"downloadUrl": "https://core/pdf/1"}]})})
        candidates = CoreRoute("k", session).candidates("10.1000/demo.1", RECORD)
        self.assertEqual(candidates[0].locator, "https://core/pdf/1")
        self.assertEqual(session.calls[0]["params"]["q"], 'doi:"10.1000/demo.1"')
        empty = Session({"https://api.core.ac.uk": Response({"results": []})})
        self.assertEqual(CoreRoute("k", empty).candidates("10.1000/demo.1", RECORD), [])

    def test_a_route_appears_only_when_its_credential_does(self):
        with mock.patch.dict(os.environ, {"KHERAD_FULLTEXT_NETWORK": "1", "ELSEVIER_API_KEY": "",
                                          "SPRINGER_API_KEY": "", "WILEY_TDM_TOKEN": "", "CORE_API_KEY": "",
                                          "UNPAYWALL_EMAIL": ""}, clear=False):
            names = [r.name for r in default_routes({}, session=Session())]
            self.assertEqual(names, ["supplied_artifact", "europe_pmc_oa", "pmc_oa", "arxiv_oa", "openalex_oa"])
            self.assertEqual([k for k, v in env_module.retrieval_routes_available().items() if v],
                             ["supplied_artifact", "europe_pmc_oa", "pmc_oa", "arxiv_oa", "openalex_oa"])
        with mock.patch.dict(os.environ, {"KHERAD_FULLTEXT_NETWORK": "1", "ELSEVIER_API_KEY": "e",
                                          "SPRINGER_API_KEY": "s", "WILEY_TDM_TOKEN": "w", "CORE_API_KEY": "c",
                                          "UNPAYWALL_EMAIL": "me@example.org"}, clear=False):
            names = [r.name for r in default_routes({}, session=Session())]
            self.assertEqual(names, ["supplied_artifact", "europe_pmc_oa", "pmc_oa", "arxiv_oa", "springer_oa", "core_oa",
                                     "unpaywall_oa", "openalex_oa", "elsevier_api", "wiley_tdm"],
                             "open access is tried before a licensed entitlement is spent")

    def test_no_route_but_the_supplied_file_when_the_network_is_off(self):
        with mock.patch.dict(os.environ, {"KHERAD_FULLTEXT_NETWORK": "0", "UNPAYWALL_EMAIL": "",
                                          "ELSEVIER_API_KEY": "e"}, clear=False):
            self.assertEqual([r.name for r in default_routes({}, session=Session())], ["supplied_artifact"])


class NotJson(Response):
    def json(self):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")


class Unreachable(Session):
    """A service that cannot be reached, whose error names the URL it was asked."""

    def get(self, url, **kwargs):
        raise requests.exceptions.ConnectionError(
            f"Max retries exceeded with url: {url}?api_key=SECRET&mailto=me@example.org")


def lookup_routes(session):
    """The five routes that ask a service where a copy is before reading one."""
    return [EuropePmcRoute(session), PmcRoute(session), UnpaywallRoute("me@example.org", session),
            OpenAlexRoute(session), CoreRoute("SECRET", session)]


class AFailedLookupIsNotAMissingCopy(unittest.TestCase):
    """A service that is down has not said it holds no copy.

    The lookup routes used to answer an empty list whatever went wrong, so a
    report whose open copy sat behind a failing service was recorded as one
    with "no open-access copy", and the attempt list never said a service
    had failed.
    """

    def test_an_error_status_raises(self):
        for status in (403, 429, 500, 503):
            for route in lookup_routes(Session({"https://": Response({}, status=status)})):
                with self.subTest(route=route.name, status=status), \
                        self.assertRaisesRegex(LookupFailed, f"^HTTP {status}$"):
                    route.candidates("r", RECORD)

    def test_an_unreachable_service_raises_without_its_url(self):
        for route in lookup_routes(Unreachable()):
            with self.subTest(route=route.name), self.assertRaises(LookupFailed) as caught:
                route.candidates("r", RECORD)
            self.assertEqual(str(caught.exception), "ConnectionError")

    def test_an_answer_that_is_not_json_raises(self):
        for route in lookup_routes(Session({"https://": NotJson()})):
            with self.subTest(route=route.name), self.assertRaisesRegex(LookupFailed, "not JSON"):
                route.candidates("r", RECORD)

    def test_a_service_with_no_such_work_is_still_no_copy(self):
        # Unpaywall and OpenAlex answer 404 for a DOI they do not know.
        for status in (404, 410):
            for route in lookup_routes(Session({"https://": Response({}, status=status)})):
                with self.subTest(route=route.name, status=status):
                    self.assertEqual(route.candidates("r", RECORD), [])

    def test_the_retrieval_records_the_failure_and_not_a_missing_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            tool = FullTextRetriever(None, directory, routes=lookup_routes(Unreachable()))
            observation = tool.execute({"prisma": {}}, Action("retrieve", "fulltext_retriever",
                                                               {"record_key": "r", "record": RECORD}))
        entry = observation.result["state_update"]["retrieval"]["r"]
        self.assertFalse(entry["available"])
        self.assertEqual([(a["route"], a["outcome"]) for a in entry["attempts"]],
                         [("europe_pmc_oa", "error"), ("pmc_oa", "error"), ("unpaywall_oa", "error"),
                          ("openalex_oa", "error"), ("core_oa", "error")])
        self.assertNotIn("no open-access copy could be located", entry["failure_reason"])
        self.assertIn("europe_pmc_oa: looking for a copy failed: LookupFailed: ConnectionError",
                      entry["failure_reason"])
        written = json.dumps(observation.result["state_update"]) + repr(observation)
        for leaked in ("SECRET", "me@example.org", "https://"):
            self.assertNotIn(leaked, written)


class PubMedCentral(unittest.TestCase):
    """NCBI's copy of a PubMed Central article: found by its PMID or DOI, refused when it is only the record."""

    ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    FRONT = b'<?xml version="1.0"?><pmc-articleset><article><front><article-meta><title-group>' \
            b"<article-title>A paper</article-title></title-group></article-meta></front>"

    def found(self, ids):
        return Response({"esearchresult": {"idlist": ids}})

    def test_it_asks_for_the_pmid_and_fetches_that_article(self):
        session = Session({self.ESEARCH: self.found(["4336985"])})
        candidates = PmcRoute(session).candidates("r", {"pmid": "25709790", "doi": "10.1000/demo.1"})
        self.assertEqual(session.calls[0]["params"]["term"], "25709790[pmid]")
        self.assertEqual(session.calls[0]["params"]["db"], "pmc")
        self.assertEqual([c.locator for c in candidates], [f"{self.EFETCH}?db=pmc&id=4336985"])

    def test_a_doi_is_asked_for_when_there_is_no_pmid(self):
        session = Session({self.ESEARCH: self.found(["7993015"])})
        PmcRoute(session).candidates("r", RECORD)
        self.assertEqual(session.calls[0]["params"]["term"], '"10.1000/demo.1"[doi]')

    def test_a_known_pmcid_is_not_looked_up(self):
        session = Session()
        candidates = PmcRoute(session).candidates("r", {"identifiers": {"pmcid": "PMC123"}})
        self.assertEqual((session.calls, [c.locator for c in candidates]), ([], [f"{self.EFETCH}?db=pmc&id=123"]))

    def test_no_article_or_more_than_one_is_no_copy(self):
        for ids in ([], ["1", "2"]):
            with self.subTest(ids=ids):
                self.assertEqual(PmcRoute(Session({self.ESEARCH: self.found(ids)})).candidates("r", RECORD), [])
        self.assertEqual(PmcRoute(Session()).candidates("r", {"title": "no identifiers"}), [])

    def test_the_record_without_its_body_is_not_the_paper(self):
        record = b"<!-- The publisher of this article does not allow downloading of the full text in XML form. -->"
        body = b"<body><sec><p>" + b"Patients were randomised and followed for a year. " * 60 + b"</p></sec></body>"
        session = Session({self.ESEARCH: self.found(["9"]),
                           self.EFETCH: Response(content=self.FRONT + record + b"</article></pmc-articleset>",
                                                 content_type="text/xml")})
        with tempfile.TemporaryDirectory() as directory:
            tool = FullTextRetriever(None, directory, routes=[PmcRoute(session)])
            entry = tool.execute({"prisma": {}}, Action("retrieve", "fulltext_retriever", {
                "record_key": "r", "record": RECORD})).result["state_update"]["retrieval"]["r"]
            self.assertFalse(entry["available"])
            self.assertEqual(entry["attempts"][0]["outcome"], "access_denied")
            session.answers[self.EFETCH] = Response(content=self.FRONT + body + b"</article></pmc-articleset>",
                                                    content_type="text/xml")
            entry = tool.execute({"prisma": {}}, Action("retrieve", "fulltext_retriever", {
                "record_key": "r", "record": RECORD})).result["state_update"]["retrieval"]["r"]
            self.assertTrue(entry["available"])
            self.assertEqual(entry["source"], "pmc_oa")


class EnvFile(unittest.TestCase):
    def test_values_load_without_overriding_the_shell(self):
        text = ('# a comment\n\nKHERAD_LLM_MODEL="quoted-model"\n'
                "export ELSEVIER_API_KEY=els-key\nEMPTY=\nnot a pair\n")
        self.assertEqual(env_module.parse_env(text),
                         {"KHERAD_LLM_MODEL": "quoted-model", "ELSEVIER_API_KEY": "els-key", "EMPTY": ""})
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"; path.write_text(text, encoding="utf-8")
            with mock.patch.dict(os.environ, {"KHERAD_LLM_MODEL": "from-the-shell"}, clear=False):
                os.environ.pop("ELSEVIER_API_KEY", None)
                supplied = env_module.load_env(path)
                self.assertEqual(supplied, ["ELSEVIER_API_KEY"])
                self.assertEqual(os.environ["KHERAD_LLM_MODEL"], "from-the-shell")
                self.assertEqual(os.environ["ELSEVIER_API_KEY"], "els-key")
        self.assertEqual(env_module.load_env("/nonexistent/.env"), [])

    def test_the_status_view_reports_presence_and_never_a_value(self):
        with mock.patch.dict(os.environ, {"ELSEVIER_API_KEY": "super-secret"}, clear=False):
            status = env_module.credential_status()
            elsevier = next(item for item in status if item["name"] == "ELSEVIER_API_KEY")
            self.assertTrue(elsevier["present"])
            self.assertNotIn("super-secret", repr(status))


class AutomatedContinuesWithWhatItGot(unittest.TestCase):
    """A full text that cannot be obtained stops that report, not the review."""

    def test_the_review_completes_and_only_retrieved_reports_can_be_included(self):
        import tempfile
        from pathlib import Path

        from kherad.domain.execution import decision_of_record, included_keys
        from tests.support.demo_review import REVIEW_ID, demo_service
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, service = demo_service(Path(tmp.name), [])
        service.update_configuration({"execution_policy": {"mode": "automated", "human_checkpoints": []}})
        self.assertTrue(service.start_run().get("started"))
        service._run_thread.join(180)
        self.assertIsNone(service._run_error)
        state = store.get_state(REVIEW_ID)
        self.assertEqual(state["status"], "completed", "a failed download must not stall an automated review")

        live = {k: v for k, v in state["fulltext_eligibility"].items() if not v.get("withdrawn")}
        retrieved = {k for k, v in live.items() if v.get("full_text_available")}
        missing = {k for k, v in live.items() if v.get("full_text_available") is False}
        self.assertTrue(missing, "the demo must fail to retrieve something for this to mean anything")
        for key in missing:
            decision = decision_of_record(live[key], state, "eligibility")
            self.assertEqual(decision.get("decision"), "not_retrieved")
            self.assertEqual(decision.get("standardized_reason"), "full_text_unavailable")
            self.assertTrue(decision.get("automated"))
        self.assertTrue(set(included_keys(state, "fulltext_eligibility")) <= retrieved,
                        "nothing was included on a document the review never read")
        self.assertEqual(state["prisma"]["reports_not_retrieved"], len(missing),
                         "PRISMA reports them as not retrieved rather than hiding them")
