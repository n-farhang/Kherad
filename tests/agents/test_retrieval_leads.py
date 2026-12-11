"""A landing page, a redirect or a PMC link is a lead to the open copy, not a dead end."""
import tempfile
import unittest

from kherad.agents.fulltext.retrieval import FullTextRetriever, europe_pmc_copy, linked_copies
from kherad.agents.fulltext.routes import OpenAlexRoute, UnpaywallRoute
from kherad.domain.contracts import Action
from kherad.domain.state.keys import Phase

DOI = "10.9999/lead.1"
RECORD = {"doi": DOI, "title": "Wearable actigraphy and machine learning for chronic disease prediction"}
FULL_TEXT = (f"{RECORD['title']}\ndoi: {DOI}\n" + "Methods and results. " * 120).encode()


class Response:
    def __init__(self, content=b"", status=200, url=None, content_type=None):
        self.content, self.status_code, self.url = content, status, url
        self.headers = {"Content-Type": content_type} if content_type else {}


class Session:
    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def get(self, url, **_):
        self.asked.append(url)
        page = self.pages.get(url)
        return page if isinstance(page, Response) else Response(b"", 404, url)


class Fixed:
    name = "unpaywall_oa"

    def __init__(self, session, *urls):
        self.session, self.urls = session, urls

    def candidates(self, key, record):
        from kherad.agents.fulltext.routes import Candidate
        return [Candidate(self.name, url) for url in self.urls]


def retrieve(session, *urls):
    with tempfile.TemporaryDirectory() as tmp:
        tool = FullTextRetriever(None, tmp, routes=[Fixed(session, *urls)])
        result = tool.execute({}, Action("retrieve_full_text", tool.name, {"record_key": DOI, "record": RECORD}))
        return result.result.state_update[Phase.RETRIEVAL.collection][DOI]


def html(body):
    return Response(f"<!doctype html><html><head>{body}</head><body>article</body></html>".encode(),
                    content_type="text/html")


class FollowingLeads(unittest.TestCase):
    def test_a_landing_page_hands_over_the_pdf_it_names(self):
        landing = "https://journal.example/article/1"
        session = Session({landing: html('<meta name="citation_pdf_url" content="/article/1.pdf?x=1&amp;y=2">'),
                           "https://journal.example/article/1.pdf?x=1&y=2": Response(FULL_TEXT)})
        entry = retrieve(session, landing)
        self.assertTrue(entry["available"])
        self.assertEqual([a["outcome"] for a in entry["attempts"]], ["unusable", "obtained"])
        self.assertIn("linked from the landing page", entry["copy_note"])

    def test_a_redirect_page_is_followed_one_hop(self):
        stub, target = "https://linkinghub.example/retrieve/pii/X", "https://www.example.org/science/article/X"
        session = Session({stub: html(f'<meta http-equiv="REFRESH" content="2; url={target}">'),
                           target: Response(b"", 403, target)})
        entry = retrieve(session, stub)
        self.assertFalse(entry["available"])
        self.assertEqual([a["outcome"] for a in entry["attempts"]], ["unusable", "access_denied"])
        self.assertEqual(session.asked.count(target), 1)  # a 403 is never retried

    def test_a_quoted_redirect_target_is_read(self):
        found = linked_copies("r", b"<meta HTTP-EQUIV=\"REFRESH\" content=\"2; url='/next?a=1&amp;b=2'\"/>",
                              "https://hub.example/retrieve/1")
        self.assertEqual([c.locator for c in found], ["https://hub.example/next?a=1&b=2"])

    def test_a_page_reserving_text_and_data_mining_is_not_followed(self):
        stub, target = "https://hub.example/retrieve/1", "https://hub.example/article/1.pdf"
        session = Session({stub: html('<meta name="tdm-reservation" content="1" />'
                                      f'<meta http-equiv="refresh" content="2; url={target}">'),
                           target: Response(FULL_TEXT)})
        entry = retrieve(session, stub)
        self.assertFalse(entry["available"])
        self.assertNotIn(target, session.asked)
        self.assertIn("TDMRep", entry["attempts"][0]["reason"])

    def test_a_publisher_access_page_is_not_followed(self):
        wall = "https://journal.example/paywalled"
        session = Session({wall: html('<title>Get access</title><meta name="citation_pdf_url" '
                                      'content="https://journal.example/p.pdf">Buy article')})
        entry = retrieve(session, wall)
        self.assertEqual([a["outcome"] for a in entry["attempts"]], ["access_denied"])
        self.assertNotIn("https://journal.example/p.pdf", session.asked)

    def test_a_pmc_link_is_read_through_europe_pmc(self):
        pmc_pdf = "https://pmc.ncbi.nlm.nih.gov/articles/PMC123456/pdf/paper.pdf"
        xml = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC123456/fullTextXML"
        session = Session({xml: Response(b"<?xml version='1.0'?><article>" + FULL_TEXT + b"</article>")})
        entry = retrieve(session, pmc_pdf)
        self.assertTrue(entry["available"])
        self.assertEqual(session.asked, [xml])
        self.assertIn("Europe PMC full text of PMC123456", entry["copy_note"])

    def test_leads_are_bounded(self):
        pages = {f"https://a.example/{i}": html(f'<meta name="citation_pdf_url" content="https://a.example/{i + 1}">')
                 for i in range(20)}
        session = Session(pages)
        entry = retrieve(session, "https://a.example/0")
        self.assertLessEqual(len(entry["attempts"]), 5)

    def test_only_http_links_are_followed(self):
        found = linked_copies("r", b'<meta name="citation_pdf_url" content="javascript:alert(1)">', "https://x.example/")
        self.assertEqual(found, [])
        self.assertIsNone(europe_pmc_copy("r", "https://doi.org/10.1/x"))


class EveryOpenLocation(unittest.TestCase):
    def test_openalex_lists_every_open_location_with_its_version(self):
        payload = {"open_access": {"is_oa": True},
                   "best_oa_location": {"pdf_url": None, "landing_page_url": "https://doi.org/x", "is_oa": True,
                                        "version": "publishedVersion", "source": {"display_name": "Journal"}},
                   "locations": [{"is_oa": False, "pdf_url": "https://closed.example/p.pdf"},
                                 {"is_oa": True, "pdf_url": "https://www.medrxiv.org/p.full.pdf",
                                  "version": "submittedVersion", "source": {"display_name": "medRxiv"}}]}
        route = OpenAlexRoute(session=object())
        route._json = lambda url, params=None: payload
        found = route.candidates("k", {"doi": "10.1/x"})
        self.assertEqual([c.locator for c in found], ["https://doi.org/x", "https://www.medrxiv.org/p.full.pdf"])
        self.assertEqual(found[1].note, "medRxiv, submittedVersion")

    def test_unpaywall_keeps_repository_copies_beyond_the_first_three(self):
        locations = [{"url_for_pdf": f"https://repo{i}.example/p.pdf", "url": f"https://repo{i}.example/",
                      "host_type": "repository", "version": "acceptedVersion"} for i in range(5)]
        route = UnpaywallRoute("me@example.org", session=object())
        route._json = lambda url, params=None: {"best_oa_location": None, "oa_locations": locations}
        found = route.candidates("k", {"doi": "10.1/x"})
        self.assertEqual(len(found), 6)
        self.assertEqual(found[0].note, "repository, acceptedVersion")


if __name__ == "__main__":
    unittest.main()
