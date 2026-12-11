"""Many reviews in one workspace, and nothing shared between them."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

from kherad.application.registry import ReviewRegistry

PROTOCOL = {"research_question": "q", "inclusion_criteria": ["adults"], "exclusion_criteria": [],
            "search_sources": ["pubmed"], "version": 1,
            "human_approval_gates": ["criteria", "search", "screening", "final"]}


class Registry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.reg = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")

    def tearDown(self):
        self.tmp.cleanup()

    def test_an_empty_directory_has_no_reviews(self):
        self.assertEqual(self.reg.ids(), [])
        self.assertEqual(self.reg.listing(), [])

    def test_creating_two_reviews_gives_two_isolated_stores(self):
        self.reg.create({**PROTOCOL, "title": "First"}, "one")
        self.reg.create({**PROTOCOL, "title": "Second"}, "two")
        self.assertEqual(self.reg.ids(), ["one", "two"])
        first, second = self.reg.service("one"), self.reg.service("two")
        self.assertNotEqual(first.store.path, second.store.path)
        for review_id in ("one", "two"):
            root = Path(self.tmp.name) / review_id
            self.assertTrue((root / "review.sqlite3").is_file())
            self.assertTrue((root / "artifacts").is_dir())
            self.assertTrue((root / "config.json").is_file())

    def test_a_protocols_time_window_is_stored_parsed(self):
        """A run script declared windows as text and synthesis, which reads the parsed form, stopped."""
        strategy = {"outcomes": [{"name": "IQ", "time_window": "3 to <5 years"}], "subgroups": []}
        self.reg.create({**PROTOCOL, "title": "Windows", "synthesis_strategy": strategy}, "w")
        stored = self.reg.service("w").store.get_state("w")["review_config"]["synthesis_strategy"]
        self.assertEqual(stored["outcomes"][0]["time_window"]["label"], "3 to <5 years")

    def test_writing_to_one_review_leaves_the_other_untouched(self):
        """The property the dashboard rests on. Isolation is inherited from the
        store being per review, not enforced by the layer above."""
        self.reg.create({**PROTOCOL, "title": "First"}, "one")
        self.reg.create({**PROTOCOL, "title": "Second"}, "two")
        self.reg.service("one").store.record_event(
            "one", event_id="e1", action="seed",
            state_update={"records": {"r1": {"record_key": "r1", "title": "t"}}})
        self.assertEqual(self.reg.summary("one")["records"], 1)
        self.assertEqual(self.reg.summary("two")["records"], 0)

    def test_a_service_is_built_once_and_reused(self):
        self.reg.create(PROTOCOL, "one")
        self.assertIs(self.reg.service("one"), self.reg.service("one"))

    def test_an_unknown_review_is_refused_rather_than_created(self):
        with self.assertRaises(KeyError):
            self.reg.service("never-existed")

    def test_a_duplicate_id_is_refused(self):
        self.reg.create(PROTOCOL, "one")
        with self.assertRaises(ValueError):
            self.reg.create(PROTOCOL, "one")

    def test_an_id_cannot_escape_the_data_directory(self):
        """The id becomes a directory name, so it is a path if nothing stops it."""
        for bad in ("../outside", "a/b", ".hidden", "..", "  "):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.reg.create(PROTOCOL, bad)
        self.assertEqual(sorted(p.name for p in Path(self.tmp.name).iterdir()), [])

    def test_no_id_generates_one_rather_than_failing(self):
        """Same behaviour as `init`: a review can be created before it is named."""
        row = self.reg.create({**PROTOCOL, "title": "Untitled"})
        self.assertTrue(row["review_id"].startswith("review-"))
        self.assertEqual(self.reg.ids(), [row["review_id"]])

    def test_archiving_hides_a_review_without_deleting_it(self):
        self.reg.create({**PROTOCOL, "title": "First"}, "one")
        self.reg.create({**PROTOCOL, "title": "Second"}, "two")
        self.reg.set_archived("one", True, note="superseded")
        self.assertEqual([r["review_id"] for r in self.reg.listing()], ["two"])
        self.assertEqual({r["review_id"] for r in self.reg.listing(include_archived=True)}, {"one", "two"})
        self.assertTrue((Path(self.tmp.name) / "one" / "review.sqlite3").is_file())

    def test_archiving_is_recorded_in_that_review_s_own_ledger(self):
        """So a review carries its own history of being put away and taken out."""
        self.reg.create(PROTOCOL, "one")
        self.reg.set_archived("one", True, note="superseded")
        actions = [e["action"] for e in self.reg.service("one").store.events("one")]
        self.assertIn("review_archived", actions)
        self.reg.set_archived("one", False)
        self.assertIn("review_restored", [e["action"] for e in self.reg.service("one").store.events("one")])
        self.assertFalse(self.reg.summary("one")["archived"])

    def test_the_summary_reports_what_the_dashboard_shows(self):
        self.reg.create({**PROTOCOL, "title": "First"}, "one")
        row = self.reg.summary("one")
        self.assertEqual(row["title"], "First")
        self.assertEqual(row["status"], "running")
        self.assertEqual((row["records"], row["screened"], row["decided"], row["awaiting_you"]), (0, 0, 0, 0))


class ConcurrentRequests(unittest.TestCase):
    """The server answers each request on its own thread; the dashboard asks for every review at once."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me").create({**PROTOCOL, "title": "One"}, "one")

    def test_first_requests_at_once_build_one_service(self):
        built = []

        def slow_builder(review_id, store):
            built.append(review_id)
            time.sleep(0.05)   # composing agents takes time; long enough for the others to arrive
            return None

        reg = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me", orchestrator_builder=slow_builder)
        start = threading.Barrier(6)
        services = []

        def request():
            start.wait()
            services.append(reg.service("one"))

        threads = [threading.Thread(target=request) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(built), 1, "each extra build opened another connection to the same review")
        self.assertEqual(len({id(service) for service in services}), 1)

    def test_the_dashboard_reads_the_shared_connection_under_the_store_lock(self):
        reg = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")
        store = reg.service("one").store
        real = store.connection
        unlocked = []

        class Guarded:
            def __getattr__(self, name):
                if name == "execute" and not store._lock._is_owned():
                    unlocked.append(name)
                return getattr(real, name)

        store.connection = Guarded()
        try:
            row = reg.summary("one")
        finally:
            store.connection = real
        self.assertEqual(unlocked, [], "a query beside another request's broke the shared connection")
        self.assertTrue(row["updated_at"])


class UnknownPathsWithNoReviewOpen(unittest.TestCase):
    """A workspace serving many reviews has none selected until a path names one.

    A GET for anything that was neither a static file nor under /api/ went on to
    the route table, which is built from the review's service -- None here -- so
    the handler crashed and the browser got an empty reply instead of a 404.
    """

    def setUp(self):
        import threading

        from kherad.interfaces.http import create_server
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.server = create_server(ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me"), port=0)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def get(self, path):
        import json
        import urllib.request
        from urllib.error import HTTPError
        request = urllib.request.Request(f"http://127.0.0.1:{self.server.server_address[1]}{path}",
                                         headers={"Authorization": f"Bearer {self.server.auth_token}"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read()
        except HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_a_path_outside_the_api_is_not_found(self):
        for path in ("/favicon.ico", "/js/disclosure.js", "/static/nope.txt"):
            with self.subTest(path):
                self.assertEqual(self.get(path), (404, {"error": "not found"}))

    def test_an_api_path_asks_for_a_review(self):
        self.assertEqual(self.get("/api/overview"), (404, {"error": "open a review first"}))

    def test_the_page_and_the_dashboard_are_still_served(self):
        self.assertEqual(self.get("/")[0], 200)
        self.assertEqual(self.get("/api/reviews")[0], 200)


class NewReviewsRunAutomated(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.reg = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_new_review_is_fully_automated_by_default_and_says_so(self):
        from kherad.domain.execution import ExecutionPolicy
        self.reg.create(PROTOCOL, "auto")
        state = self.reg.service("auto")._state()
        self.assertEqual(state["review_config"]["execution_policy"]["mode"], "automated")
        policy = ExecutionPolicy.from_state(state)
        self.assertEqual((policy.decides_records("screening"), policy.requires_human("final")), ("automated", False))

    def test_a_protocol_that_names_its_policy_keeps_it(self):
        self.reg.create({**PROTOCOL, "screening_policy": {"human_required": True}}, "people")
        state = self.reg.service("people")._state()
        self.assertIsNone((state.get("review_config") or {}).get("execution_policy"))
