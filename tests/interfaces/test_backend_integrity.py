"""Backend integrity: durability, atomicity, derived accounting, and the HTTP edge.

These are the properties a provenance-preserving review has to hold even when
something goes wrong: a concurrent writer, a failed write, a crash between two
related writes, a drifted counter, or a page in the reviewer's browser that is
not the workspace.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from urllib.error import HTTPError

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.agents.reporting import reconcile_prisma
from kherad.agents.search.models import BibliographicRecord
from kherad.agents.search.repository import SearchRepository
from kherad.application import HumanReviewService
from kherad.application.composition import build_default_orchestrator
from kherad.application.registry import ReviewRegistry
from kherad.domain.audits import ledger_reconstruction_audit
from kherad.domain.derivations import PRISMA_COUNT_KEYS, derive_prisma_counts, prisma_counts
from kherad.domain.state import new_event_id
from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.http import SESSION_COOKIE, SessionStore, _same_origin, create_server, workspace_url


def _record(title: str, doi: str) -> BibliographicRecord:
    return BibliographicRecord(title, "pubmed", ["A"], "J", "2020-01-01", doi=doi)


class DurabilityTests(unittest.TestCase):
    """A write either lands whole or not at all, and never overwrites another."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "review.sqlite3"
        self.store = ReviewStateStore(self.path)
        self.store.create("r", 1, {"status": "running"})

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_concurrent_writers_do_not_lose_updates(self):
        writers, per_writer = 6, 12
        errors: list[BaseException] = []

        def write(index: int) -> None:
            try:
                for step in range(per_writer):
                    self.store.record_event(
                        "r", event_id=new_event_id("r", f"w{index}"), action="screen",
                        state_update={"screening": {f"{index}-{step}": {"decision": "include"}}},
                    )
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(i,)) for i in range(writers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        state = self.store.get_state("r")
        # Every single decision survived: a read-modify-write that was not
        # serialised would drop whichever writer committed first.
        self.assertEqual(len(state["screening"]), writers * per_writer)
        self.assertEqual(self.store.event_count("r"), writers * per_writer + 1)

    def test_separate_connections_do_not_lose_updates(self):
        """Two processes on one review file: `serve` and a CLI run, say."""
        second = ReviewStateStore(self.path)
        self.addCleanup(second.close)
        errors: list[BaseException] = []

        def write(store: ReviewStateStore, tag: str) -> None:
            try:
                for step in range(10):
                    store.record_event("r", event_id=new_event_id("r", tag), action="screen",
                                       state_update={"screening": {f"{tag}-{step}": {"decision": "include"}}})
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(self.store, "a")),
                   threading.Thread(target=write, args=(second, "b"))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        self.assertEqual(len(self.store.get_state("r")["screening"]), 20)

    def test_failed_write_leaves_neither_event_nor_state(self):
        self.store.record_event("r", event_id="dup", action="screen", state_update={"marker": 1})
        before = self.store.get_state("r")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.record_event("r", event_id="dup", action="screen", state_update={"marker": 2})
        self.assertEqual(self.store.get_state("r"), before)
        self.assertEqual(self.store.get_state("r")["marker"], 1)
        # The connection is usable again: a rollback ran, no lock is held.
        self.store.record_event("r", event_id="after", action="screen", state_update={"marker": 3})
        self.assertEqual(self.store.get_state("r")["marker"], 3)

    def test_transaction_groups_related_events_atomically(self):
        before_events = self.store.event_count("r")
        with self.assertRaises(RuntimeError):
            with self.store.transaction():
                self.store.record_event("r", event_id="one", action="decide", state_update={"decision": "include"})
                raise RuntimeError("crash between the decision and what it unblocks")
        self.assertEqual(self.store.event_count("r"), before_events)
        self.assertNotIn("decision", self.store.get_state("r"))

    def test_nested_transactions_commit_once(self):
        with self.store.transaction():
            self.store.record_event("r", event_id="a", action="x", state_update={"a": 1})
            with self.store.transaction():
                self.store.record_event("r", event_id="b", action="y", state_update={"b": 2})
        state = self.store.get_state("r")
        self.assertEqual((state["a"], state["b"]), (1, 2))
        self.assertFalse(self.store.in_transaction)

    def test_repository_writes_join_the_callers_transaction(self):
        repository = SearchRepository(self.store.connection)
        with self.assertRaises(RuntimeError):
            with self.store.transaction():
                repository.ingest([_record("t", "10.1/a")], "q")
                self.store.record_event("r", event_id="imp", action="records_imported", state_update={"records": {"x": {}}})
                raise RuntimeError("provenance write failed")
        # Records the ledger cannot account for are worse than no records.
        self.assertEqual(repository.count_records(), 0)
        self.assertNotIn("records", self.store.get_state("r"))

    def test_building_a_repository_does_not_commit_an_open_transaction(self):
        """An /api/overview poll must not publish a half-written state."""
        with self.assertRaises(RuntimeError):
            with self.store.transaction():
                self.store.record_event("r", event_id="mid", action="x", state_update={"half": True})
                SearchRepository(self.store.connection)  # what _repository_counts used to do
                raise RuntimeError("run failed after the first of two events")
        self.assertNotIn("half", self.store.get_state("r"))

    def test_backup_captures_commits_still_in_the_wal(self):
        self.store.record_event("r", event_id="latest", action="decide",
                                state_update={"screening": {"a": {"decision": "include"}}})
        copy_path = Path(self.tmp.name) / "backup.sqlite3"
        self.store.backup(copy_path)
        # A plain file copy would miss this if the WAL had not been checkpointed.
        restored = ReviewStateStore(copy_path)
        self.addCleanup(restored.close)
        self.assertEqual(restored.get_state("r")["screening"]["a"]["decision"], "include")
        self.assertEqual(restored.event_count("r"), self.store.event_count("r"))

    def test_event_ids_are_unique_under_concurrency(self):
        ids: list[str] = []
        lock = threading.Lock()

        def make() -> None:
            local = [new_event_id("r", "decision") for _ in range(200)]
            with lock:
                ids.extend(local)

        threads = [threading.Thread(target=make) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(ids), len(set(ids)))


class PrismaAccountingTests(unittest.TestCase):
    """PRISMA counts are derived from the decisions, and drift is reported."""

    @staticmethod
    def _state() -> dict:
        return {
            "prisma": {"records_identified": 5, "unique_records": 4, "duplicate_occurrences": 1},
            "screening": {
                "a": {"human_final_decision": {"decision": "include"}},
                "b": {"human_final_decision": {"decision": "exclude", "standardized_reason": "wrong_population"}},
                "c": {"human_final_decision": {"decision": "exclude", "standardized_reason": "wrong_population"}},
                "d": {"human_final_decision": None},
            },
            "fulltext_eligibility": {
                "a": {"full_text_available": True, "human_final_decision": {"decision": "include"}},
            },
        }

    def test_every_flow_count_is_present_and_zero_rather_than_missing(self):
        counts = derive_prisma_counts({"prisma": {}, "screening": {}, "fulltext_eligibility": {}})
        self.assertEqual(set(counts), set(PRISMA_COUNT_KEYS))
        self.assertTrue(all(value == 0 for value in counts.values()), counts)

    def test_counts_are_derived_from_the_human_decisions(self):
        counts = derive_prisma_counts(self._state())
        self.assertEqual(counts["records_screened"], 3)      # "d" has no decision yet
        self.assertEqual(counts["title_abstract_excluded"], 2)
        self.assertEqual(counts["records_requiring_full_text"], 1)
        self.assertEqual(counts["reports_assessed"], 1)
        self.assertEqual(counts["studies_included"], 1)
        self.assertEqual(counts["reports_excluded"], 0)
        self.assertEqual(counts["reports_not_retrieved"], 0)

    def test_a_flow_drawn_mid_review_accounts_for_what_is_not_yet_decided(self):
        # Four unique records, three screened: one waits. One report sought, none
        # assessed or recorded as not retrieved: it waits too. Each step then adds up.
        state = self._state()
        state["fulltext_eligibility"] = {}
        counts = derive_prisma_counts(state)
        self.assertEqual(counts["records_awaiting_screening"], 1)
        self.assertEqual(counts["records_screened"] + counts["records_awaiting_screening"], counts["unique_records"])
        self.assertEqual(counts["reports_awaiting_assessment"], 1)
        state["screening"]["d"] = {"human_final_decision": {"decision": "exclude"}}
        state["fulltext_eligibility"] = {"a": {"full_text_available": True,
                                               "human_final_decision": {"decision": "include"}}}
        counts = derive_prisma_counts(state)
        self.assertEqual((counts["records_awaiting_screening"], counts["reports_awaiting_assessment"]), (0, 0))

    def test_uncertain_eligibility_is_not_an_assessment_outcome(self):
        state = self._state()
        state["fulltext_eligibility"]["a"]["human_final_decision"] = {"decision": "uncertain"}
        counts = derive_prisma_counts(state)
        self.assertEqual(counts["reports_assessed"], 0)
        self.assertEqual(counts["studies_included"], 0)

    def test_withdrawn_entries_do_not_count(self):
        state = self._state()
        state["fulltext_eligibility"]["z"] = {"full_text_available": False, "withdrawn": True,
                                              "human_final_decision": {"decision": "exclude",
                                                                       "standardized_reason": "full_text_unavailable"}}
        counts = derive_prisma_counts(state)
        self.assertEqual(counts["reports_not_retrieved"], 0)
        self.assertEqual(counts["reports_excluded"], 0)
        self.assertEqual(prisma_counts(state)["full_text_exclusion_reasons"], {})

    def test_reports_and_studies_are_counted_separately(self):
        state = self._state()
        # two records included at title/abstract, so two reports are sought
        state["screening"]["d"] = {"human_final_decision": {"decision": "include"}}
        state["fulltext_eligibility"]["b"] = {"full_text_available": True,
                                              "human_final_decision": {"decision": "include"}}
        counts = derive_prisma_counts(state)
        # Two reports, no grouping recorded: each stands as its own study.
        self.assertEqual((counts["reports_included"], counts["studies_included"]), (2, 2))
        # Once the reviewer says both describe one study, the study count drops
        # and the report count does not.
        state["report_study_links"] = {"a": "study-1", "b": "study-1"}
        counts = derive_prisma_counts(state)
        self.assertEqual((counts["reports_included"], counts["studies_included"]), (2, 1))
        self.assertEqual(reconcile_prisma(state), [])

    def test_more_studies_than_reports_is_reported(self):
        state = self._state()
        state["prisma"]["studies_included"] = 9
        self.assertTrue(any("more studies included than reports" in e for e in reconcile_prisma(state))
                        or any("studies included" in e for e in reconcile_prisma(state)))

    def test_the_report_discloses_when_no_study_grouping_was_recorded(self):
        from kherad.agents.reporting import build_prisma_report
        state = {
            "screening": {"a": {"human_final_decision": {"decision": "include"}}},
            "fulltext_eligibility": {"a": {"human_final_decision": {"decision": "include"}}},
            "extraction": {}, "risk_of_bias": {}, "synthesis": {"result": {}},
            "prisma": {}, "searched_sources": ["pubmed"], "last_query": "q",
            "criteria_approved": True, "search_sufficient": True, "deduplicated": True,
            "screening_complete": True, "fulltext_complete": True, "risk_bias_complete": True,
            "synthesis_approved": True,
        }
        report = build_prisma_report(state, [{"agent": "a", "tool": "t", "model_version": "m",
                                              "prompt_version": "p", "timestamp": "t"}])
        self.assertTrue(any("report-to-study grouping" in f for f in report["missing_fields"]))

    def test_a_drifted_stored_counter_is_reported(self):
        state = self._state()
        state["prisma"]["title_abstract_excluded"] = 7  # as a hand-maintained counter might drift
        errors = reconcile_prisma(state)
        self.assertTrue(any("title abstract excluded" in error for error in errors), errors)

    def test_agreeing_stored_counters_reconcile(self):
        state = self._state()
        state["prisma"].update({"records_screened": 3, "title_abstract_excluded": 2,
                                "records_requiring_full_text": 1, "reports_assessed": 1,
                                "studies_included": 1, "reports_excluded": 0})
        self.assertEqual(reconcile_prisma(state), [])

    def test_arithmetic_is_checked_even_when_a_counter_is_absent(self):
        # The old check skipped whenever a counter was missing, which is exactly
        # when the accounting is most likely to be wrong.
        state = {"prisma": {"records_identified": 9, "unique_records": 4, "duplicate_occurrences": 1},
                 "screening": {}, "fulltext_eligibility": {}}
        self.assertIn("identified records do not equal unique records plus duplicates",
                      reconcile_prisma(state))


class ServiceEdgeTests(unittest.TestCase):
    """The HTTP surface and the queue's view of where the review is."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store, cls.root = build_review(Path(cls.tmp.name))
        cls.review_id = "demo-readmission-review"
        orchestrator = build_default_orchestrator(cls.review_id, cls.store)
        cls.service = HumanReviewService(cls.store, cls.review_id, "tester", orchestrator,
                                         adapters={"pubmed": OfflineAdapter(RECORDS)})
        cls.server = create_server(cls.service, port=0)
        cls.port = cls.server.server_address[1]
        cls.token = cls.server.auth_token
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def _post(self, path: str, payload: dict, headers: dict | None = None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", method="POST", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}",
                     **(headers or {})})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read())
        except HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_cross_origin_post_is_refused(self):
        status, body = self._post("/api/config", {"research_question": "x"},
                                  {"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        self.assertIn("cross-origin", body["error"])

    def test_cross_site_fetch_metadata_is_refused(self):
        status, _ = self._post("/api/config", {"research_question": "x"},
                               {"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(status, 403)

    def test_form_style_post_is_refused(self):
        """A cross-site HTML form can send this body with no preflight."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/decisions", method="POST",
            data=json.dumps({"record_id": "x", "decision": "exclude"}).encode(),
            headers={"Content-Type": "text/plain;charset=UTF-8",
                     "Authorization": f"Bearer {self.token}"})
        with self.assertRaises(HTTPError) as caught:
            urllib.request.urlopen(request)
        self.assertEqual(caught.exception.code, 415)

    def test_same_origin_post_is_accepted(self):
        status, _ = self._post("/api/config", {"research_question": "Still a question?",
                                               "search_sources": ["pubmed"]},
                               {"Origin": f"http://127.0.0.1:{self.port}", "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(status, 200)

    def test_same_site_with_this_workspaces_origin_is_accepted(self):
        """Sec-Fetch-Site is coarser than Origin, and Origin wins when it agrees.

        A browser reaching this workspace on loopback can report `same-site` --
        the site of an IP address ignores the port -- while sending an Origin
        that is exactly this server. Refusing that made the workspace reject
        the reviewer's own decisions with nothing in the log to say why.
        """
        status, _ = self._post("/api/config", {"research_question": "Same site, same server?",
                                               "search_sources": ["pubmed"]},
                               {"Origin": f"http://127.0.0.1:{self.port}", "Sec-Fetch-Site": "same-site"})
        self.assertEqual(status, 200)

    def test_same_site_from_another_port_is_still_refused(self):
        """The Origin is what decides, and a different port is a different origin."""
        status, body = self._post("/api/config", {"research_question": "x"},
                                  {"Origin": f"http://127.0.0.1:{self.port + 1}",
                                   "Sec-Fetch-Site": "same-site"})
        self.assertEqual(status, 403)
        self.assertIn("Origin header", body["error"])

    def test_same_site_with_no_origin_is_refused(self):
        """With no Origin to judge, the coarse header is all there is."""
        status, body = self._post("/api/config", {"research_question": "x"},
                                  {"Sec-Fetch-Site": "same-site"})
        self.assertEqual(status, 403)
        self.assertIn("Sec-Fetch-Site", body["error"])

    def test_same_origin_matcher(self):
        self.assertTrue(_same_origin("http://127.0.0.1:8080", "127.0.0.1:8080", "127.0.0.1", 8080))
        self.assertTrue(_same_origin("http://localhost:8080", "localhost:8080", "127.0.0.1", 8080))
        self.assertFalse(_same_origin("http://127.0.0.1:9999", "127.0.0.1:8080", "127.0.0.1", 8080))

    def test_the_extraction_schema_can_be_set_after_the_criteria_are_approved(self):
        """The criteria gate approves who is included, not what is collected.

        A review that reaches extraction with an empty schema extracts nothing
        from every report and synthesises over no dimensions. Freezing the
        schema with the criteria left no way to fix that but editing the state
        document by hand.
        """
        status, saved = self._post("/api/config", {"extraction_schema": ["population", "outcome"]},
                                   {"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(status, 200, saved)
        self.assertEqual(saved["extraction_schema"], {"fields": ["population", "outcome"]})

    def test_the_synthesis_strategy_can_be_set_after_the_criteria_are_approved(self):
        """How studies are combined is not what the criteria gate approved."""
        status, saved = self._post("/api/config", {"synthesis_strategy": {"pooled_field": "metric_value"}},
                                   {"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(status, 200, saved)
        self.assertEqual(saved["synthesis_strategy"], {"pooled_field": "metric_value"})

    def test_the_risk_of_bias_policy_can_be_set_in_the_protocol(self):
        """The instrument belongs with the criteria, not at a checkpoint."""
        status, saved = self._post("/api/config", {"risk_of_bias_policy": {
            "frameworks": ["ai_prediction", "observational"],
            "default": "ai_prediction", "human_adjudication": False}},
            {"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(status, 200, saved)
        self.assertEqual(saved["risk_of_bias_policy"]["frameworks"], ["ai_prediction", "observational"])
        self.assertEqual(saved["risk_of_bias_policy"]["default"], "ai_prediction")
        self.assertIs(saved["risk_of_bias_policy"]["human_adjudication"], False)

    def test_a_risk_of_bias_policy_that_contradicts_itself_is_refused(self):
        for bad in ({"frameworks": ["not_a_tool"]},
                    {"frameworks": ["observational"], "default": "ai_prediction"},
                    {"frameworks": ["observational"], "human_adjudication": "sometimes"},
                    "not an object"):
            with self.subTest(policy=bad):
                status, _ = self._post("/api/config", {"risk_of_bias_policy": bad},
                                       {"Origin": f"http://127.0.0.1:{self.port}"})
                self.assertEqual(status, 400)

    def test_a_malformed_synthesis_strategy_is_refused(self):
        for bad in ("not an object", {"pooled_field": ""}, {"allow_meta_analysis": "yes"}):
            with self.subTest(strategy=bad):
                status, _ = self._post("/api/config", {"synthesis_strategy": bad},
                                       {"Origin": f"http://127.0.0.1:{self.port}"})
                self.assertEqual(status, 400)

    def test_a_malformed_extraction_schema_is_refused(self):
        for bad in ([""], ["a", "a"], "not a list"):
            with self.subTest(schema=bad):
                status, _ = self._post("/api/config", {"extraction_schema": bad},
                                       {"Origin": f"http://127.0.0.1:{self.port}"})
                self.assertEqual(status, 400)

    def test_same_origin_behind_a_port_forward(self):
        """The browser's address is the Host header, not the socket we bound.

        Reaching the workspace through a forward on 8081 while it listens on
        8080 is same-origin as far as the browser is concerned, and refusing it
        turned away the reviewer's own decisions.
        """
        self.assertTrue(_same_origin("http://127.0.0.1:8081", "127.0.0.1:8081", "127.0.0.1", 8080))
        self.assertTrue(_same_origin("http://localhost:3000", "localhost:3000", "127.0.0.1", 8080))

    def test_another_local_app_is_still_not_this_workspace(self):
        """A page served by something else on this machine is still refused."""
        self.assertFalse(_same_origin("http://127.0.0.1:9999", "127.0.0.1:8081", "127.0.0.1", 8080))
        self.assertFalse(_same_origin("https://evil.example", "127.0.0.1:8081", "127.0.0.1", 8080))

    def test_a_request_with_no_host_port_falls_back_to_the_bound_port(self):
        self.assertTrue(_same_origin("http://127.0.0.1:8080", "127.0.0.1", "127.0.0.1", 8080))
        self.assertFalse(_same_origin("http://127.0.0.1:8081", "127.0.0.1", "127.0.0.1", 8080))
        self.assertFalse(_same_origin("https://evil.example", "127.0.0.1:8080", "127.0.0.1", 8080))
        self.assertFalse(_same_origin("null", "127.0.0.1:8080", "127.0.0.1", 8080))

    def test_queue_reports_the_phase_and_the_active_stage(self):
        queue = self.service.queue()
        self.assertIn(queue["phase"], {"screening", "eligibility"})
        self.assertEqual(queue["phase_label"],
                         "Full-text eligibility" if queue["phase"] == "eligibility" else "Title / abstract screening")
        self.assertIn("active_stage", queue)
        self.assertTrue(queue["active_stage_label"])

    def test_prisma_endpoint_reports_every_count(self):
        payload = self.service.prisma()
        self.assertEqual(set(payload["counts"]), set(PRISMA_COUNT_KEYS))
        self.assertFalse([key for key, value in payload["counts"].items() if value is None])

    def test_state_is_exactly_what_the_ledger_replays(self):
        """The materialized state must be rebuildable from the append-only ledger."""
        events = self.store.events(self.review_id)
        state = self.store.get_state(self.review_id)
        self.assertEqual(ledger_reconstruction_audit(events, state), [])
        self.assertEqual(self.store.reconstruct_state(self.review_id), state)

    def test_a_state_value_written_without_an_event_is_detected(self):
        events = self.store.events(self.review_id)
        tampered = dict(self.store.get_state(self.review_id))
        tampered["studies_included_note"] = "written outside the ledger"
        self.assertTrue(ledger_reconstruction_audit(events, tampered))

    def test_mutation_during_a_run_fails_fast_instead_of_hanging(self):
        service = HumanReviewService(self.store, self.review_id, "tester", orchestrator=None)
        service._run_thread = threading.Thread(target=lambda: time.sleep(5), daemon=True)
        service._run_thread.start()
        self.addCleanup(service._run_thread.join)
        started = time.monotonic()
        with self.assertRaises(RuntimeError) as caught:
            service.update_configuration({"research_question": "x", "search_sources": ["pubmed"]})
        self.assertIn("agent is currently running", str(caught.exception))
        self.assertLess(time.monotonic() - started, 2.0)


class ProtocolReachesTheAgentsTests(unittest.TestCase):
    """An edit the reviewer saves must be the protocol the agents then use."""

    def _service(self, with_factory: bool):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store, _ = build_review(Path(tmp.name))
        rid = "demo-readmission-review"
        from kherad.application.composition import build_default_orchestrator
        return HumanReviewService(
            store, rid, "tester", build_default_orchestrator(rid, store),
            orchestrator_factory=(lambda: build_default_orchestrator(rid, store)) if with_factory else None)

    @staticmethod
    def _agent_criteria(service):
        return service.orchestrator.planner.delegates["fulltext"].criteria

    _EDIT = {"research_question": "Does the edit reach the agents?",
             "inclusion_criteria": ["A criterion the agents have never seen"],
             "exclusion_criteria": ["Something else"], "search_sources": ["pubmed"]}

    def test_a_saved_protocol_edit_reaches_the_running_agents(self):
        service = self._service(with_factory=True)
        self.assertNotIn("A criterion the agents have never seen", self._agent_criteria(service))
        saved = service.update_configuration(dict(self._EDIT))
        self.assertFalse(saved["restart_required"])
        self.assertEqual(self._agent_criteria(service), ["A criterion the agents have never seen"])
        self.assertEqual(service.configuration()["inclusion_criteria"],
                         ["A criterion the agents have never seen"])

    def test_without_a_factory_the_reviewer_is_told_a_restart_is_needed(self):
        # Saying only "saved" would be a half-truth: the state and the API show
        # the edit while the agents still hold the protocol they were built from.
        service = self._service(with_factory=False)
        saved = service.update_configuration(dict(self._EDIT))
        self.assertTrue(saved["restart_required"])
        self.assertNotIn("A criterion the agents have never seen", self._agent_criteria(service))

    def test_the_open_checkpoint_survives_the_rebuild(self):
        service = self._service(with_factory=True)
        service.run()
        gate = service.orchestrator.pending_human
        self.assertIsNotNone(gate)
        service.update_configuration(dict(self._EDIT))
        self.assertIsNotNone(service.orchestrator.pending_human)
        self.assertEqual(service.orchestrator.pending_human.name, gate.name)


class AuthenticationTests(unittest.TestCase):
    """Nothing is readable or writable without the workspace access token."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        store, _ = build_review(Path(cls.tmp.name))
        service = HumanReviewService(store, "demo-readmission-review", "tester")
        cls.server = create_server(service, port=0)
        cls.port = cls.server.server_address[1]
        cls.token = cls.server.auth_token
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def _get(self, path: str, headers: dict | None = None, redirect: bool = True):
        opener = urllib.request.build_opener(*([] if redirect else [_NoRedirect()]))
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=headers or {})
        try:
            with opener.open(request) as response:
                return response.status, response.read(), response.headers
        except HTTPError as exc:
            return exc.code, exc.read(), exc.headers

    def test_the_token_is_long_and_freshly_generated(self):
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        store.create("x", 1, {"status": "running"})
        other = create_server(HumanReviewService(store, "x", "reviewer"), port=0)
        self.addCleanup(other.server_close)
        self.assertGreaterEqual(len(self.token), 32)
        # Restarting a workspace signs out every browser that held the old token.
        self.assertNotEqual(self.token, other.auth_token)

    def test_api_without_a_token_is_unauthorized(self):
        status, body, _ = self._get("/api/overview")
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(body)["error"], "authentication required")

    def test_the_page_and_its_assets_are_gated_too(self):
        for path in ("/", "/static/app.js", "/static/styles.css", "/static/kherad.gif"):
            status, body, _ = self._get(path)
            self.assertEqual(status, 401, path)
        self.assertIn(b"access token", body)

    def test_a_wrong_token_is_rejected(self):
        status, _, _ = self._get("/api/overview", {"Authorization": "Bearer not-the-token"})
        self.assertEqual(status, 401)
        status, _, _ = self._get(f"/api/overview?t={self.token[:-1]}x")
        self.assertEqual(status, 401)

    def test_a_bearer_token_authenticates_a_script(self):
        status, body, _ = self._get("/api/overview", {"Authorization": f"Bearer {self.token}"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["review_id"], "demo-readmission-review")

    def test_the_launch_url_mints_a_session_and_drops_the_token(self):
        status, _, headers = self._get(f"/?t={self.token}", redirect=False)
        self.assertEqual(status, 302)
        # Redirecting to a bare "/" is what keeps the token out of the address
        # bar, the browser history and any Referer the page later sends.
        self.assertEqual(headers["Location"], "/")
        cookie = headers["Set-Cookie"]
        self.assertIn(SESSION_COOKIE, cookie)
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        session = cookie.split("=", 1)[1].split(";")[0]
        status, _, _ = self._get("/api/overview", {"Cookie": f"{SESSION_COOKIE}={session}"})
        self.assertEqual(status, 200)

    def test_a_forged_session_cookie_is_rejected(self):
        status, _, _ = self._get("/api/overview", {"Cookie": f"{SESSION_COOKIE}=forged"})
        self.assertEqual(status, 401)

    def test_responses_do_not_leak_through_referer_or_sniffing(self):
        _, _, headers = self._get("/api/overview", {"Authorization": f"Bearer {self.token}"})
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["Cache-Control"], "no-store")

    def test_workspace_url_carries_the_token(self):
        self.assertIn(f"?t={self.token}", workspace_url(self.server))


class DashboardNotFoundTests(unittest.TestCase):
    """On the multi-review dashboard, an unknown path is a 404, not a dropped connection."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = create_server(ReviewRegistry(data_dir=Path(cls.tmp.name), reviewer="tester"), port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def _get(self, path: str):
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
                                         headers={"Authorization": f"Bearer {self.server.auth_token}"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read()
        except HTTPError as exc:
            return exc.code, exc.read()

    def test_an_unknown_non_api_path_is_not_found(self):
        # The asset lives at /static/js/...; the bare path used to reach the
        # route table with no review and crash the handler.
        status, body = self._get("/js/components/x.js")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "not found"})

    def test_the_logo_is_served_and_only_by_its_exact_name(self):
        status, body = self._get("/static/kherad.gif")
        self.assertEqual(status, 200)
        self.assertTrue(body.startswith(b"GIF8"))
        self.assertEqual(self._get("/static/../kherad.gif")[0], 404)

    def test_an_api_path_still_asks_for_a_review(self):
        status, body = self._get("/api/overview")
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body), {"error": "open a review first"})


class SessionStoreTests(unittest.TestCase):
    def test_sessions_expire_when_idle(self):
        sessions = SessionStore("t" * 32, idle_seconds=0)
        session = sessions.open()
        time.sleep(0.01)
        self.assertFalse(sessions.touch(session))

    def test_touch_extends_a_live_session(self):
        sessions = SessionStore("t" * 32, idle_seconds=60)
        session = sessions.open()
        self.assertTrue(sessions.touch(session))
        self.assertTrue(sessions.touch(session))
        sessions.close(session)
        self.assertFalse(sessions.touch(session))

    def test_token_comparison_does_not_short_circuit(self):
        sessions = SessionStore("abcdef123456")
        self.assertTrue(sessions.matches_token("abcdef123456"))
        self.assertFalse(sessions.matches_token("abcdef123455"))
        self.assertFalse(sessions.matches_token("abcdef"))
        self.assertFalse(sessions.matches_token(None))
        self.assertFalse(sessions.matches_token("abcdef12345\u00e9"), "refused, not raised")

    def test_a_workspace_cannot_be_served_without_a_token(self):
        with self.assertRaises(ValueError):
            SessionStore("")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class ActivePhaseTests(unittest.TestCase):
    def _service(self, state: dict) -> HumanReviewService:
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        store.create("r", 1, state)
        return HumanReviewService(store, "r", "tester")

    def test_open_evidence_checkpoint_names_the_phase(self):
        service = self._service({
            "human_review_queue": [{"gate": "evidence_human_review", "status": "open",
                                    "input": {"target": "fulltext_eligibility"}}],
            "screening": {"a": {"human_final_decision": {"decision": "include"}}},
        })
        self.assertEqual(service.queue()["phase"], "eligibility")

    def test_phase_with_undecided_records_wins_over_the_finished_one(self):
        service = self._service({
            "screening_complete": True,
            "screening": {"a": {"human_final_decision": None}},
            "fulltext_eligibility": {"b": {"human_final_decision": {"decision": "include"}}},
        })
        self.assertEqual(service.queue()["phase"], "screening")

    def test_finished_phases_report_the_stage_the_review_reached(self):
        service = self._service({
            "status": "awaiting_human_risk_bias", "pending_gate": "risk_bias_human_review",
            "screening_complete": True, "fulltext_complete": True,
            "criteria_approved": True, "search_sufficient": True, "deduplicated": True,
            "screening": {"a": {"human_final_decision": {"decision": "include"}}},
            "fulltext_eligibility": {"a": {"human_final_decision": {"decision": "include"}}},
            "extraction": {"a": {"fields": []}},
            "risk_of_bias": {"a": {"framework": "ai_prediction", "items": []}},
            "human_review_queue": [{"gate": "risk_bias_human_review", "status": "open",
                                    "input": {"target_id": "a"}}],
        })
        queue = service.queue()
        self.assertEqual(queue["counts"]["pending"], 0)
        self.assertEqual(queue["active_stage"], "risk_of_bias")
        self.assertEqual(queue["active_stage_label"], "Risk of bias")


if __name__ == "__main__":
    unittest.main()


class TransportSecurityTests(unittest.TestCase):
    """The access token is the only credential, so it must not cross a network in clear."""

    def _service(self):
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        store.create("t", 1, {"status": "running", "screening": {}})
        return HumanReviewService(store, "t", "reviewer")

    def test_a_routable_bind_without_tls_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            create_server(self._service(), host="0.0.0.0", port=0)
        self.assertIn("without TLS", str(caught.exception))

    def test_loopback_without_tls_is_fine(self):
        server = create_server(self._service(), host="127.0.0.1", port=0)
        self.addCleanup(server.server_close)
        self.assertEqual(server.scheme, "http")

    def test_half_a_tls_configuration_is_refused(self):
        with self.assertRaises(ValueError):
            create_server(self._service(), host="127.0.0.1", port=0, certfile="cert.pem")

    def test_the_escape_hatch_has_to_be_asked_for(self):
        server = create_server(self._service(), host="0.0.0.0", port=0, allow_insecure_remote=True)
        self.addCleanup(server.server_close)
        self.assertEqual(server.scheme, "http")

    def test_the_launch_url_follows_the_transport(self):
        server = create_server(self._service(), host="127.0.0.1", port=0)
        self.addCleanup(server.server_close)
        self.assertTrue(workspace_url(server).startswith("http://"))
