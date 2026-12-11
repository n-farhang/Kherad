"""The review service and its HTTP edge: a decision recorded, a gate resolved, a refusal explained."""
import unittest

from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.application import HumanReviewService, validate_screening_decision
from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import Action
from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.http import create_server


class GateAgent:
    name = "screening_agent"

    def choose_action(self, state):
        return Action("evidence_human_review", requires_human=True, input={
            "target": "screening", "target_id": "r1",
            "automated_decision": {"record_key": "r1", "agent_decision_a": {"decision": "include"}},
        })


class MetadataAdapter:
    name = "mockdb"

    def search(self, query, *, page=1, page_size=100):
        return SearchPage([
            BibliographicRecord(title="Metadata paper", source=self.name,
                                publication_date="2025-01-01", abstract="Abstract")
        ], 1, page, page_size, None)


class HumanReviewTests(unittest.TestCase):
    def test_taxonomy_requires_reason_for_exclusion(self):
        with self.assertRaises(ValueError):
            validate_screening_decision("exclude", None)
        validate_screening_decision("exclude", "wrong_population")
        validate_screening_decision("include", None)
        # Full text is the final decision: there is no "uncertain" to record there.
        with self.assertRaisesRegex(ValueError, "final decision"):
            validate_screening_decision("uncertain", None, phase="eligibility")
        validate_screening_decision("not_retrieved", None, phase="eligibility")

    def test_submit_persists_human_final_decision(self):
        store = ReviewStateStore(":memory:")
        store.create("ui", 1, {
            "status": "running", "records": {"r1": {"title": "Paper"}},
            "screening": {"r1": {"human_final_decision": None}},
            "criteria": {"inclusion": ["people"], "exclusion": ["animals"]},
        })
        runner = Orchestrator("ui", store, GateAgent(), {})
        runner.run()
        service = HumanReviewService(store, "ui", "reviewer", runner)
        state = service.submit("r1", "exclude", "wrong_population", "Not eligible")
        self.assertEqual(state["screening"]["r1"]["human_final_decision"]["decision"], "exclude")
        self.assertEqual(state["screening"]["r1"]["human_final_decision"]["standardized_reason"], "wrong_population")

    def test_service_rejects_mismatched_paper_submission(self):
        store = ReviewStateStore(":memory:")
        store.create("ui", 1, {"status": "running", "screening": {
            "r1": {"human_final_decision": None}, "r2": {"human_final_decision": None}
        }})
        runner = Orchestrator("ui", store, GateAgent(), {})
        runner.run()
        service = HumanReviewService(store, "ui", "reviewer", runner)
        with self.assertRaises(RuntimeError):
            service.submit("r2", "include")

    def test_queue_endpoint_is_available(self):
        store = ReviewStateStore(":memory:")
        store.create("ui", 1, {"status": "running", "screening": {}})
        server = create_server(HumanReviewService(store, "ui", "reviewer"), port=0)
        self.assertIsNotNone(server)
        server.server_close()

    def test_status_endpoint_is_available(self):
        store = ReviewStateStore(":memory:")
        store.create("status", 1, {"status": "running", "screening": {}})
        server = create_server(HumanReviewService(store, "status", "reviewer"), port=0)
        import json
        import urllib.request
        try:
            server.server_activate()
            import threading
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}/api/status",
                headers={"Authorization": f"Bearer {server.auth_token}"})
            body = urllib.request.urlopen(request).read()
            self.assertEqual(json.loads(body)["status"], "running")
        finally:
            server.shutdown()
            server.server_close()

    def test_a_refused_request_is_logged_with_its_reason_and_without_the_token(self):
        """"The action did nothing" is otherwise untraceable: the reason reached only the page."""
        import json
        import threading
        import urllib.error
        import urllib.request
        store = ReviewStateStore(":memory:")
        store.create("refused", 1, {"status": "running", "screening": {}})
        server = create_server(HumanReviewService(store, "refused", "reviewer"), port=0)
        try:
            server.server_activate()
            threading.Thread(target=server.serve_forever, daemon=True).start()
            port = server.server_address[1]
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/decisions?t={server.auth_token}",
                data=json.dumps({"record_id": "r1", "decision": "maybe"}).encode(), method="POST",
                headers={"Authorization": f"Bearer {server.auth_token}", "content-type": "application/json",
                         "Origin": f"http://127.0.0.1:{port}"})
            with self.assertLogs("kherad.interfaces.http.server", level="WARNING") as logged, \
                    self.assertRaises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(request)
            self.assertEqual(refused.exception.code, 400)
            line = "\n".join(logged.output)
            self.assertIn("refused POST /api/decisions", line)
            self.assertIn("decision must be", line)
            self.assertNotIn(server.auth_token, line)
        finally:
            server.shutdown()
            server.server_close()

    def test_run_requires_configured_orchestrator(self):
        store = ReviewStateStore(":memory:")
        store.create("run", 1, {"status": "running", "screening": {}})
        with self.assertRaises(RuntimeError):
            HumanReviewService(store, "run", "reviewer").run()

    def test_eligibility_queue_uses_same_service(self):
        store = ReviewStateStore(":memory:")
        store.create("elig", 1, {
            "status": "running", "records": {"r1": {"title": "Paper"}},
            "fulltext_eligibility": {"r1": {"human_final_decision": None}},
        })
        service = HumanReviewService(store, "elig", "reviewer", phase="eligibility")
        self.assertEqual(service.queue()["phase"], "eligibility")
        self.assertEqual(service.queue()["items"][0]["record_id"], "r1")

    def test_configuration_and_metadata_search_are_persisted(self):
        store = ReviewStateStore(":memory:")
        store.create("search-ui", 1, {"status": "running", "review_config": {},
                                      "criteria_approved": False, "records": {}})
        service = HumanReviewService(store, "search-ui", "reviewer",
                                     adapters={"mockdb": MetadataAdapter()})
        service.update_configuration({
            "research_question": "What works?",
            "inclusion_criteria": ["Adults"],
            "exclusion_criteria": ["Animals"],
            "search_sources": ["mockdb"],
        })
        result = service.search_metadata({
            "query": "adult prediction", "sources": ["mockdb"],
            "date_from": "2024-01-01", "date_to": "2025-12-31",
        })
        self.assertEqual(result["new_records"], 1)
        state = store.get_state("search-ui")
        self.assertEqual(len(state["records"]), 1)
        self.assertEqual(state["search_dates"]["from"], "2024-01-01")
        self.assertEqual(store.events("search-ui")[-1]["action"], "metadata_search")


if __name__ == "__main__":
    unittest.main()
