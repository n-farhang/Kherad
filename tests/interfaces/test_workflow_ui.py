"""UI/backend consistency: everything the workspace renders is derived from persisted state."""
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review, drive
from kherad.application import HumanReviewService
from kherad.application.composition import build_default_orchestrator
from kherad.domain.audits import provenance_audit, state_transition_audit, validate_completion
from kherad.domain.derivations import derive_workflow, pending_actions
from kherad.domain.derivations.stages import STAGES
from kherad.interfaces.http import create_server


def _http(port, path, payload=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST" if payload is not None else "GET",
                                     data=json.dumps(payload).encode() if payload is not None else None,
                                     headers=headers)
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())


class WorkflowDerivationTests(unittest.TestCase):
    def test_fresh_review_is_pending_everywhere(self):
        workflow = derive_workflow({"status": "running", "review_config": {"research_question": "q"}}, [])
        self.assertEqual([stage["key"] for stage in workflow["stages"]], [key for key, _ in STAGES])
        self.assertTrue(all(stage["status"] == "pending" for stage in workflow["stages"]))
        self.assertEqual(workflow["pending_actions"], [])

    def test_open_gate_marks_stage_awaiting_human(self):
        state = {"status": "awaiting_human_screening", "pending_gate": "evidence_human_review",
                 "records": {"r1": {"title": "Paper"}}, "screening": {"r1": {"human_final_decision": None, "automated_consensus": {"recommendation": "include", "agreement": "3/3 agreement"}}},
                 "human_review_queue": [{"gate": "evidence_human_review", "gate_id": "g", "status": "open",
                                         "input": {"target": "screening", "target_id": "r1"}}]}
        workflow = derive_workflow(state, [])
        stages = {stage["key"]: stage for stage in workflow["stages"]}
        self.assertEqual(stages["screening"]["status"], "awaiting_human")
        self.assertEqual(pending_actions(state)[0]["record_title"], "Paper")
        self.assertEqual(workflow["counts"]["awaiting_human"], 1)

    def test_blocked_and_warning_states_are_visible(self):
        events = [{"event_id": "1", "action": "tool_failed", "tool": "scholarly_search", "agent": "p", "uncertainty": "pubmed down",
                   "input_json": json.dumps({"action_name": "search"}), "output_json": json.dumps({"state_update": {"status": "blocked"}})}]
        workflow = derive_workflow({"status": "blocked", "last_error": "pubmed down", "criteria_approved": True, "searched_sources": ["pubmed"]}, events)
        search = next(s for s in workflow["stages"] if s["key"] == "search")
        self.assertEqual(search["status"], "blocked")
        self.assertIn("pubmed down", search["warnings"])
        threshold = derive_workflow({"status": "running", "search_sufficient": True, "search_sufficiency_basis": "record_count_threshold"}, [])
        self.assertEqual(threshold["stages"][1]["status"], "completed_with_warnings")


class EndToEndWorkspaceTests(unittest.TestCase):
    """Drive the real persisted workflow and read it back through the HTTP API."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store, cls.root = build_review(Path(cls.tmp.name))
        cls.review_id = "demo-readmission-review"
        orchestrator = build_default_orchestrator(cls.review_id, cls.store)
        cls.service = HumanReviewService(cls.store, cls.review_id, "tester", orchestrator, adapters={"pubmed": OfflineAdapter(RECORDS)})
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

    def test_01_ui_assets_and_overview_before_any_action(self):
        status, overview = _http(self.port, "/api/overview", token=self.token)
        self.assertEqual(status, 200)
        self.assertEqual(overview["status"], "running")
        self.assertTrue(overview["capabilities"]["orchestrator"])
        self.assertIn("heuristic", overview["capabilities"]["model_version"])
        page = urllib.request.Request(f"http://127.0.0.1:{self.port}/",
                                      headers={"Authorization": f"Bearer {self.token}"})
        html = urllib.request.urlopen(page).read().decode()
        self.assertIn("/static/js/main.js", html)
        asset = urllib.request.Request(f"http://127.0.0.1:{self.port}/static/js/main.js",
                                       headers={"Authorization": f"Bearer {self.token}"})
        self.assertEqual(urllib.request.urlopen(asset).status, 200)

    def test_02_full_workflow_through_service_and_api(self):
        drive(self.service, None, lambda *_: None)
        status, overview = _http(self.port, "/api/overview", token=self.token)
        self.assertEqual(overview["status"], "completed")
        stages = {s["key"]: s for s in overview["stages"]}
        self.assertEqual(stages["completion"]["status"], "completed")
        self.assertEqual(stages["screening"]["metrics"]["human_decided"], 4)
        self.assertEqual(stages["screening"]["metrics"]["included"], 2)
        # duplicates: 5 occurrences, 4 unique records
        self.assertEqual(overview["counts"]["records_identified"], 5)
        self.assertEqual(overview["counts"]["unique_records"], 4)
        self.assertEqual(overview["counts"]["duplicates_removed"], 1)
        _, prisma = _http(self.port, "/api/prisma", token=self.token)
        self.assertEqual(prisma["reconciliation_errors"], [])
        self.assertEqual(prisma["counts"]["records_screened"], 4)
        self.assertEqual(prisma["counts"]["studies_included"], 2)
        self.assertTrue(prisma["report_approved"])
        self.assertTrue(prisma["report"]["automation"])
        self.assertEqual(prisma["title_abstract_exclusion_reasons"], {"wrong_population": 1, "wrong_publication_type": 1})
        state = self.store.get_state(self.review_id)
        events = self.store.events(self.review_id)
        self.assertEqual(validate_completion(state).complete, True)
        self.assertEqual(provenance_audit(events, state), [])
        self.assertEqual(state_transition_audit(events), [])
        self.assertEqual(self.store.reconstruct_state(self.review_id), state)

    def test_03_provenance_chain_is_complete_for_an_included_record(self):
        status, detail = _http(self.port, "/api/records/10.1000%2Fdemo.1", token=self.token)
        self.assertEqual(status, 200)
        self.assertEqual(detail["screening"]["human_final_decision"]["decision"], "include")
        self.assertEqual(detail["eligibility"]["human_final_decision"]["decision"], "include")
        self.assertTrue(detail["retrieval"]["available"])
        self.assertTrue(detail["retrieval"]["artifact_hash"])
        self.assertEqual(detail["extraction"]["document_hash"], detail["eligibility"]["document_hash"])
        # the same DOI was returned by two sources: both occurrences are kept for provenance
        self.assertEqual({o["source"] for o in detail["occurrences"]}, {"pubmed", "openalex"})
        self.assertTrue(all(o["query"] for o in detail["occurrences"]))
        self.assertTrue(detail["risk_of_bias"]["final_adjudication"]["reviewer"])
        kinds = {e["kind"] for e in detail["events"]}
        self.assertIn("human", kinds)
        self.assertIn("agent", kinds)
        _, records = _http(self.port, "/api/records?decision=exclude", token=self.token)
        self.assertEqual(len(records["records"]), 2)

    def test_04_completed_review_rejects_further_actions_safely(self):
        status, body = _http(self.port, "/api/decisions", {"record_id": "10.1000/demo.1", "decision": "include"}, token=self.token)
        self.assertEqual(status, 400)
        status, body = _http(self.port, "/api/gate", {"approved": True}, token=self.token)
        self.assertEqual(status, 400)
        status, body = _http(self.port, "/api/run", {}, token=self.token)
        self.assertEqual(status, 400)
        status, body = _http(self.port, "/api/events?kind=human", token=self.token)
        self.assertTrue(all(e["kind"] == "human" for e in body["events"]))
        status, body = _http(self.port, "/api/records/nope", token=self.token)
        self.assertEqual(status, 404)


class HumanAuthorityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store, self.root = build_review(Path(self.tmp.name))
        self.review_id = "demo-readmission-review"
        self.service = HumanReviewService(self.store, self.review_id, "tester", build_default_orchestrator(self.review_id, self.store),
                                          adapters={"pubmed": OfflineAdapter(RECORDS)})

    def tearDown(self):
        self.tmp.cleanup()

    def test_gate_rejection_blocks_and_resume_requires_note(self):
        drive(self.service, "criteria", lambda *_: None)
        with self.assertRaises(ValueError):
            self.service.resolve_gate(False, "")
        self.service.resolve_gate(False, "criteria are too broad")
        self.assertEqual(self.service.overview()["status"], "blocked")
        with self.assertRaises(ValueError):
            self.service.resume("")
        self.service.resume("criteria narrowed in setup")
        self.service.run()
        self.assertEqual(self.store.get_state(self.review_id)["pending_gate"], "approve_criteria")

    def test_resume_starts_the_run_it_unblocks(self):
        """Resuming used to clear the block and nothing else: "running", with no agent running."""
        drive(self.service, "criteria", lambda *_: None)
        self.service.resolve_gate(False, "criteria are too broad")
        self.assertEqual(self.service.overview()["status"], "blocked")
        events = len(self.store.events(self.review_id))
        result = self.service.resume("criteria narrowed in setup", start_run=True)
        self.assertEqual(result["run"], {"started": True})
        self.service._run_thread.join(timeout=60)
        state = self.store.get_state(self.review_id)
        # The run the Run button starts: on through the checkpoints the policy
        # leaves to the agents, to the next one that is a person's.
        self.assertTrue(str(state["status"]).startswith("awaiting_human"), state["status"])
        self.assertIsNotNone(state["pending_gate"])
        self.assertGreater(len(self.store.events(self.review_id)), events + 1, "the agents ran without a second click")

    def test_resume_says_why_the_agents_did_not_start(self):
        drive(self.service, "criteria", lambda *_: None)
        self.service.resolve_gate(False, "criteria are too broad")
        with mock.patch.object(type(self.service), "start_run",
                               side_effect=RuntimeError("Screening is paused; resume, re-run or reset it first")):
            result = self.service.resume("criteria narrowed in setup", start_run=True)
        self.assertEqual(result["status"], "running", "the resume itself stands")
        self.assertEqual(result["run"]["started"], False)
        self.assertIn("paused", result["run"]["reason"])

    def test_ai_recommendation_never_advances_without_human(self):
        drive(self.service, "screening", lambda *_: None)
        queue = self.service.queue()
        current = next(a for a in queue["actions"] if a["kind"] == "evidence_decision")
        review = self.store.get_state(self.review_id)["screening"][current["target_id"]]
        self.assertIsNone(review["human_final_decision"])
        self.assertIn(review["automated_consensus"]["recommendation"], {"include", "exclude", "uncertain", "no consensus"})
        events_before = len(self.store.events(self.review_id))
        self.service.run()  # a no-op while a human gate is open: no new events, same gate
        self.assertEqual(len(self.store.events(self.review_id)), events_before)
        with self.assertRaises(RuntimeError):  # and the background runner refuses to start
            self.service.start_run()
        # a decision on the wrong record is rejected
        other = next(k for k in self.store.get_state(self.review_id)["records"] if k != current["target_id"])
        with self.assertRaises((RuntimeError, KeyError)):
            self.service.submit(other, "include")
        # exclusion needs a standard reason
        with self.assertRaises(ValueError):
            self.service.submit(current["target_id"], "exclude", None)
        state = self.service.submit(current["target_id"], "exclude", "wrong_population", "not human")
        self.assertEqual(state["screening"][current["target_id"]]["human_final_decision"]["standardized_reason"], "wrong_population")
        self.assertEqual(state["prisma"]["title_abstract_excluded"], 1)

    def test_revision_keeps_history_and_recounts_prisma(self):
        drive(self.service, "eligibility", lambda *_: None)
        state = self.store.get_state(self.review_id)
        excluded = next(k for k, v in state["screening"].items() if v["human_final_decision"]["decision"] == "exclude")
        with self.assertRaises(ValueError):
            self.service.revise(excluded, "screening", "include", None, "")
        state = self.service.revise(excluded, "screening", "include", None, "re-read abstract: adults included")
        review = state["screening"][excluded]
        self.assertEqual(review["human_final_decision"]["decision"], "include")
        self.assertEqual(review["decision_history"][0]["decision"], "exclude")
        self.assertEqual(state["prisma"]["records_requiring_full_text"], 3)
        self.assertEqual(state["prisma"]["records_screened"], 4)
        self.assertEqual(self.store.events(self.review_id)[-1]["action"], "human_decision_revised")
        # an included record whose eligibility checkpoint is open is answered first:
        # the revision would withdraw the entry the checkpoint is asking about
        consumed = next(k for k in state["retrieval"])
        with self.assertRaisesRegex(RuntimeError, "approval point waiting"):
            self.service.revise(consumed, "screening", "exclude", "other", "changed my mind")

    def test_missing_full_text_cannot_be_included_and_can_be_retried(self):
        (self.root / "artifacts" / "10.1000_demo.2.txt").unlink()
        drive(self.service, "eligibility", lambda *_: None)
        # first gate is demo.1 (available) — decide it, then demo.2 comes up as unavailable
        current = next(a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision")
        self.service.submit(current["target_id"], "include", None, "ok")
        self.service.run()
        current = next(a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision")
        self.assertEqual(current["target_id"], "10.1000/demo.2")
        review = self.store.get_state(self.review_id)["fulltext_eligibility"]["10.1000/demo.2"]
        self.assertFalse(review["full_text_available"])
        # Nobody read it, so nobody may judge it: not include, not exclude, not uncertain.
        for decision, reason in (("include", None), ("exclude", "full_text_unavailable"), ("uncertain", None)):
            with self.subTest(decision=decision), self.assertRaises(ValueError):
                self.service.submit("10.1000/demo.2", decision, reason)
        self.service.submit("10.1000/demo.2", "not_retrieved", None, "requesting from authors")
        (self.root / "artifacts" / "10.1000_demo.2.txt").write_text("Population: adults\nAUROC: 0.74\nSample size: 9800\nModel: RNN\nOutcome: readmission\nAUROC_se: 0.03\nStudy design: prediction model\n", encoding="utf-8")
        self.service.retry_retrieval("10.1000/demo.2", "file obtained")
        self.service.run()
        state = self.store.get_state(self.review_id)
        self.assertTrue(state["retrieval"]["10.1000/demo.2"]["available"])
        self.assertEqual(state["pending_gate"], "evidence_human_review")
        self.assertIsNone(state["fulltext_eligibility"]["10.1000/demo.2"]["human_final_decision"])
        self.assertNotIn("reports_not_retrieved", {k: v for k, v in state["prisma"].items() if v})


if __name__ == "__main__":
    unittest.main()
