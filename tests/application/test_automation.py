"""The unattended runner advances a review but never decides what is included."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.application import HumanReviewService
from kherad.application.automation import AUTO_NOTE, HUMAN_ONLY_GATES, overall_risk_judgment, run_unattended
from kherad.application.composition import build_default_orchestrator

REVIEW_ID = "demo-readmission-review"


class UnattendedRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store, _ = build_review(Path(self.tmp.name))
        orchestrator = build_default_orchestrator(REVIEW_ID, self.store)
        self.service = HumanReviewService(self.store, REVIEW_ID, "unattended-runner", orchestrator,
                                          adapters={"pubmed": OfflineAdapter(RECORDS)})
        self.service.search_metadata({"query": "machine learning AND readmission", "sources": ["pubmed"]})

    def test_it_advances_the_review_and_stops_at_a_record_decision(self):
        result = run_unattended(self.service)
        self.assertTrue(result.needs_human)
        self.assertIn(result.stopped_at, HUMAN_ONLY_GATES)
        self.assertIn("include", result.reason)
        # It got there by resolving the checkpoints that are not record decisions.
        self.assertIn("approve_criteria", result.resolved)
        self.assertTrue(result.status.startswith("awaiting_human"))

    def test_it_never_resolves_a_record_decision(self):
        run_unattended(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(state.get("pending_gate"), "evidence_human_review")
        # The AI screeners have advised, but no decision has been recorded for any record.
        self.assertTrue(state.get("screening"), "the advisory screening did not run")
        for record in state["screening"].values():
            self.assertIsNone(record["human_final_decision"])
        # Running again does not talk the driver past the reviewer's decision.
        again = run_unattended(self.service)
        self.assertEqual(again.resolved, [])
        self.assertIn(again.stopped_at, HUMAN_ONLY_GATES)

    def test_automatic_approvals_are_labelled_as_such_in_provenance(self):
        run_unattended(self.service)
        reviews = [
            json.loads(event["human_review_json"])
            for event in self.store.events(REVIEW_ID)
            if event.get("human_review_json") and event["action"] == "human_decision_applied"
        ]
        self.assertTrue(reviews, "the driver resolved no checkpoints")
        self.assertTrue(all(AUTO_NOTE in review["note"] for review in reviews),
                        f"an approval was not labelled automatic: {[r['note'] for r in reviews]}")
        self.assertEqual({review["reviewer"] for review in reviews}, {"unattended-runner"})

    def test_it_refuses_to_approve_a_search_that_found_nothing(self):
        empty = build_review(Path(self.tmp.name), review_id="empty-review")[0]
        service = HumanReviewService(empty, "empty-review", "unattended-runner",
                                     build_default_orchestrator("empty-review", empty))
        result = run_unattended(service)
        self.assertEqual(result.stopped_at, "search_complete")
        self.assertIn("no records", result.reason)
        self.assertNotIn("screening_complete", result.resolved)

    def test_derived_risk_judgment_takes_the_most_serious_domain(self):
        state = {"risk_of_bias": {"r1": {"items": [
            {"domain": "participants", "judgment": "low"},
            {"domain": "outcome", "judgment": "high"},
            {"domain": "analysis", "judgment": "some_concerns"},
        ]}}}
        judgment, domains = overall_risk_judgment(state, "r1")
        self.assertEqual(judgment, "high")
        self.assertEqual(domains["analysis"], "some_concerns")

    def test_a_report_with_no_assessed_domains_is_left_to_a_reviewer(self):
        self.assertEqual(overall_risk_judgment({"risk_of_bias": {}}, "r1"), (None, {}))


if __name__ == "__main__":
    unittest.main()
