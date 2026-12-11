"""A full text supplied after the phase was signed off must be considered.

Traced on a real review: the automated run signed off full text, risk of bias,
synthesis and the report over 41 failed retrievals; the reviewer then uploaded
the documents, the failed entries were withdrawn — and the planner, seeing
``fulltext_complete`` still set, went straight to final approval.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.support.demo_review import REVIEW_ID, demo_service, statuses


def run_to_report(service):
    for phase in ("criteria", "search", "deduplication", "ai_screening", "retrieval", "ai_eligibility",
                  "extraction", "risk_bias", "synthesis", "prisma"):
        if statuses(service.phases())[phase] == "COMPLETED":
            continue
        service.run_phase(phase)


class SuppliedFullTextReopensThePhase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), [])
        run_to_report(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertTrue(state.get("fulltext_complete") and state.get("synthesis_approved") and state.get("report_approved"))
        missing = [k for k, v in (state.get("retrieval") or {}).items() if not v.get("available")]
        self.assertTrue(missing, "the demo review needs a report whose full text was not obtained")
        self.key = missing[0]
        self.assertEqual((state["fulltext_eligibility"][self.key].get("automated_final_decision") or {}).get("standardized_reason"),
                         "full_text_unavailable")

    def test_upload_reopens_full_text_and_everything_built_on_it(self):
        self.service.upload_fulltext(self.key, b"Full text of the report. Methods: adults readmitted within 30 days.",
                                     filename="report.txt", content_type="text/plain", note="obtained from the author")
        state = self.store.get_state(REVIEW_ID)
        for flag in ("fulltext_complete", "risk_bias_complete", "synthesis_approved", "report_approved"):
            self.assertIsNone(state.get(flag), flag)
        self.assertIsNone(state.get("synthesis")); self.assertIsNone(state.get("prisma_report"))
        self.assertIn(self.key, state.get("fulltext_reopened_for") or [])
        s = statuses(self.service.phases())
        self.assertEqual(s["retrieval"], "READY", s)
        self.assertTrue(all(s[k] == "NOT_STARTED" for k in ("extraction", "risk_bias", "synthesis", "prisma", "completion")), s)

        # The next run retrieves the supplied document by the ordinary route and
        # assesses it; the review then regenerates what stood on the old set.
        self.service.run_phase("retrieval")
        state = self.store.get_state(REVIEW_ID)
        retrieval = state["retrieval"][self.key]
        self.assertTrue(retrieval.get("available"), retrieval)
        self.assertFalse(retrieval.get("withdrawn"))
        eligibility = state["fulltext_eligibility"][self.key]
        self.assertFalse(eligibility.get("withdrawn"))
        self.assertIsNot(eligibility.get("full_text_available"), False)
        other_extractions = {k for k, v in (state.get("extraction") or {}).items() if k != self.key}
        run_to_report(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertTrue(state.get("report_approved"))
        self.assertTrue(set(state.get("extraction") or {}) >= other_extractions, "other reports' extraction was kept")
        from kherad.agents.reporting import reconcile_prisma
        self.assertEqual(reconcile_prisma(state), [], "a re-run phase must not double count")
        self.assertEqual(self.store.reconstruct_state(REVIEW_ID), state)

    def test_a_report_recorded_as_not_retrieved_takes_the_paper_once_the_retrieval_is_retried(self):
        self.service.revise(self.key, "eligibility", "not_retrieved", note="no copy could be found")
        with self.assertRaises(RuntimeError):
            self.service.upload_fulltext(self.key, b"the paper", filename="p.txt", content_type="text/plain")
        self.service.retry_retrieval(self.key, "a copy was obtained")
        self.service.upload_fulltext(self.key, b"Full text of the report. Methods: adults readmitted within 30 days.",
                                     filename="p.txt", content_type="text/plain")
        self.service.run_phase("retrieval")
        state = self.store.get_state(REVIEW_ID)
        self.assertTrue(state["retrieval"][self.key].get("available"))
        self.assertFalse(state["fulltext_eligibility"][self.key].get("withdrawn"), "assessed again, on the paper")

    def test_retry_after_completion_is_refused_and_upload_on_a_completed_review_too(self):
        self.service.run_phase("completion")
        self.assertEqual(self.store.get_state(REVIEW_ID)["status"], "completed")
        with self.assertRaises(RuntimeError):
            self.service.upload_fulltext(self.key, b"late", filename="late.txt", content_type="text/plain")


class RetryWaitsOnlyForItsOwnGate(unittest.TestCase):
    """An include / exclude call open for one report does not hold up another report's retry."""

    def _service(self, asked_about: str, target: str = "fulltext_eligibility"):
        from kherad.application.service import HumanReviewService
        from kherad.infrastructure.store import ReviewStateStore
        store = ReviewStateStore(":memory:"); self.addCleanup(store.close)
        store.create("r", 1, {
            "status": "awaiting_human", "pending_gate": "evidence_human_review", "prisma": {},
            "human_review_queue": [{"gate": "evidence_human_review", "status": "open",
                                    "input": {"target": target, "target_id": asked_about}}],
            "retrieval": {"a": {"available": False}, "b": {"available": True}},
            "fulltext_eligibility": {"a": {"full_text_available": False}, "b": {}}})
        return HumanReviewService(store, "r", "reviewer")

    def test_the_gate_for_this_report_is_answered_first(self):
        with self.assertRaisesRegex(RuntimeError, "waiting for this report"):
            self._service("a").retry_retrieval("a", "n")

    def test_a_gate_for_another_report_does_not_refuse_it(self):
        state = self._service("b").retry_retrieval("a", "n")
        self.assertTrue(state["retrieval"]["a"]["withdrawn"])

    def test_a_screening_gate_for_the_same_record_is_not_an_eligibility_decision_waiting(self):
        state = self._service("a", target="screening").retry_retrieval("a", "n")
        self.assertTrue(state["retrieval"]["a"]["withdrawn"])
