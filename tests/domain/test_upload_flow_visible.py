"""What happens after an upload is observable, and counted where PRISMA counts it.

From the skeptical review of the upload flow (27 September 2026):
each case is one of its sustained objections, stated as the property that now holds.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.domain.derivations.prisma import derive_prisma_counts, reconcile_prisma
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Phase
from tests.support.demo_review import REVIEW_ID, demo_service, statuses
from tests.support.uploads import paper, run_all

NEW = ("10.5555/flow.new", "Readmission after discharge in adults: a new cohort study")


class UploadFlow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), [])
        run_all(self.service)

    def state(self):
        return self.store.get_state(REVIEW_ID)

    def stage(self, key):
        overview = self.service.overview()
        return {s["key"]: s for s in overview.get("workflow", overview)["stages"]}[key]

    def not_retrieved(self):
        return next(k for k, v in self.state()["retrieval"].items() if not v.get("available"))

    def upload(self, upload_id, data, name="f.txt"):
        self.service.receive_chunk(upload_id, 0, data)
        return self.service.finish_upload(upload_id, filename=name)

    # P-2 -------------------------------------------------------------------
    def test_retrieval_counts_the_reports_sought_by_the_decision_of_record(self):
        """An automated review read "0 required, pending" for ever."""
        stage = self.stage("retrieval")
        self.assertEqual(stage["metrics"]["required"], len(ReviewState(self.state()).included(Phase.SCREENING)))
        self.assertTrue(stage["status"].startswith("completed"))
        self.assertEqual(statuses(self.service.phases())["retrieval"], "COMPLETED")

    # P-3 -------------------------------------------------------------------
    def test_an_upload_is_counted_as_waiting_to_be_read_until_retrieval_runs(self):
        before = self.stage("retrieval")["metrics"]
        key = self.not_retrieved()
        self.service.upload_fulltext(key, paper(key, self.state()["records"][key]["title"], "x"),
                                     filename="a.txt", content_type="text/plain")
        stage = self.stage("retrieval")
        m = stage["metrics"]
        self.assertEqual(m["obtained"] + m["missing"] + m["awaiting_read"], before["obtained"] + before["missing"])
        self.assertTrue(any("run Full-text retrieval" in w for w in stage["warnings"]))

    def test_a_report_counted_nowhere_after_sign_off_is_a_reconciliation_error(self):
        state = self.state()
        key = next(k for k, v in state["fulltext_eligibility"].items() if v.get("full_text_available") is not False)
        broken = {**state, "fulltext_eligibility": {k: v for k, v in state["fulltext_eligibility"].items() if k != key}}
        self.assertTrue(broken.get("fulltext_complete"))
        self.assertTrue(any("neither assessed nor recorded as not retrieved" in e for e in reconcile_prisma(broken)))

    # P-4 -------------------------------------------------------------------
    def test_an_upload_says_what_it_withdrew(self):
        key = next(k for k, v in self.state()["retrieval"].items() if v.get("available"))
        answer = self.service.upload_fulltext(key, paper(key, self.state()["records"][key]["title"], "new copy"),
                                              filename="b.txt", content_type="text/plain")
        self.assertIn("the evidence synthesis", answer["withdrew"])
        self.assertIn("its data extraction", answer["withdrew"])
        self.assertTrue(any(w.startswith("the eligibility decision made on that copy") for w in answer["withdrew"]))

    def test_a_bulk_upload_that_would_replace_a_decided_copy_waits_for_the_reviewer(self):
        state = self.state()
        key = next(k for k, v in state["retrieval"].items() if v.get("available"))
        entry = self.upload("flow-replace-1", paper(key, state["records"][key]["title"], "linked"))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("would_replace", None))
        self.assertFalse(self.state()["retrieval"][key].get("withdrawn"))         # nothing replaced yet
        self.service.assign_upload(entry["sha256"], key)                           # the reviewer confirms
        self.assertTrue(self.state()["retrieval"][key].get("withdrawn"))

    # P-5 / P-6 -------------------------------------------------------------
    def test_each_upload_says_how_far_it_has_got_and_what_to_run_next(self):
        key = self.not_retrieved()
        self.upload("flow-linked-1", paper(key, self.state()["records"][key]["title"], "linked"), "linked.txt")
        self.upload("flow-new-1", paper(*NEW, "new"), "new.txt")
        listing = self.service.uploads()
        steps = {e["filename"]: e["progress"]["step"] for e in listing["uploads"]}
        self.assertEqual(steps, {"linked.txt": "not_read", "new.txt": "awaiting_screening"})
        self.assertEqual(listing["next_phase"]["key"], "deduplication")
        run_all(self.service)
        listing = self.service.uploads()
        self.assertEqual({e["progress"]["step"] for e in listing["uploads"]}, {"extracted"})
        self.assertIsNone(listing["next_phase"])

    def test_the_record_page_shows_the_supplied_file_and_its_progress(self):
        key = self.not_retrieved()
        self.service.upload_fulltext(key, paper(key, self.state()["records"][key]["title"], "x"),
                                     filename="a.txt", content_type="text/plain")
        supplied = self.service.record_detail(key)["supplied_upload"]
        self.assertEqual((supplied["filename"], supplied["progress"]["step"]), ("a.txt", "not_read"))

    # P-7 -------------------------------------------------------------------
    def test_a_run_says_what_else_it_completed_and_a_finished_phase_says_so(self):
        key = self.not_retrieved()
        self.service.upload_fulltext(key, paper(key, self.state()["records"][key]["title"], "x"),
                                     filename="a.txt", content_type="text/plain")
        table = self.service.run_phase("retrieval")
        self.assertIn("AI eligibility", table["last_run"]["also_advanced"])
        with self.assertRaises(RuntimeError) as refused:
            self.service.run_phase("ai_eligibility")
        self.assertIn("has already run", str(refused.exception))

    # P-1 -------------------------------------------------------------------
    def test_records_from_other_methods_are_their_own_prisma_column(self):
        before = self.service.prisma()["counts"]
        self.upload("flow-new-2", paper(*NEW, "new"), "new.txt")
        run_all(self.service)
        counts = self.service.prisma()["counts"]
        self.assertEqual(counts["other_reports_sought"], 1)
        self.assertEqual(counts["other_reports_assessed"], 1)
        # The database column is the total less that share, so its screening box is unchanged.
        self.assertEqual(counts["records_screened"] - counts["other_records_screened"], before["records_screened"])
        # The report of record, built from the state alone, says the same.
        self.assertEqual(derive_prisma_counts(self.state())["other_reports_sought"], 1)
        self.assertEqual(reconcile_prisma(self.state()), [])


if __name__ == "__main__":
    unittest.main()
