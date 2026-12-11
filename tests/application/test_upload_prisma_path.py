"""An uploaded paper takes PRISMA's path: identified, deduplicated, screened, then read.

"Upload full texts" on the Search step makes a paper that is in no record a
record of its own, identified by another method. It must then be compared for
duplicates and screened on its title and abstract before full-text review, as
every other record is -- including when it arrives while screening is still
open, which used to skip the comparison. A paper for a record that has not
been screened yet is kept for it rather than set aside, and read only if
screening includes it.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.agents.dedup.tool import DeduplicationTool
from kherad.agents.screening.planner import ScreeningAgent
from kherad.application.service import HumanReviewService
from kherad.application.service.uploads import progress
from kherad.domain.contracts import Action
from kherad.domain.state.keys import StateKey
from kherad.infrastructure.store import ReviewStateStore
from tests.support.bulk_papers import BODY, A, B, C, paper

D = {"doi": "10.1000/not.screened.yet", "title": "A record the reviewer has not screened at title and abstract yet"}
NEW = (f"# Sleep regularity and mood in adolescents: a cohort study\n\ndoi: 10.5555/new.2024\n\n"
       f"Abstract\n{'An abstract sentence. ' * 20}\n{BODY}").encode()


class UploadedPapersTakePrismasPath(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        store = ReviewStateStore(str(Path(self.tmp.name) / "review.sqlite3"))
        include = {"human_final_decision": {"decision": "include"}}
        store.create("r", 1, {
            "review_config": {"review_id": "r", "research_question": "q", "inclusion_criteria": ["adults"],
                              "exclusion_criteria": [], "search_sources": ["pubmed"], "search_strategy": {}},
            "records": {"a": A, "b": B, "c": C, "d": D},
            # Deduplicated, and part-way through screening: d is still to be screened.
            StateKey.DEDUPLICATED: True,
            "screening": {"a": include, "b": include, "c": {"human_final_decision": {"decision": "exclude"}}},
            StateKey.FULLTEXT_COMPLETE: True, "synthesis": {"groups": []},
            "fulltext_eligibility": {}, "status": "running"})
        self.svc = HumanReviewService(store=store, review_id="r", default_reviewer="me")

    def upload(self, data: bytes, upload_id: str = "upload-0001"):
        self.svc.receive_chunk(upload_id, 0, data)
        return self.svc.finish_upload(upload_id, filename="paper.txt", content_type="text/plain")

    def state(self):
        return self.svc.store.get_state("r")

    def test_a_new_paper_is_deduplicated_before_it_is_screened_even_while_screening_is_open(self):
        entry = self.upload(NEW)
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("added", "10.5555/new.2024"))
        state = self.state()
        self.assertFalse(state.get(StateKey.DEDUPLICATED), "the new record has not been compared with anything")
        self.assertIn("10.5555/new.2024", state["screening_reopened_for"])
        # Deduplication runs first; then screening takes the new record like any other.
        dedup = DeduplicationTool().execute(state, Action("deduplicate_records", "deduplication"))
        state = {**state, **dedup.result["state_update"]}
        action = ScreeningAgent(records=None).choose_action(state)
        self.assertEqual(action.input["record_key"], "10.5555/new.2024")
        self.assertEqual(progress(state, entry)["step"], "awaiting_screening")

    def test_a_paper_for_a_record_not_yet_screened_is_kept_for_it_and_read_only_if_included(self):
        entry = self.upload(paper(f"doi: {D['doi']}"))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("awaiting_screening", "d"))
        state = self.state()
        self.assertEqual(state["supplied_fulltext"]["d"]["matched_by"], "doi")
        self.assertEqual(progress(state, entry)["step"], "awaiting_screening")
        # It is not in full-text review, so full-text review is not reopened for it.
        self.assertTrue(state[StateKey.FULLTEXT_COMPLETE])
        self.assertEqual(state["synthesis"], {"groups": []})
        self.assertEqual(entry["withdrew"], [])

    def test_a_paper_for_an_included_report_still_reopens_full_text_review(self):
        entry = self.upload(paper(f"doi: {A['doi']}"))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("linked", "a"))
        self.assertIsNone(self.state().get(StateKey.FULLTEXT_COMPLETE))
        self.assertIn("full-text review marked complete", entry["withdrew"])

    def test_an_excluded_records_paper_is_still_set_aside(self):
        entry = self.upload(paper(f"doi: {C['doi']}"))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("not_sought", None))
        self.assertNotIn("c", self.state().get("supplied_fulltext") or {})


class DeduplicationRunsAgainWithoutForgetting(unittest.TestCase):
    def test_a_pair_already_decided_keeps_its_decision_on_a_re_run(self):
        title = "Geriatric depression and anxiety screening via deep learning using activity tracking"
        records = {"10.1/a": {"title": title, "doi": "10.1/a"}, "10.1/b": {"title": title, "doi": "10.1/b"},
                   "10.1/new": {"title": "A newly added paper with a title long enough", "doi": "10.1/new"}}
        # Decided by a reviewer, naming the pair the other way round from how this run finds it.
        decided = {"record_key": "10.1/a", "matched_key": "10.1/b", "method": "normalized_title",
                   "resolved": "distinct", "reviewer": "me", "note": "erratum and original"}
        state = {StateKey.RECORDS: records, StateKey.DEDUPLICATION_CANDIDATES: [decided],
                 "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []}}}
        found = DeduplicationTool().execute(state, Action("deduplicate_records", "deduplication"))
        candidates = found.result["state_update"][StateKey.DEDUPLICATION_CANDIDATES]
        self.assertEqual(candidates, [decided], "the reviewer's decision stands, not the automated rule's")


if __name__ == "__main__":
    unittest.main()
