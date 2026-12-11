"""A revision that changes whether a report goes forward reaches full-text review.

Traced on the workspace: thirteen title/abstract exclusions revised to include
after full-text review was signed off were never retrieved, assessed or
extracted, and were counted nowhere in the flow. The full-text agent is
consulted only while ``fulltext_complete`` is false, and the revision left it
true. A revision is now handled like a late record or a supplied full text:
it reopens the phase, withdraws what was built on the old included set, and
says what it withdrew. A revision away from include withdraws the report's
own downstream work rather than refusing.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kherad.domain.derivations.prisma import reconcile_prisma
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Phase
from tests.support.demo_review import REVIEW_ID, demo_service
from tests.support.uploads import paper, run_all

LATER = ("retrieval", "fulltext_eligibility", "extraction", "risk_of_bias")


class RevisionReachesFullText(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), [])
        run_all(self.service)

    def state(self):
        return self.store.get_state(REVIEW_ID)

    def excluded_at_screening(self) -> str:
        document = ReviewState(self.state())
        return next(key for key in self.state()["screening"]
                    if document.final_decision(key, Phase.SCREENING).get("decision") == "exclude")

    def live(self, collection: str, key: str) -> bool:
        entry = (self.state().get(collection) or {}).get(key)
        return bool(entry) and not entry.get("withdrawn")

    def supply(self, key: str) -> None:
        """A full text the retrieval route will find, without an upload that would reopen the phase itself."""
        directory = self.service.artifacts_dir(); directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{key.replace('/', '_')}.txt").write_bytes(
            paper(key, self.state()["records"][key]["title"], "revised in"))

    def test_the_run_is_signed_off_and_the_exclusion_has_no_full_text_work(self):
        key, state = self.excluded_at_screening(), self.state()
        self.assertTrue(state["fulltext_complete"])
        self.assertFalse(any(key in (state.get(c) or {}) for c in LATER))

    def test_a_revision_to_include_reopens_full_text_review_and_reaches_extraction(self):
        key = self.excluded_at_screening()
        self.supply(key)
        result = self.service.revise(key, "screening", "include", note="the population is adults after all")
        state = self.state()
        self.assertFalse(state.get("fulltext_complete"))
        self.assertIsNone(state.get("synthesis"))
        self.assertIn(key, state["fulltext_reopened_for"])
        self.assertIn("full-text review marked complete", result["withdrew"])
        self.assertIn("the evidence synthesis", result["withdrew"])
        event = self.store.events(REVIEW_ID)[-1]
        self.assertEqual(event["action"], "human_decision_revised")
        self.assertEqual(json.loads(event["output_json"])["withdrew"], result["withdrew"])

        run_all(self.service)
        state = self.state()
        self.assertTrue(state["retrieval"][key]["available"])
        self.assertTrue(self.live("fulltext_eligibility", key))
        self.assertTrue(self.live("extraction", key))
        self.assertTrue(state["fulltext_complete"])
        self.assertEqual(reconcile_prisma(state), [])

    def test_a_report_revised_in_without_a_full_text_is_counted_not_retrieved(self):
        key = self.excluded_at_screening()
        before = self.state()["prisma"]["reports_not_retrieved"]
        self.service.revise(key, "screening", "include", note="worth reading in full")
        run_all(self.service)
        state = self.state()
        self.assertIs(state["fulltext_eligibility"][key]["full_text_available"], False)
        self.assertEqual(state["prisma"]["reports_not_retrieved"], before + 1)
        self.assertEqual(reconcile_prisma(state), [])

    def test_a_revision_away_from_include_withdraws_what_stood_on_it(self):
        key = self.excluded_at_screening()
        self.supply(key)
        self.service.revise(key, "screening", "include", note="adults after all")
        run_all(self.service)
        included = self.state()["prisma"]["records_requiring_full_text"]

        result = self.service.revise(key, "screening", "exclude", "other", note="on reflection, a paediatric cohort")
        state = self.state()
        for collection in ("retrieval", "fulltext_eligibility", "extraction"):
            self.assertTrue(state[collection][key]["withdrawn"], collection)
            self.assertIn("revised away from include", state[collection][key]["withdrawn_reason"])
        self.assertIn("its data extraction", result["withdrew"])
        self.assertEqual(state["prisma"]["records_requiring_full_text"], included - 1)

        run_all(self.service)
        state = self.state()
        self.assertFalse(any(self.live(c, key) for c in LATER), "the excluded report was worked on again")
        self.assertTrue(state["fulltext_complete"])
        self.assertEqual(reconcile_prisma(state), [])

    def test_an_eligibility_revision_moves_the_extraction_with_it(self):
        key = next(k for k in ReviewState(self.state()).included(Phase.ELIGIBILITY))
        self.assertTrue(self.live("extraction", key))
        result = self.service.revise(key, "eligibility", "exclude", "other", note="outcome is not readmission")
        self.assertTrue(self.state()["extraction"][key]["withdrawn"])
        self.assertIn("its data extraction", result["withdrew"])
        self.assertTrue(self.live("retrieval", key), "the full text itself still stands")
        # The demo's only included report: excluding it leaves nothing to report on,
        # so the report phase is blocked -- a finding, and not what this test is about.
        self.service.revise(key, "eligibility", "include", note="it is, at 30 days")
        run_all(self.service)
        self.assertTrue(self.live("extraction", key))
        self.assertEqual(reconcile_prisma(self.state()), [])

    def test_a_revision_that_leaves_inclusion_alone_reopens_nothing(self):
        key = self.excluded_at_screening()
        result = self.service.revise(key, "screening", "exclude", "wrong_population", note="the reason, not the decision")
        self.assertEqual(result["withdrew"], [])
        self.assertTrue(self.state()["fulltext_complete"])


if __name__ == "__main__":
    unittest.main()
