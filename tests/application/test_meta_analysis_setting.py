"""Meta-analysis is the reviewer's to switch on, from the synthesis page, after the criteria are approved."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kherad.application.registry import ReviewRegistry
from kherad.domain.state.keys import StateKey

PROTOCOL = {"title": "t", "research_question": "q", "search_sources": ["pubmed"], "version": 1,
            "inclusion_criteria": ["Adults"], "exclusion_criteria": [],
            "human_approval_gates": ["criteria", "search", "screening", "final"],
            "synthesis_strategy": {"outcome_selection": "reviewer", "outcomes": [{"name": "depression"}]}}


class SwitchingPoolingOn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        registry = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")
        registry.create(PROTOCOL, "r")
        self.service = registry.service("r")

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, settings: dict, note: str = "allow meta-analysis") -> dict:
        strategy = {**(self.service.configuration().get("synthesis_strategy") or {}), **settings}
        return self.service.update_configuration({"synthesis_strategy": strategy, "note": note})

    def test_the_settings_are_saved_beside_the_outcomes_and_the_reason_is_in_the_audit_trail(self):
        saved = self.save({"allow_meta_analysis": True, "min_studies": 3, "random_effects": True,
                           "tau2_estimator": "PM", "hksj": False, "pool_prevalence_dependent": False})
        strategy = saved["synthesis_strategy"]
        self.assertTrue(strategy["allow_meta_analysis"])
        self.assertEqual((strategy["min_studies"], strategy["tau2_estimator"], strategy["hksj"]), (3, "PM", False))
        self.assertEqual(strategy["outcome_selection"], "reviewer", "the outcome selection is kept")
        entry = self.service.store.events("r")[-1]
        self.assertEqual(entry["action"], "review_configuration_updated")
        self.assertEqual(json.loads(entry["input_json"])["note"], "allow meta-analysis")

    def test_it_can_be_changed_after_the_criteria_are_approved(self):
        self.service.store.record_event("r", event_id="approve", action="test_criteria_approved", agent="human",
                                        input={}, output={}, state_update={StateKey.CRITERIA_APPROVED: True})
        self.assertTrue(self.service._state().get(StateKey.CRITERIA_APPROVED))
        self.assertTrue(self.save({"allow_meta_analysis": True})["synthesis_strategy"]["allow_meta_analysis"])

    def test_a_minimum_below_two_is_refused(self):
        with self.assertRaisesRegex(ValueError, "min_studies must be a whole number of at least 2"):
            self.save({"allow_meta_analysis": True, "min_studies": 1})


if __name__ == "__main__":
    unittest.main()
