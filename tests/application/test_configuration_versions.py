"""Starting a new configuration version.

Five places in the system tell a reviewer to start one -- to change an
approved criterion, to add a record to a completed review, to revisit a
stated result -- and nothing implemented it. These state what it does.
"""
from __future__ import annotations

import unittest

from kherad.application.service import HumanReviewService
from kherad.domain.state.keys import StateKey
from kherad.infrastructure.store import ReviewStateStore


def _completed_review() -> HumanReviewService:
    store = ReviewStateStore(":memory:")
    store.create("v", 1, {
        "status": "completed",
        "workflow_version": 1,
        StateKey.FINAL_APPROVAL: True,
        StateKey.CRITERIA_APPROVED: True,
        "review_config": {"version": 1, "title": "A review", "research_question": "Does it?",
                          "inclusion_criteria": ["adults"], "exclusion_criteria": ["animals"],
                          "search_sources": ["pubmed"],
                          "execution_policy": {"mode": "automated", "human_checkpoints": []}},
        "screening": {"r1": {"human_final_decision": {"decision": "include"}}},
    })
    return HumanReviewService(store, "v", "reviewer")


class ANewVersionReopensTheReview(unittest.TestCase):
    def test_it_bumps_the_version_and_takes_back_the_sign_off(self):
        service = _completed_review()
        result = service.new_configuration_version(
            {"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["final"]}},
            "the sign-off should be the reviewer's")
        self.assertEqual((result["from_version"], result["version"]), (1, 2))
        state = service.store.get_state("v")
        self.assertEqual(state["status"], "running")
        self.assertEqual(state[StateKey.WORKFLOW_VERSION], 2)
        self.assertIsNone(state.get(StateKey.FINAL_APPROVAL))
        self.assertEqual(state["review_config"]["version"], 2)

    def test_automated_and_a_human_checkpoint_is_refused_as_a_contradiction(self):
        """`automated` means nobody is asked; asking for one is a different mode."""
        service = _completed_review()
        with self.assertRaises(ValueError):
            service.new_configuration_version(
                {"execution_policy": {"mode": "automated", "human_checkpoints": ["final"]}}, "sign-off is mine")

    def test_the_new_setting_is_what_the_runner_reads(self):
        service = _completed_review()
        service.new_configuration_version(
            {"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["final"]}}, "sign-off is mine")
        from kherad.domain.execution import ExecutionPolicy

        policy = ExecutionPolicy.from_state(service.store.get_state("v"))
        self.assertTrue(policy.gate_requires_human("complete_review"))

    def test_nothing_already_decided_is_withdrawn(self):
        service = _completed_review()
        service.new_configuration_version({"title": "A review, revisited"}, "retitled")
        screening = service.store.get_state("v")["screening"]["r1"]
        self.assertEqual(screening["human_final_decision"]["decision"], "include")

    def test_criteria_re_approval_only_when_the_protocol_changed(self):
        service = _completed_review()
        result = service.new_configuration_version(
            {"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["final"]}}, "settings only")
        self.assertFalse(result["criteria_reapproval_required"])
        self.assertTrue(service.store.get_state("v")[StateKey.CRITERIA_APPROVED])

        changed = service.new_configuration_version({"inclusion_criteria": ["adults", "wearables"]},
                                                    "a criterion changed")
        self.assertTrue(changed["criteria_reapproval_required"])
        self.assertIsNone(service.store.get_state("v").get(StateKey.CRITERIA_APPROVED))

    def test_it_refuses_without_a_reason_and_records_one_with(self):
        service = _completed_review()
        with self.assertRaises(ValueError):
            service.new_configuration_version({"title": "x"}, "   ")
        service.new_configuration_version({"title": "x"}, "because the counts were restated")
        event = [e for e in service.store.events("v") if e["action"] == "review_configuration_version"][-1]
        self.assertEqual(event["agent"], "human")

    def test_a_version_may_change_what_a_version_freezes(self):
        """Criteria are frozen within a version; that is what a new one is for."""
        service = _completed_review()
        with self.assertRaises(RuntimeError):
            service.update_configuration({"inclusion_criteria": ["adults", "wearables"]})
        service.new_configuration_version({"inclusion_criteria": ["adults", "wearables"]}, "widened")
        self.assertEqual(service.configuration()["inclusion_criteria"], ["adults", "wearables"])


if __name__ == "__main__":
    unittest.main()
