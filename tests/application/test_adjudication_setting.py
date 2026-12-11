"""Whether a person adjudicates risk of bias has one answer, whichever of its two controls set it last.

The run settings' checkpoint list and the protocol's "uncertain domains" choice
both say it. Adjudication switched on once put the risk-of-bias checkpoint
back every time the reviewer saved a list without it, so ticking only "final"
never held.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.application.registry import ReviewRegistry
from kherad.domain.state.policy import ExecutionPolicy

PROTOCOL = {"title": "t", "research_question": "q", "search_sources": ["pubmed"], "version": 1,
            "inclusion_criteria": ["Adults"], "exclusion_criteria": [],
            "human_approval_gates": ["criteria", "search", "screening", "final"]}
ROB = {"frameworks": ["observational", "ai_prediction"], "default": "ai_prediction"}


class OneAnswer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        registry = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")
        registry.create(PROTOCOL, "r")
        self.service = registry.service("r")
        self.service.update_configuration({"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["final"]}})

    def tearDown(self):
        self.tmp.cleanup()

    def checkpoints(self) -> list[str]:
        return sorted(ExecutionPolicy.from_state(self.service._state()).human_checkpoints)

    def test_ticking_only_final_holds_after_adjudication_was_switched_on(self):
        self.service.update_configuration({"risk_of_bias_policy": {**ROB, "human_adjudication": True}})
        self.assertEqual(self.checkpoints(), ["final", "risk_bias"], "switching it on adds the checkpoint")
        self.service.update_configuration({"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["final"]}})
        self.assertEqual(self.checkpoints(), ["final"], "the reviewer's list is the answer")
        self.assertIsNone(self.service.configuration()["risk_of_bias_policy"]["human_adjudication"],
                          "and the protocol form now says it follows the execution mode")

    def test_switching_adjudication_on_or_off_moves_the_checkpoint_the_run_settings_show(self):
        self.service.update_configuration({"risk_of_bias_policy": {**ROB, "human_adjudication": True}})
        self.assertIn("risk_bias", self.service.configuration()["execution_policy"]["human_checkpoints"])
        self.service.update_configuration({"risk_of_bias_policy": {**ROB, "human_adjudication": False}})
        self.assertEqual(self.service.configuration()["execution_policy"]["human_checkpoints"], ["final"])
        self.assertEqual(self.checkpoints(), ["final"])

    def test_a_fully_automated_review_gets_no_checkpoint_moved_into_it(self):
        self.service.update_configuration({"execution_policy": {"mode": "automated", "human_checkpoints": []}})
        self.service.update_configuration({"risk_of_bias_policy": {**ROB, "human_adjudication": False}})
        self.assertEqual(self.service.configuration()["execution_policy"]["human_checkpoints"], [])


if __name__ == "__main__":
    unittest.main()


class TheOldFormDefault(unittest.TestCase):
    """Until 2026-09-28 the form pre-ticked screening, eligibility and final, and saved that list as given.

    Such a review has its risk of bias adjudicated by the runner, and nothing
    in it says whether anyone chose that. The stage says so while it can still
    be changed.
    """
    OLD = {"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["screening", "eligibility", "final"]}}

    def warnings(self, config, **state):
        from kherad.domain.derivations import derive_workflow
        stages = derive_workflow({"review_config": config, **state}, [])["stages"]
        return next(s for s in stages if s["key"] == "risk_of_bias")["warnings"]

    def flagged(self, config, **state):
        return any("ticked by default before 28 September 2026" in w for w in self.warnings(config, **state))

    def test_a_review_saved_with_the_old_pre_ticked_list_is_told(self):
        self.assertTrue(self.flagged(self.OLD))
        self.assertTrue(self.flagged({"execution_policy": {**self.OLD["execution_policy"], "mode": "step_by_step"}}))

    def test_a_review_that_answered_the_question_is_not(self):
        for config in (
            {**self.OLD, "risk_of_bias_policy": {"human_adjudication": False}},
            {"execution_policy": {"mode": "human_in_loop",
                                  "human_checkpoints": ["screening", "eligibility", "risk_bias", "final"]}},
            {"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["final"]}},
            {"execution_policy": {"mode": "automated", "human_checkpoints": []}},
            {},
        ):
            with self.subTest(config=config):
                self.assertFalse(self.flagged(config))

    def test_a_finished_risk_of_bias_phase_is_history_not_a_prompt(self):
        self.assertFalse(self.flagged(self.OLD, risk_bias_complete=True))

