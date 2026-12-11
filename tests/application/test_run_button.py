"""The workspace's Run button honours the execution mode."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.support.demo_review import REVIEW_ID, demo_service, statuses


def start_and_wait(service):
    started = service.start_run(); assert started.get("started"), started
    service._run_thread.join(180); assert not service.agent_running, "run did not finish"
    assert service._run_error is None, service._run_error


class RunButton(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), [])

    def test_automated_review_runs_to_completion_from_the_button(self):
        self.service.update_configuration({"execution_policy": {"mode": "automated", "human_checkpoints": []}})
        start_and_wait(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(state["status"], "completed", (state.get("status"), state.get("pending_gate"), state.get("last_error")))
        import json
        resolutions = [json.loads(e["human_review_json"]) for e in self.store.events(REVIEW_ID)
                       if e["action"] == "human_decision_applied"]
        self.assertTrue(resolutions)
        self.assertTrue(all(r.get("automated") for r in resolutions), "a gate was recorded as a person's judgment")

    def test_human_in_loop_stops_at_the_ticked_checkpoint_only(self):
        self.service.update_configuration({"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["eligibility", "final"]}})
        start_and_wait(self.service)
        state = self.store.get_state(REVIEW_ID)
        # Criteria, search, screening completion were resolved by the runner; the
        # first stop is a person's eligibility decision.
        self.assertTrue(state.get("screening_complete"), "screening approval was not a checkpoint, so it should not have stopped there")
        self.assertEqual(state.get("pending_gate"), "evidence_human_review", (state["status"], state.get("pending_gate")))

    def test_outside_step_mode_a_phases_run_carries_on_to_the_next_checkpoint_that_is_a_persons(self):
        """A phase's Run stopped at its own end; the reviewer pressed Run again for extraction, risk of bias, synthesis."""
        self.service.update_configuration({"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["eligibility", "final"]}})
        started = self.service.start_phase("criteria"); self.assertTrue(started.get("started"), started)
        self.service._run_thread.join(180); self.assertFalse(self.service.agent_running)
        self.assertIsNone(self.service._run_error)
        state = self.store.get_state(REVIEW_ID)
        self.assertTrue(state.get("screening_complete"), "it went on past criteria, search and screening")
        self.assertEqual(state.get("pending_gate"), "evidence_human_review", (state["status"], state.get("pending_gate")))

    def test_step_mode_runs_exactly_the_next_phase(self):
        start_and_wait(self.service)          # demo_service configures step_by_step
        s = statuses(self.service.phases())
        self.assertEqual(s["criteria"], "COMPLETED"); self.assertEqual(s["search"], "READY", s)
        start_and_wait(self.service)
        s = statuses(self.service.phases())
        self.assertEqual(s["search"], "COMPLETED"); self.assertEqual(s["deduplication"], "READY", s)
