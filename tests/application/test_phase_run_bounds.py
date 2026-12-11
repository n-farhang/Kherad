"""A phase run is the whole phase, not one orchestrator step bound of it."""
import unittest

from kherad.application.service import running
from kherad.domain.state.keys import StateKey


class Orchestrator:
    """Pauses at its step bound ``bounds`` times, then ends; optionally raises a gate or a stop."""

    def __init__(self, bounds, state, gate_after=None, stop_after=None):
        self.bounds, self.state, self.gate_after, self.stop_after, self.calls = bounds, state, gate_after, stop_after, 0

    def run(self, until_phase_boundary=False):
        self.calls += 1
        self.paused_at_step_bound = self.calls <= self.bounds
        if self.gate_after == self.calls:
            self.state[StateKey.PENDING_GATE] = "screening_complete"
        if self.stop_after == self.calls:
            self.state[StateKey.EXECUTION_CONTROL] = {"state": "stop_requested"}
        return self.state


class Service:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator

    def _state(self):
        return self.orchestrator.state


class RunningThroughStepBounds(unittest.TestCase):
    def test_a_long_phase_continues_past_each_step_bound(self):
        orchestrator = Orchestrator(bounds=14, state={"status": "running"})
        running._run_through_step_bounds(Service(orchestrator))
        self.assertEqual(orchestrator.calls, 15)

    def test_a_gate_ends_the_run(self):
        orchestrator = Orchestrator(bounds=14, state={"status": "running"}, gate_after=3)
        running._run_through_step_bounds(Service(orchestrator))
        self.assertEqual(orchestrator.calls, 3)

    def test_a_reviewers_stop_ends_the_run(self):
        orchestrator = Orchestrator(bounds=14, state={"status": "running"}, stop_after=2)
        running._run_through_step_bounds(Service(orchestrator))
        self.assertEqual(orchestrator.calls, 2)

    def test_an_orchestrator_that_never_says_it_paused_runs_once(self):
        class Plain:
            state, calls = {"status": "running"}, 0
            def run(self, until_phase_boundary=False):
                self.calls += 1
        plain = Plain()
        running._run_through_step_bounds(Service(plain))
        self.assertEqual(plain.calls, 1)

    def test_the_orchestrator_says_when_it_stopped_at_its_step_bound(self):
        from kherad.application.orchestrator import Orchestrator as Real
        from kherad.domain.contracts import Action, Observation
        from kherad.infrastructure.store import ReviewStateStore

        class Counting:
            name = "count"
            def execute(self, state, action):
                return Observation(True, result={"state_update": {"n": int(state.get("n", 0)) + 1}})

        class Planner:
            name = "production_review_orchestrator"
            def __init__(self, stop_at):
                self.stop_at = stop_at
            def choose_action(self, state):
                if int(state.get("n", 0)) >= self.stop_at:
                    return Action("finish", requires_human=True, input={"gate": "complete_review"})
                return Action("count", "count", {"action_name": f"count-{state.get('n', 0)}"})

        store = ReviewStateStore(":memory:")
        store.create("r", 1, {"status": "running"})
        bounded = Real("r", store, Planner(stop_at=10), {"count": Counting()}, max_steps=3)
        bounded.run()
        self.assertTrue(bounded.paused_at_step_bound)
        store.create("s", 1, {"status": "running"})
        ends = Real("s", store, Planner(stop_at=1), {"count": Counting()}, max_steps=3)
        ends.run()
        self.assertFalse(ends.paused_at_step_bound)

if __name__ == "__main__":
    unittest.main()
