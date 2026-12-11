"""More than one record's screeners asked at once; each record still written by its own step."""
from __future__ import annotations

import threading
import unittest
from unittest import mock

from kherad.agents.screening.lookahead import parallel_records
from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.planner import ScreeningAgent
from kherad.agents.screening.tool import ScreeningTool
from kherad.infrastructure.config import ConfigError

#: All nine callers must arrive before any is released; sequential records
#: would leave the first three waiting for the others until the timeout.
BARRIER_SECONDS = 5
WIDTH = {"KHERAD_SCREENING_PARALLEL_RECORDS": "3"}


def review(count: int = 5) -> dict:
    return {"status": "running", "inclusion_criteria": ["Humans"], "exclusion_criteria": [],
            "records": {f"r{i}": {"title": f"study {i}", "abstract": "human outcome"} for i in range(count)},
            "screening": {}}


class Screeners:
    """Three evaluators that count what they were asked, and can be made to wait for each other."""

    def __init__(self, barrier: threading.Barrier | None = None) -> None:
        self.barrier, self.asked, self.lock = barrier, [], threading.Lock()

    def evaluators(self) -> list:
        def make(name: str):
            def call(record: dict, state: dict) -> ScreeningDecision:
                with self.lock:
                    self.asked.append(record["record_key"])
                if self.barrier is not None:
                    self.barrier.wait()
                return ScreeningDecision(record["record_key"], "include", ["I1"], "human", "fine", "low", name, "1")
            return call
        return [make("a"), make("b"), make("c")]


def step(tool: ScreeningTool, state: dict) -> str:
    """One orchestrator step: the planner names a record, the tool screens it, the state takes the delta."""
    action = ScreeningAgent(None).choose_action(state)
    observation = tool.execute(state, action)
    assert observation.success, observation.message
    state["screening"].update(observation.result["state_update"]["screening"])
    return action.input["record_key"]


class OneRecordAtATimeIsTheDefault(unittest.TestCase):
    def test_nothing_is_asked_ahead(self):
        screeners, state = Screeners(), review()
        tool = ScreeningTool(screeners.evaluators())
        self.assertEqual(step(tool, state), "r0")
        self.assertEqual(sorted(screeners.asked), ["r0"] * 3)

    def test_the_setting_is_a_whole_number_of_at_least_one(self):
        self.assertEqual(parallel_records(), 1)
        with mock.patch.dict("os.environ", {"KHERAD_SCREENING_PARALLEL_RECORDS": "0"}):
            self.assertEqual(parallel_records(), 1)
        with mock.patch.dict("os.environ", {"KHERAD_SCREENING_PARALLEL_RECORDS": "many"}), \
                self.assertRaises(ConfigError) as refused:
            parallel_records()
        self.assertIn("KHERAD_SCREENING_PARALLEL_RECORDS", str(refused.exception))


class ThreeRecordsAtOnce(unittest.TestCase):
    def test_the_next_two_records_are_asked_while_the_first_is(self):
        """Nine calls are in flight together: the barrier releases only when all nine have arrived."""
        screeners, state = Screeners(threading.Barrier(9, timeout=BARRIER_SECONDS)), review(3)
        tool = ScreeningTool(screeners.evaluators())
        with mock.patch.dict("os.environ", WIDTH):
            self.assertEqual(step(tool, state), "r0")
        self.assertEqual(sorted(screeners.asked), ["r0"] * 3 + ["r1"] * 3 + ["r2"] * 3)

    def test_each_record_is_asked_once_and_written_by_its_own_step_in_order(self):
        screeners, state = Screeners(), review(5)
        tool = ScreeningTool(screeners.evaluators())
        with mock.patch.dict("os.environ", WIDTH):
            order = [step(tool, state) for _ in range(5)]
        self.assertEqual(order, ["r0", "r1", "r2", "r3", "r4"])
        self.assertEqual(sorted(screeners.asked), sorted([f"r{i}" for i in range(5)] * 3), "no record asked twice")
        for key, entry in state["screening"].items():
            self.assertEqual(entry["record_key"], key)
            self.assertEqual({entry[f"agent_decision_{slot}"]["record_key"] for slot in "abc"}, {key})

    def test_one_step_writes_one_record_whatever_was_asked_ahead(self):
        screeners, state = Screeners(), review(4)
        tool = ScreeningTool(screeners.evaluators())
        with mock.patch.dict("os.environ", WIDTH):
            action = ScreeningAgent(None).choose_action(state)
            observation = tool.execute(state, action)
        self.assertEqual(list(observation.result["state_update"]["screening"]), ["r0"])

    def test_answers_asked_under_another_protocol_are_asked_again(self):
        screeners, state = Screeners(), review(3)
        tool = ScreeningTool(screeners.evaluators())
        with mock.patch.dict("os.environ", WIDTH):
            step(tool, state)
            state["inclusion_criteria"] = ["Adults"]     # what the screeners are told has changed
            step(tool, state)
            tool.lookahead._pool.shutdown(wait=True)    # the first asking of r1 may still be on the pool's threads
        self.assertEqual(screeners.asked.count("r1"), 6, "r1 was asked ahead, then again under the new criteria")

    def test_a_failure_asked_ahead_is_this_steps_failure(self):
        calls = {"n": 0}

        def flaky(record: dict, state: dict) -> ScreeningDecision:
            calls["n"] += 1
            if record["record_key"] == "r1":
                raise RuntimeError("model down")
            return ScreeningDecision(record["record_key"], "include", ["I1"], "human", "fine", "low", "a", "1")
        state, tool = review(3), ScreeningTool([flaky, flaky, flaky])
        with mock.patch.dict("os.environ", WIDTH):
            step(tool, state)
            failed = tool.execute(state, ScreeningAgent(None).choose_action(state))
        self.assertFalse(failed.success)
        self.assertIn("model down", failed.message)


class ArguingScreeners:
    """Screeners that disagree on every record, so each record is argued, and can make the arguments wait."""

    def __init__(self, barrier: threading.Barrier | None = None) -> None:
        self.barrier, self.argued, self.lock = barrier, [], threading.Lock()

    def evaluators(self) -> list:
        outer = self

        class Screener:
            def __init__(self, vote: str) -> None:
                self.vote = vote

            def __call__(self, record: dict, state: dict) -> ScreeningDecision:
                return ScreeningDecision(record["record_key"], self.vote, ["I1"], "human", "fine", "low", self.vote, "1")

            def deliberate(self, record: dict, state: dict, own: dict, peers: list) -> ScreeningDecision:
                with outer.lock:
                    outer.argued.append(record["record_key"])
                if outer.barrier is not None:
                    outer.barrier.wait()
                return ScreeningDecision(record["record_key"], self.vote, ["I1"], "human", "held", "low", self.vote, "1")
        return [Screener("include"), Screener("exclude"), Screener("uncertain")]


class TheArgumentRunsAheadToo(unittest.TestCase):
    def test_three_records_are_argued_at_the_same_time(self):
        """Nine deliberation calls in flight together; one record at a time would leave the barrier waiting."""
        screeners, state = ArguingScreeners(threading.Barrier(9, timeout=BARRIER_SECONDS)), review(3)
        tool = ScreeningTool(screeners.evaluators())
        with mock.patch.dict("os.environ", WIDTH):
            order = [step(tool, state) for _ in range(3)]
        self.assertEqual(order, ["r0", "r1", "r2"])
        for key in order:
            entry = state["screening"][key]
            self.assertIn("deliberation", entry, f"{key} was argued")
            self.assertFalse(entry["deliberation"]["summary"].get("errors"), "no argument timed out waiting for another")
        self.assertEqual(sorted(screeners.argued), sorted(["r0", "r1", "r2"] * 3), "each record argued once")

    def test_the_first_round_is_recorded_as_it_was_whoever_argued_when(self):
        screeners, state = ArguingScreeners(), review(2)
        tool = ScreeningTool(screeners.evaluators())
        with mock.patch.dict("os.environ", WIDTH):
            step(tool, state)
            step(tool, state)
        for key in ("r0", "r1"):
            entry = state["screening"][key]
            self.assertEqual([entry[f"agent_decision_{slot}"]["decision"] for slot in "abc"],
                             ["include", "exclude", "uncertain"])
            self.assertEqual(entry["automated_consensus"]["agreement"], "complete disagreement")


class APauseStopsWhatRunsAhead(unittest.TestCase):
    """Pause let the record in flight finish; the records asked ahead went on posting, and arguing."""

    def test_after_a_halt_nothing_more_is_asked_ahead_until_a_run_resumes(self):
        screeners, state = Screeners(), review(5)
        tool = ScreeningTool(screeners.evaluators())
        with mock.patch.dict("os.environ", WIDTH):
            tool.halt()
            self.assertEqual(step(tool, state), "r0", "the record in flight is still finished")
            self.assertEqual(sorted(screeners.asked), ["r0"] * 3, "nothing asked ahead while halted")
            tool.resume()
            step(tool, state)
            tool.lookahead._pool.shutdown(wait=True)    # r2 and r3 are asked on the pool's threads
        self.assertEqual(sorted(set(screeners.asked)), ["r0", "r1", "r2", "r3"], "ahead again once resumed")

    def test_a_record_asked_ahead_does_not_go_on_to_argue_after_a_halt(self):
        first_round = threading.Event()
        screeners = ArguingScreeners()
        evaluators = screeners.evaluators()
        screener = type(evaluators[0])                  # the three share one class
        plain = screener.__call__

        def waiting(self, record, state):
            if record["record_key"] != "r0":
                first_round.wait(BARRIER_SECONDS)       # held at the model until the halt has happened
            return plain(self, record, state)
        screener.__call__ = waiting
        state, tool = review(3), ScreeningTool(evaluators)
        with mock.patch.dict("os.environ", WIDTH):
            step(tool, state)                           # writes r0, asks r1 and r2 ahead
            tool.halt()
            first_round.set()
            tool.lookahead._pool.shutdown(wait=True)    # let what was with the model finish
        self.assertEqual(sorted(set(screeners.argued)), ["r0"], "r1 and r2 answered but started no argument")
        with mock.patch.dict("os.environ", WIDTH):
            tool.resume()
            self.assertEqual(step(tool, state), "r1")
        self.assertIn("deliberation", state["screening"]["r1"], "assessed again in full on resume")

    def test_pausing_the_phase_halts_the_tools_and_running_again_resumes_them(self):
        from kherad.application.service.controls import halt_lookahead, resume_lookahead

        class Recorder:
            def __init__(self):
                self.calls = []

            def halt(self, forget=False):
                self.calls.append(("halt", forget))

            def resume(self):
                self.calls.append(("resume",))

        recorder = Recorder()
        service = mock.Mock(orchestrator=mock.Mock(tools={"screening": recorder, "other": object()}))
        halt_lookahead(service)
        halt_lookahead(service, forget=True)
        resume_lookahead(service)
        self.assertEqual(recorder.calls, [("halt", False), ("halt", True), ("resume",)])

    def test_writing_a_pause_or_a_stop_halts_and_clearing_it_does_not(self):
        from kherad.application.service import controls
        service = mock.Mock()
        with mock.patch.object(controls, "halt_lookahead") as halted:
            for state_name in ("pause_requested", "stop_requested", "paused", "stopped"):
                controls._write_control(service, {"phase": "ai_screening", "state": state_name}, "x")
            controls._write_control(service, None, "phase_resumed")
        self.assertEqual(halted.call_count, 4)


if __name__ == "__main__":
    unittest.main()
