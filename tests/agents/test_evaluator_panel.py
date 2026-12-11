"""The three evaluators are asked at once, and nothing else about them changes."""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from kherad.agents.fulltext.tool import EligibilityDecision, Evidence, FullTextEligibilityTool
from kherad.agents.screening.evaluator import complete_criteria
from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.panel import ask_all, first_failure
from kherad.agents.screening.tool import ScreeningTool
from kherad.domain.contracts import Action
from kherad.domain.state.keys import StateKey
from kherad.infrastructure.llm import LLMRefusedError

#: Three callers must all arrive before any is released. Sequential calls
#: would leave the first waiting for the others forever, so the timeout is
#: what turns "they ran one after another" into a test failure.
BARRIER_SECONDS = 5


class PanelTests(unittest.TestCase):
    def test_all_three_are_called_at_the_same_time(self):
        barrier = threading.Barrier(3, timeout=BARRIER_SECONDS)

        def evaluator(name):
            def call(*_):
                barrier.wait()
                return name
            return call
        outcomes = ask_all([evaluator("a"), evaluator("b"), evaluator("c")], lambda e, _: e())
        self.assertEqual(outcomes, [("a", None), ("b", None), ("c", None)])

    def test_results_keep_evaluator_order_whatever_order_they_finish_in(self):
        release = [threading.Event() for _ in range(3)]

        def evaluator(position):
            def call(*_):
                release[position].wait(BARRIER_SECONDS)
                return position
            return call
        # The last evaluator finishes first, the first last.
        threading.Timer(0.05, release[2].set).start()
        threading.Timer(0.10, release[1].set).start()
        threading.Timer(0.15, release[0].set).start()
        outcomes = ask_all([evaluator(0), evaluator(1), evaluator(2)], lambda e, _: e())
        self.assertEqual([r for r, _ in outcomes], [0, 1, 2])

    def test_one_failure_is_returned_beside_the_others_not_raised(self):
        def boom(*_):
            raise RuntimeError("model down")
        outcomes = ask_all([lambda *_: "a", boom, lambda *_: "c"], lambda e, _: e())
        self.assertEqual(outcomes[0], ("a", None))
        self.assertIsNone(outcomes[1][0])
        self.assertIsInstance(outcomes[1][1], RuntimeError)
        self.assertEqual(outcomes[2], ("c", None))
        self.assertIs(first_failure(outcomes), outcomes[1][1])
        self.assertIsNone(first_failure([("a", None)]))

    def test_the_position_is_passed_so_deliberation_can_find_its_own_brief(self):
        outcomes = ask_all(["x", "y", "z"], lambda e, position: f"{e}{position}")
        self.assertEqual([r for r, _ in outcomes], ["x0", "y1", "z2"])


class ScreeningRunsThePanelTests(unittest.TestCase):
    record = {"record_key": "r", "title": "study", "abstract": "human outcome"}
    action = Action("s", "t", {"record_key": "r", "record": record})

    def _evaluator(self, name, barrier, vote="include"):
        def call(record, state):
            barrier.wait()
            return ScreeningDecision("r", vote, ["I1"], "human", "fine", "low", name, "1")
        return call

    def test_the_three_screeners_are_asked_at_once_and_recorded_in_order(self):
        barrier = threading.Barrier(3, timeout=BARRIER_SECONDS)
        tool = ScreeningTool([self._evaluator(n, barrier) for n in "abc"])
        payload = tool.execute({}, self.action).result["decision"]
        self.assertEqual([payload[f"agent_decision_{k}"]["agent"] for k in "abc"], ["a", "b", "c"])

    def test_a_failed_screener_is_still_a_retryable_tool_failure(self):
        def boom(record, state):
            raise RuntimeError("model down")
        tool = ScreeningTool([self._evaluator("a", threading.Barrier(1)), boom, self._evaluator("c", threading.Barrier(1))])
        observation = tool.execute({}, self.action)
        self.assertFalse(observation.success)
        self.assertTrue(observation.retryable)
        self.assertIn("model down", observation.message)

    def test_one_refusal_leaves_the_record_to_a_person_and_screening_goes_on(self):
        def refuses(record, state):
            raise LLMRefusedError("m declined to answer (bio); nothing was recorded for this call")
        tool = ScreeningTool([self._evaluator("a", threading.Barrier(1)), refuses, self._evaluator("c", threading.Barrier(1))],
                             human_required=False)
        observation = tool.execute({}, self.action)
        self.assertTrue(observation.success, "a refusal does not block the review")
        entry = observation.result["decision"]
        self.assertIn("declined to answer (bio)", entry["assessment_set_aside"])
        self.assertEqual([entry[f"agent_decision_{k}"] for k in "abc"], [None, None, None], "two votes are not the panel's")
        self.assertNotIn(StateKey.AUTOMATED_FINAL_DECISION, entry, "no model judged it, so nothing excluded it")

    def test_a_refused_follow_up_is_a_refusal_and_not_a_failed_follow_up(self):
        client = mock.Mock()
        client.complete_json.side_effect = LLMRefusedError("declined")
        with self.assertRaises(LLMRefusedError):
            complete_criteria(client, "sys", "user", {"criteria": []}, ["I1"], "record")


class FullTextRunsThePanelTests(unittest.TestCase):
    DOC = "Participants were 120 adults aged 40-69 wearing a wrist accelerometer. " * 10

    def test_the_three_assessors_are_asked_at_once(self):
        barrier = threading.Barrier(3, timeout=BARRIER_SECONDS)

        def assessor(document, criteria, report_id, digest):
            barrier.wait()
            return EligibilityDecision(report_id, "include", list(criteria), [Evidence("C0", "120 adults", "120 adults")],
                                       "r", "low", None, digest)
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "10.1000_x.txt"; txt.write_text(self.DOC, encoding="utf-8")
            state = {"retrieval": {"10.1000/x": {"artifact_path": str(txt), "available": True}}, "records": {"10.1000/x": {}},
                     "fulltext_eligibility": {}, "screening": {"10.1000/x": {"human_final_decision": {"decision": "include"}}},
                     "review_config": {}, "prisma": {}}
            tool = FullTextEligibilityTool(evaluator=[assessor] * 3)
            obs = tool.execute(state, Action("assess_fulltext_eligibility", "fulltext_eligibility",
                                             {"report_id": "10.1000/x", "criteria": ["adults"]}))
        self.assertTrue(obs.success, obs.message)
        self.assertEqual(obs.result["decision"]["automated_consensus"]["agreement"], "3/3 agreement")

    def test_one_refusal_sets_the_report_aside_for_a_person_and_full_text_goes_on(self):
        def assessor(document, criteria, report_id, digest):
            return EligibilityDecision(report_id, "include", list(criteria), [Evidence("C0", "120 adults", "120 adults")],
                                       "r", "low", None, digest)

        def refuses(document, criteria, report_id, digest):
            raise LLMRefusedError("m declined to answer (bio); nothing was recorded for this call")
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "10.1000_x.txt"; txt.write_text(self.DOC, encoding="utf-8")
            state = {"retrieval": {"10.1000/x": {"artifact_path": str(txt), "available": True}}, "records": {"10.1000/x": {}},
                     "fulltext_eligibility": {}, "screening": {"10.1000/x": {"human_final_decision": {"decision": "include"}}},
                     "review_config": {}, "prisma": {}}
            tool = FullTextEligibilityTool(evaluator=[assessor, refuses, assessor], human_required=False)
            obs = tool.execute(state, Action("assess_fulltext_eligibility", "fulltext_eligibility",
                                             {"report_id": "10.1000/x", "criteria": ["adults"]}))
        self.assertTrue(obs.success, "a refusal does not stop the phase")
        entry = obs.result["decision"]
        self.assertIn("declined to answer (bio)", entry["assessment_set_aside"])
        self.assertEqual([entry[f"agent_decision_{k}"] for k in "abc"], [None, None, None], "two votes are not the panel's")
        self.assertNotIn(StateKey.AUTOMATED_FINAL_DECISION, entry, "no model judged it, so nothing excluded it")
        self.assertTrue(obs.result["needs_human"], "with no votes, only a person can decide it")



class AnExternalModelIsAskedOneCallAtATime(unittest.TestCase):
    """Two slots on one external model take turns; other models, and the local endpoint, run together."""

    def setUp(self):
        from unittest import mock

        from kherad.agents.screening import panel as panel_module
        # A fresh set of gates each test, sized by this test, never by the environment.
        patches = [mock.patch.object(panel_module, "_GATES", {}),
                   mock.patch.dict("os.environ", {"KHERAD_EXTERNAL_CONCURRENCY": "1"})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def evaluator(ref, provider, body):
        from types import SimpleNamespace

        class Evaluator:
            settings = SimpleNamespace(provider=provider, ref=ref, timeout=5)

            def __call__(self):
                return body()
        return Evaluator()

    def test_two_slots_on_one_external_model_never_overlap(self):
        live, most, lock = [0], [0], threading.Lock()

        def body():
            import time
            with lock:
                live[0] += 1
                most[0] = max(most[0], live[0])
            time.sleep(0.05)
            with lock:
                live[0] -= 1
            return "ok"
        panel = [self.evaluator("9router:oc/m", "9router", body) for _ in range(3)]
        self.assertEqual([o for o, _ in ask_all(panel, lambda e, _: e())], ["ok"] * 3)
        self.assertEqual(most[0], 1)

    def test_different_external_models_and_the_local_endpoint_run_together(self):
        barrier = threading.Barrier(3, timeout=BARRIER_SECONDS)
        panel = [self.evaluator("local-model", "local", barrier.wait),
                 self.evaluator("9router:oc/a", "9router", barrier.wait),
                 self.evaluator("9router:oc/b", "9router", barrier.wait)]
        outcomes = ask_all(panel, lambda e, _: e())
        self.assertTrue(all(exc is None for _, exc in outcomes), "all three were in flight at once")

    def test_a_call_that_never_finishes_does_not_hold_the_next_one_forever(self):
        from types import SimpleNamespace

        from kherad.agents.screening.panel import provider_gate
        waiting = SimpleNamespace(settings=SimpleNamespace(provider="openai", ref="openai:x", timeout=0.2))
        with provider_gate(waiting):                      # another call holds the turn
            outcomes = ask_all([waiting], lambda e, _: "never")
        self.assertIsInstance(outcomes[0][1], TimeoutError)
        self.assertIn("openai:x's turn", str(outcomes[0][1]))

    def test_the_limit_is_the_deployments_to_raise(self):
        from unittest import mock

        from kherad.agents.screening import panel as panel_module
        barrier = threading.Barrier(3, timeout=BARRIER_SECONDS)
        with mock.patch.dict("os.environ", {"KHERAD_EXTERNAL_CONCURRENCY": "3"}):
            outcomes = ask_all([self.evaluator("anthropic:m", "anthropic", barrier.wait) for _ in range(3)],
                               lambda e, _: e())
        self.assertTrue(all(exc is None for _, exc in outcomes))
        # A value that is not a number is refused by name, not replaced by the default in silence.
        with mock.patch.dict("os.environ", {"KHERAD_EXTERNAL_CONCURRENCY": "nonsense"}), \
                self.assertRaises(ValueError) as refused:
            panel_module.external_concurrency()
        self.assertIn("KHERAD_EXTERNAL_CONCURRENCY", str(refused.exception))
        with mock.patch.dict("os.environ", {"KHERAD_EXTERNAL_CONCURRENCY": "0"}):
            self.assertEqual(panel_module.external_concurrency(), 1, "never fewer than one call at a time")


if __name__ == "__main__":
    unittest.main()
