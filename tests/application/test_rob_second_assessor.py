"""Risk of bias is assessed independently by at least two (Cochrane Handbook ch. 7).

One model's judgement, reviewed only where that same model said it was unsure,
is one opinion. A second assessor on another model judges every domain on its
own; where the two differ, the worse is kept, both are recorded, and the
domain waits for a reviewer.
"""
import tempfile
import unittest
from pathlib import Path

from kherad.agents.reporting.narrative import narrative_report
from kherad.agents.risk_bias import RiskBiasTool
from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.agents.risk_bias.tool import FRAMEWORKS_BY_NAME, RiskBiasAssessment, RiskBiasItem
from kherad.domain.model_slots import resolve_slots
from kherad.infrastructure.llm import LLMSettings
from tests.support.report_review import COUNTS, review
from tests.support.rob2 import LOW, PAIN, PAPER, ByOutcome, reply

OBSERVATIONAL = FRAMEWORKS_BY_NAME["observational"]


def levelled(judgments, model="first"):
    """An assessor that judges each observational domain as given, quoting the paper."""
    def assess(text, framework, report_id, digest, outcome=None):
        items = [RiskBiasItem(d, judgments.get(d, "low"), "Participants", None, "r", "low", "Participants")
                 for d in framework.domains]
        return RiskBiasAssessment(report_id, framework.name, framework.version, items, digest, model_version=model)
    return assess


def run(first, second, framework="observational", declared=()):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "paper.txt"
        path.write_text(PAPER, encoding="utf-8")
        state = {"retrieval": {"r1": {"artifact_path": str(path)}},
                 "review_config": {"synthesis_strategy": {"outcomes": [{"name": n} for n in declared]}}}
        return RiskBiasTool(first, second=second).execute(
            state, type("Action", (), {"input": {"report_id": "r1", "frameworks": [framework]}})())


class TheSecondModel(unittest.TestCase):
    def test_unnamed_it_is_the_first_screening_model_that_differs(self):
        slots = resolve_slots({"models": ["a", "b", "c"], "risk_bias_model": "a"})
        self.assertEqual((slots.risk_bias, slots.risk_bias_second), ("a", "b"))
        self.assertIn("b", slots.all_refs())

    def test_named_it_is_used(self):
        self.assertEqual(resolve_slots({"models": ["a", "b", "c"], "risk_bias_second_model": "c"}).risk_bias_second, "c")

    def test_the_same_model_twice_is_not_a_second_assessor(self):
        self.assertIsNone(resolve_slots({"models": ["a", "a", "a"]}).risk_bias_second)
        self.assertIsNone(resolve_slots({"models": ["a", "b", "c"], "risk_bias_model": "b",
                                         "risk_bias_second_model": "b"}).risk_bias_second)

    def test_the_protocol_saves_it(self):
        from kherad.application.policy import apply_run_settings
        saved = apply_run_settings({}, {"risk_bias_second_model": "openai:gpt-5.5"})
        self.assertEqual(saved["risk_bias_second_model"], "openai:gpt-5.5")


class TwoAssessors(unittest.TestCase):
    def test_where_they_agree_the_judgement_stands(self):
        observation = run(levelled({}), levelled({}, "second"))
        items = observation.result["assessment"]["items"]
        self.assertTrue(all(item["agreement"] is True for item in items))
        self.assertEqual(observation.result["assessment"]["second_assessment"]["model_version"], "second")
        self.assertFalse(observation.result["needs_human"])

    def test_where_they_differ_the_worse_is_kept_and_a_reviewer_is_asked(self):
        observation = run(levelled({"confounding": "low"}), levelled({"confounding": "high"}, "second"))
        item = next(i for i in observation.result["assessment"]["items"] if i["domain"] == "confounding")
        self.assertEqual((item["judgment"], item["agreement"]), ("high", False))
        self.assertEqual(item["judgments"], {"first": "low", "second": "high"})
        self.assertTrue(observation.result["needs_human"])
        self.assertIn("assessors disagree: observational:confounding", observation.uncertainty)

    def test_each_outcome_is_compared_with_the_same_outcome(self):
        none = {"reported": False, "outcome": None, "result": None, "domains": []}
        first = LLMRiskBiasAssessor(LLMSettings(model="m1"), ByOutcome(
            {"mortality": reply(LOW, reported=True, outcome="Mortality"), "pain": none}))
        second = LLMRiskBiasAssessor(LLMSettings(model="m2"), ByOutcome(
            {"mortality": reply(PAIN, reported=True, outcome="Mortality"), "pain": none}))
        observation = run(first, second, "randomized_trials", ["mortality", "pain"])
        (mortality,) = [o for o in observation.result["assessment"]["outcomes"] if o["reported"]]
        measurement = next(i for i in mortality["items"] if i["domain"] == "measurement")
        self.assertEqual((measurement["judgment"], measurement["agreement"]), ("high", False))
        self.assertIn("randomized_trials [mortality]:measurement", observation.uncertainty)

    def test_a_second_model_that_fails_fails_the_step_and_says_which(self):
        def broken(*args, **kwargs):
            raise RuntimeError("down")
        observation = run(levelled({}), broken)
        self.assertFalse(observation.success)
        self.assertEqual(observation.result["failed_evaluators"][0]["slot"], "second")


class TheMethodsSayHowManyJudged(unittest.TestCase):
    def text(self, entry):
        state = review()
        state["risk_of_bias"] = {"10.1/a": entry}
        bias = next(s for s in narrative_report(state, COUNTS, {})["sections"] if s["key"] == "bias")
        return " ".join("".join(r["text"] for r in p) for p in bias["paragraphs"])

    def test_one_assessor_is_said_to_be_one(self):
        text = self.text({"framework": "observational", "items": [{"domain": "confounding", "judgment": "low"}]})
        self.assertIn("judged by one AI assessor, not by two independent assessors", text)

    def test_two_are_said_to_be_two_with_their_disagreements(self):
        text = self.text({"framework": "observational", "second_assessment": {"model_version": "m2"}, "items": [
            {"domain": "confounding", "judgment": "high", "agreement": False}]})
        self.assertIn("judged independently by two AI assessors running different models", text)
        self.assertIn("where they disagreed (1 domain)", text)


if __name__ == "__main__":
    unittest.main()
