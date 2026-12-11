"""QUADAS-2 as the published tool: its questions answered, its level by one fixed rule, its applicability apart."""
from __future__ import annotations

import unittest

from kherad.agents.risk_bias import quadas2
from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.agents.risk_bias.tool import FRAMEWORKS_BY_NAME, RiskBiasTool, applicable_frameworks
from kherad.domain.contracts import Action
from kherad.infrastructure.llm import LLMSettings

QUADAS = FRAMEWORKS_BY_NAME["diagnostic_prediction"]
PAPER = ("Consecutive patients presenting with chest pain were enrolled. Radiologists read the index test "
         "blinded to the angiography result. A threshold of 50% stenosis was specified in the protocol. "
         "All patients underwent invasive angiography within 7 days. Twelve patients were excluded from analysis.")


class Client:
    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.system = self.user = ""

    def complete_json(self, system: str, user: str) -> dict:
        self.system, self.user = system, user
        return self.answer


def yes(quote: str | None) -> dict:
    return {"answer": "yes", "quote": quote}


ANSWER = {"domains": [
    {"domain": "patient_selection", "answers": {"1.1": yes("Consecutive patients presenting with chest pain were enrolled"),
                                                "1.2": yes("Consecutive patients presenting with chest pain were enrolled"),
                                                "1.3": yes("Consecutive patients presenting with chest pain were enrolled")}},
    {"domain": "index_test", "answers": {"2.1": yes("blinded to the angiography result"), "2.2": yes(None)}},
    {"domain": "reference_standard", "answers": {"3.1": yes("All patients underwent invasive angiography"),
                                                 "3.2": {"answer": "unclear", "quote": None}}},
    {"domain": "flow_timing", "answers": {"4.1": yes("within 7 days"), "4.2": yes("All patients underwent invasive angiography"),
                                          "4.3": yes("All patients underwent invasive angiography"),
                                          "4.4": {"answer": "no", "quote": "Twelve patients were excluded from analysis"}}}],
    "applicability": [
        {"domain": "applicability_patient_selection", "judgment": "low", "evidence_span": "patients presenting with chest pain"},
        {"domain": "applicability_index_test", "judgment": "high", "evidence_span": "a passage the paper does not print"},
        {"domain": "applicability_reference_standard", "judgment": "some_concerns", "evidence_span": "invasive angiography"}]}


class Rule(unittest.TestCase):
    def test_all_yes_is_low_any_no_is_high_and_anything_else_is_unclear(self) -> None:
        self.assertEqual(quadas2.judge("patient_selection", {"1.1": "yes", "1.2": "yes", "1.3": "yes"}), "low")
        self.assertEqual(quadas2.judge("patient_selection", {"1.1": "yes", "1.2": "no", "1.3": "unclear"}), "high")
        self.assertEqual(quadas2.judge("patient_selection", {"1.1": "yes", "1.2": "unclear", "1.3": "yes"}), "unclear")
        self.assertEqual(quadas2.judge("patient_selection", {"1.1": "yes"}), "unclear", "an unanswered question is unclear")

    def test_only_the_threshold_question_may_be_not_applicable(self) -> None:
        self.assertEqual(quadas2.judge("index_test", {"2.1": "yes", "2.2": "na"}), "low")
        self.assertEqual(quadas2.judge("reference_standard", {"3.1": "yes", "3.2": "na"}), "unclear")

    def test_answers_are_read_however_they_are_spelled(self) -> None:
        self.assertEqual([quadas2.answer(value) for value in ("Yes", "N", "U", "n/a", None, "maybe")],
                         ["yes", "no", "unclear", "na", "unclear", "unclear"])
        self.assertTrue(quadas2.unreadable("maybe"))
        self.assertFalse(quadas2.unreadable(None))

    def test_a_check_may_raise_a_level_and_never_lower_it(self) -> None:
        answers = {"1.1": "yes", "1.2": "yes", "1.3": "yes"}
        self.assertEqual(quadas2.judge_checked("patient_selection", answers, {"1.2"}), "unclear")
        self.assertEqual(quadas2.judge_checked("patient_selection", {**answers, "1.3": "no"}, {"1.3"}), "high")


class Catalogue(unittest.TestCase):
    def test_it_is_the_published_tool_on_its_own_levels(self) -> None:
        self.assertFalse(QUADAS.adapted)
        self.assertEqual((QUADAS.instrument, QUADAS.version, QUADAS.short_name), ("QUADAS-2", "2.0", "QUADAS-2"))
        self.assertEqual(QUADAS.levels, ("low", "high", "unclear"))
        self.assertEqual(QUADAS.domains, ("patient_selection", "index_test", "reference_standard", "flow_timing"))
        self.assertEqual([f.name for f in applicable_frameworks("diagnostic accuracy study")], ["diagnostic_prediction"])


class Assessor(unittest.TestCase):
    def test_the_questions_are_asked_and_the_level_is_the_rules(self) -> None:
        client = Client(ANSWER)
        result = LLMRiskBiasAssessor(LLMSettings(model="m"), client)(PAPER, QUADAS, "r1", "h",
                                                                     question="CT angiography for coronary stenosis")
        self.assertIn("1.1 Was a consecutive or random sample of patients enrolled?", client.user)
        self.assertIn("Review question: CT angiography for coronary stenosis", client.user)
        self.assertIn("Do not give a risk-of-bias level", client.system)
        self.assertEqual({item.domain: item.judgment for item in result.items},
                         {"patient_selection": "low", "index_test": "low", "reference_standard": "unclear", "flow_timing": "high"})
        self.assertEqual([item.domain for item in result.applicability], list(quadas2.APPLICABILITY))
        self.assertEqual(result.applicability[2].judgment, "unclear", "QUADAS-2 has no 'some concerns'")
        self.assertTrue(result.model_version.endswith("+quadas2-v1"))

    def test_without_a_review_question_the_assessor_is_told_so(self) -> None:
        client = Client({"domains": []})
        result = LLMRiskBiasAssessor(LLMSettings(model="m"), client)(PAPER, QUADAS, "r1", "h")
        self.assertIn("No review question was given", client.user)
        self.assertEqual({item.judgment for item in result.items}, {"unclear"})


class Tool(unittest.TestCase):
    def assessed(self) -> dict:
        import tempfile
        from pathlib import Path
        folder = tempfile.mkdtemp()
        path = Path(folder) / "paper.txt"
        path.write_text(PAPER, encoding="utf-8")
        client = Client(ANSWER)
        self.client = client
        tool = RiskBiasTool(LLMRiskBiasAssessor(LLMSettings(model="m"), client))
        state = {"retrieval": {"r1": {"artifact_path": str(path), "available": True}},
                 "review_config": {"research_question": "CT angiography for coronary stenosis"}}
        observation = tool.execute(state, Action("assess_risk_of_bias", "risk_of_bias_assessment",
                                                 {"report_id": "r1", "frameworks": ["diagnostic_prediction"]}))
        self.assertTrue(observation.success, observation.message)
        self.uncertainty = observation.uncertainty or ""
        return observation.result["assessment"]

    def test_a_yes_with_no_quote_is_not_a_yes(self) -> None:
        stored = self.assessed()
        levels = {item["domain"]: item["judgment"] for item in stored["items"]}
        self.assertEqual(levels, {"patient_selection": "low", "index_test": "unclear", "reference_standard": "unclear",
                                  "flow_timing": "high"})
        index = next(item for item in stored["items"] if item["domain"] == "index_test")
        self.assertEqual((index["signalling"]["2.2"]["answer"], index["signalling"]["2.2"]["check"]), ("yes", "a yes not quoted"))
        self.assertIn("diagnostic_prediction:index_test 2.2", self.uncertainty)

    def test_the_review_question_reaches_the_assessor_and_applicability_is_kept_apart(self) -> None:
        stored = self.assessed()
        self.assertIn("Review question: CT angiography for coronary stenosis", self.client.user)
        self.assertEqual([item["domain"] for item in stored["items"]], list(quadas2.QUESTIONS))
        concerns = {item["domain"]: item["judgment"] for item in stored["applicability"]}
        self.assertEqual(concerns, {"applicability_patient_selection": "low", "applicability_index_test": "high",
                                    "applicability_reference_standard": "unclear"})
        self.assertFalse(stored["applicability"][1]["verification"]["valid"], "its quote is not in the paper")

    def test_another_instruments_assessment_holds_no_applicability(self) -> None:
        from kherad.agents.risk_bias.tool import RiskBiasAssessment, RiskBiasItem, _checked
        other = RiskBiasAssessment("r1", "observational", "1.0", [RiskBiasItem("confounding", "low", None, None, "", "low")], "h")
        self.assertNotIn("applicability", _checked(other, PAPER, []))


if __name__ == "__main__":
    unittest.main()
