"""The risk-of-bias review's remaining findings: unclear studies kept, diffuse concerns, 2.3, unreadable answers."""
import tempfile
import unittest
from pathlib import Path

from kherad.agents.risk_bias import RiskBiasTool, rob2
from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.domain.derivations.workflow import derive_workflow
from kherad.infrastructure.llm import LLMSettings
from tests.support.synthesis import auc, group, run

PAPER = "Allocation was by computer. Analysis was by intention to treat."


class Recording:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def complete_json(self, system, user):
        self.sent.append((system, user))
        return self.answer


def assess(domains, design=None):
    client = Recording({"reported": True, "domains": [
        {"domain": d, "uncertainty": "low", "rationale": "r", "answers": a} for d, a in domains.items()]})
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "paper.txt"
        path.write_text(PAPER, encoding="utf-8")
        observation = RiskBiasTool(LLMRiskBiasAssessor(LLMSettings(model="m"), client)).execute(
            {"retrieval": {"r1": {"artifact_path": str(path)}}},
            type("Action", (), {"input": {"report_id": "r1", "frameworks": ["randomized_trials"],
                                          **({"study_design": design} if design else {})}})())
    return observation, client


def quoted(answer, quote=None):
    return {"answer": answer, "quote": quote}


SOME = {"randomization": {"1.1": quoted("Y", "Allocation was by computer"), "1.2": quoted("NI"), "1.3": quoted("N")},
        "reporting": {"5.1": quoted("NI"), "5.2": quoted("N"), "5.3": quoted("N")}}


class UnclearStudiesKeptAreNamed(unittest.TestCase):
    def test_in_the_excluding_high_risk_analysis(self):
        measures = [auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), auc("c", 0.75, 0.7, 0.8)]
        payload = run(measures, risk_of_bias={
            "b": {"framework": "observational", "items": [{"domain": "confounding", "judgment": "high"}]},
            "c": {"framework": "observational", "items": [{"domain": "confounding", "judgment": "unclear"}]}})
        excluded = group(payload, "auroc")["analysis"]["sensitivity"]["excluding_high_risk_of_bias"]["observational"]
        self.assertEqual((excluded["left_out"], excluded["unclear_kept"]), (["b"], ["c"]))


class SomeConcernsInSeveralDomains(unittest.TestCase):
    def test_are_put_to_a_reviewer_and_named(self):
        observation, _ = assess(SOME)
        assessed = observation.result["assessment"]
        self.assertEqual(assessed["multiple_some_concerns"], ["randomization", "reporting"])
        self.assertTrue(observation.result["needs_human"])
        self.assertIn("whether some concerns in several domains make the result high", observation.uncertainty)
        stage = next(s for s in derive_workflow({"risk_of_bias": {"r1": assessed}}, [])["stages"]
                     if s["key"] == "risk_of_bias")
        self.assertTrue(any("some concerns in several domains" in w for w in stage["warnings"]))

    def test_one_domain_with_some_concerns_is_not(self):
        observation, _ = assess({"randomization": SOME["randomization"]})
        self.assertNotIn("multiple_some_concerns", observation.result["assessment"])


class Question2_3(unittest.TestCase):
    def test_is_asked_in_the_guidances_words(self):
        _, client = assess({})
        user = client.sent[0][1]
        self.assertIn("Y/PY only when there is evidence, or strong reason to believe", user)
        self.assertIn("NI may be right, because trialists do not always report", user)
        self.assertNotIn("N/PN when the report describes the conduct of the trial", user)


class AnAnswerThatIsNotOne(unittest.TestCase):
    def test_a_punctuated_answer_is_read(self):
        self.assertEqual([rob2.answer(v) for v in ("Yes.", "PY (probably yes)", "N/A")], ["Y", "PY", "NA"])

    def test_an_unreadable_answer_is_flagged_not_silently_no_information(self):
        observation, _ = assess({"reporting": {"5.1": quoted("NI"), "5.2": quoted("maybe"), "5.3": quoted(True)}})
        answers = observation.result["assessment"]["items"][-1]["signalling"]
        self.assertEqual((answers["5.2"]["answer"], answers["5.2"]["verified"]), ("NI", False))
        self.assertIn("'maybe' is not one of Y, PY, PN, N, NI, NA", answers["5.2"]["check"])
        self.assertIn("'True'", answers["5.3"]["check"])
        self.assertTrue(observation.result["needs_human"])

    def test_not_applicable_where_the_question_is_owed_is_flagged(self):
        self.assertEqual(rob2.misplaced_na({"2.1": "Y", "2.2": "N", "2.3": "NA"}), {"2.3"})
        self.assertEqual(rob2.misplaced_na({"2.1": "N", "2.2": "N", "2.3": "NA"}), set(), "its condition is not met")
        self.assertEqual(rob2.misplaced_na({"1.1": "NA"}), {"1.1"}, "an unconditional question is always asked")
        self.assertEqual(rob2.misplaced_na({"2.1a": "N", "2.1b": "NA"}, rob2.CLUSTER), set())
        self.assertEqual(rob2.misplaced_na({"2.1a": "Y", "2.1b": "NA"}, rob2.CLUSTER), {"2.1b"})
        observation, _ = assess({"deviations": {"2.1": quoted("Y"), "2.2": quoted("N"), "2.3": quoted("NA"),
                                                "2.6": quoted("Y", "Analysis was by intention to treat")}})
        answer = observation.result["assessment"]["items"][1]["signalling"]["2.3"]
        self.assertEqual(answer["check"], "answered not applicable, but the earlier answers say it is to be answered")


if __name__ == "__main__":
    unittest.main()
