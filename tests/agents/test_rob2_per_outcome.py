"""RoB 2 judges a result, so each of the review's outcomes is assessed apart.

Domains 3 to 5 are an outcome's own: a trial can have complete, blinded
mortality data and an unblinded, half-missing pain score. Assessing the
trial's primary outcome and reading that judgement for every pooled outcome
said nothing true about the others (Cochrane Handbook ch. 8; MECIR C52).
"""
import tempfile
import unittest
from pathlib import Path

from kherad.agents.risk_bias import RiskBiasTool
from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.agents.synthesis.risk import by_outcome, for_outcome, risk_by_framework
from kherad.agents.synthesis.tables import risk_of_bias_tables
from kherad.infrastructure.llm import LLMSettings
from tests.support.rob2 import LOW, PAIN, PAPER, ByOutcome, reply


def assess(replies, declared):
    client = ByOutcome(replies)
    assessor = LLMRiskBiasAssessor(LLMSettings(model="m"), client)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "paper.txt"
        path.write_text(PAPER, encoding="utf-8")
        state = {"retrieval": {"r1": {"artifact_path": str(path)}},
                 "review_config": {"synthesis_strategy": {"outcomes": [{"name": n} for n in declared]}}}
        observation = RiskBiasTool(assessor).execute(
            state, type("Action", (), {"input": {"report_id": "r1", "frameworks": ["randomized_trials"]}})())
    return observation.result["assessment"]["assessments"]["randomized_trials"], client.asked


class EachDeclaredOutcomeIsAssessedApart(unittest.TestCase):
    def setUp(self):
        self.assessed, self.asked = assess({
            "mortality": reply(LOW, reported=True, outcome="Mortality at 90 days", result="12 of 100 versus 20 of 100"),
            "pain": reply(PAIN, reported=True, outcome="Pain", result="pain scores"),
            "quality of life": {"reported": False, "outcome": None, "result": None, "domains": []}},
            ["mortality", "pain", "quality of life"])

    def test_each_outcome_has_its_own_judgements(self):
        self.assertEqual(self.asked, ["mortality", "pain", "quality of life"])
        outcomes = {o["review_outcome"]: o for o in self.assessed["outcomes"]}
        self.assertFalse(outcomes["quality of life"]["reported"])
        judged = {name: {i["domain"]: i["judgment"] for i in o["items"]} for name, o in outcomes.items() if o["reported"]}
        self.assertEqual(judged["mortality"]["measurement"], "low")
        self.assertEqual(judged["pain"]["measurement"], "high")
        self.assertEqual(judged["pain"]["missing_outcome"], "high")
        self.assertEqual(outcomes["mortality"]["result"], "12 of 100 versus 20 of 100")
        self.assertTrue(outcomes["mortality"]["result_verified"])

    def test_the_reports_row_is_each_domains_worst_and_says_which_outcome(self):
        items = {i["domain"]: i for i in self.assessed["items"]}
        self.assertEqual((items["measurement"]["judgment"], items["measurement"]["outcome"]), ("high", "pain"))
        self.assertEqual(items["randomization"]["judgment"], "low")

    def test_a_synthesis_of_one_outcome_reads_that_outcomes_judgement(self):
        entries = {"r1": {"framework": "randomized_trials", "assessments": {"randomized_trials": self.assessed}}}
        risk, outcomes = risk_by_framework(entries), by_outcome(entries)
        self.assertEqual(risk["randomized_trials"]["r1"], "high", "the report, read whole, is its worst")
        # Mortality: some concerns, for no pre-specified plan (5.1 NI); pain: high.
        self.assertEqual(for_outcome(risk, outcomes, "mortality")["randomized_trials"]["r1"], "some_concerns")
        self.assertEqual(for_outcome(risk, outcomes, "pain")["randomized_trials"]["r1"], "high")
        self.assertEqual(for_outcome(risk, outcomes, "quality of life")["randomized_trials"]["r1"], "high",
                         "an outcome it was not judged for falls back on the report")

    def test_a_reviewers_adjudication_stands_for_every_outcome(self):
        adjudicated = {**self.assessed, "final_adjudication": {"overall_judgment": "some_concerns", "reviewer": "r"}}
        entries = {"r1": {"framework": "randomized_trials", "assessments": {"randomized_trials": adjudicated}}}
        view = for_outcome(risk_by_framework(entries), by_outcome(entries), "mortality")
        self.assertEqual(view["randomized_trials"]["r1"], "some_concerns")

    def test_the_table_has_a_row_per_outcome_judged(self):
        state = {"risk_of_bias": {"r1": {"framework": "randomized_trials",
                                         "assessments": {"randomized_trials": self.assessed}}}}
        (table,) = risk_of_bias_tables(state)
        self.assertIn("outcome", [c["key"] for c in table["columns"]])
        rows = {r["id"]: r["values"] for r in table["rows"]}
        self.assertEqual(set(rows), {"r1 — mortality", "r1 — pain"})
        self.assertEqual(rows["r1 — mortality"]["outcome"], "mortality (reported as Mortality at 90 days)")
        self.assertEqual((rows["r1 — mortality"]["overall"], rows["r1 — pain"]["overall"]), ("some_concerns", "high"))


class WithoutDeclaredOutcomes(unittest.TestCase):
    def test_the_primary_outcome_is_assessed_and_named(self):
        assessed, asked = assess({None: reply(LOW, reported=True, outcome="Mortality at 90 days",
                                              result="12 of 100 versus 20 of 100")}, [])
        self.assertEqual(asked, [None])
        self.assertEqual((assessed["outcome"], assessed["result_verified"]), ("Mortality at 90 days", True))
        self.assertNotIn("outcomes", assessed)

    def test_the_primary_outcome_is_never_read_as_not_reported(self):
        # A model that answers "reported": false about the trial's own primary outcome left an
        # assessment with no domains and no reviewer asked (MedSR review 78, PMID 28070179).
        assessed, _ = assess({None: reply(LOW, reported=False, outcome="Mortality")}, [])
        self.assertEqual(len(assessed["items"]), 5)
        self.assertTrue(assessed["reported"])

    def test_a_trial_reporting_none_of_them_is_assessed_for_its_primary_outcome(self):
        none = {"reported": False, "outcome": None, "result": None, "domains": []}
        assessed, asked = assess({"pain": none, None: reply(LOW, reported=True, outcome="Mortality")}, ["pain"])
        self.assertEqual(asked, ["pain", None])
        self.assertEqual(assessed["outcome"], "Mortality")
        self.assertEqual([o["reported"] for o in assessed["outcomes"]], [False])


if __name__ == "__main__":
    unittest.main()
