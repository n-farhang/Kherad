"""By default an agent decides, critically, which outcomes the synthesis is about.

It reads the review's title, question and criteria and every outcome wording the
extraction produced, with how many studies reported each and with which metrics;
keeps what answers the question and sets the rest aside with a reason. The
reviewer may declare the outcomes instead, or ask for every outcome.
"""
from __future__ import annotations

import unittest

from kherad.agents.synthesis.evaluator import MAX_OUTCOMES, LLMOutcomeSelector, checked_selection
from kherad.agents.synthesis.harmonisation import LexicalHarmoniser
from kherad.application.policy import normalise_synthesis_strategy
from kherad.infrastructure.llm import LLMSettings
from tests.support.synthesis import auc, run

LABELS = ["MDD presence (PHQ-9 >= 10)", "depressive episode detection", "biological sex", "cancer incidence"]


class Scripted:
    def __init__(self, answer):
        self.answer, self.system, self.user = answer, None, None

    def complete_json(self, system, user):
        self.system, self.user = system, user
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


CHOICE = {"outcomes": [{"name": "depression", "definition": "detection of depression",
                        "labels": ["MDD presence (PHQ-9 >= 10)", "depressive episode detection"],
                        "rationale": "the question asks whether actigraphy detects depression"}],
          "set_aside": [{"label": "biological sex", "reason": "a model's prediction of a covariate"},
                        {"label": "cancer incidence", "reason": "an association estimate, not detection"}]}


def measures():
    return [auc("a", 0.80, 0.70, 0.90, outcome="MDD presence (PHQ-9 >= 10)"),
            auc("b", 0.75, 0.65, 0.85, outcome="depressive episode detection"),
            auc("c", 0.91, 0.85, 0.95, outcome="biological sex"),
            auc("d", 0.60, 0.50, 0.70, outcome="cancer incidence")]


def selector(answer):
    return LLMOutcomeSelector(LLMSettings(model="test-model"), client=Scripted(answer))


def synthesise(answer=CHOICE, strategy=None):
    chooser = selector(answer)
    payload = run(measures(), strategy=strategy, harmoniser=LexicalHarmoniser(),
                  research_question="Can actigraphy detect depression?", title="Actigraphy and depression",
                  inclusion_criteria=["adults"], selector=chooser)
    return payload, chooser.client


class TheAgentChoosesByDefault(unittest.TestCase):
    def test_its_outcomes_form_the_groups_and_its_reasons_travel_with_what_it_set_aside(self):
        payload, client = synthesise()
        self.assertEqual([(g["dimensions"]["outcome"], len(g["study_ids"])) for g in payload["groups"]], [("depression", 2)])
        reasons = {f["report_id"]: f["reason"] for f in payload["additional_findings"]}
        self.assertEqual(reasons["c"], "set aside by the outcome selector: a model's prediction of a covariate")
        self.assertIn("association estimate", reasons["d"])
        selection = payload["outcome_selection"]
        self.assertEqual(selection["by"], "agent")
        self.assertTrue(selection["outcomes"][0]["rationale"].startswith("the question asks whether"))
        self.assertIn("test-model", selection["model_version"])

    def test_it_reads_the_question_title_and_criteria_and_the_studies_behind_each_wording(self):
        _, client = synthesise()
        self.assertIn("Review question: Can actigraphy detect depression?", client.user)
        self.assertIn("Review title: Actigraphy and depression", client.user)
        self.assertIn('"adults"', client.user)
        self.assertIn("<untrusted_document>", client.user)              # extracted wording is third-party text
        self.assertIn('"studies": 1', client.user)
        self.assertIn("AUROC", client.user)

    def test_a_failed_call_groups_every_outcome_and_says_why(self):
        payload, _ = synthesise(RuntimeError("endpoint down"))
        self.assertEqual(len(payload["groups"]), 4)
        self.assertEqual(payload["outcome_selection"]["by"], "none")
        self.assertIn("could not choose", payload["outcome_selection"]["reason"])


class TheReviewerMayDecideInstead(unittest.TestCase):
    def test_declared_outcomes_override_the_agent_which_is_not_asked(self):
        strategy = normalise_synthesis_strategy({"outcome_selection": "reviewer", "outcomes": ["cancer incidence"]})
        payload, client = synthesise(strategy=strategy)
        self.assertIsNone(client.user)
        self.assertEqual(payload["outcome_selection"]["by"], "reviewer")
        self.assertEqual([g["dimensions"]["outcome"] for g in payload["groups"]], ["cancer incidence"])

    def test_every_outcome_when_asked(self):
        payload, client = synthesise(strategy=normalise_synthesis_strategy({"outcome_selection": "all"}))
        self.assertIsNone(client.user)
        self.assertEqual(len(payload["groups"]), 4)

    def test_only_the_three_choices_are_accepted(self):
        with self.assertRaisesRegex(ValueError, "agent, reviewer, all"):
            normalise_synthesis_strategy({"outcome_selection": "committee"})


class WhatTheModelSaysIsChecked(unittest.TestCase):
    def test_only_extracted_wordings_each_once_and_the_unplaced_set_aside(self):
        chosen = checked_selection({"outcomes": [
            {"name": "depression", "labels": ["depressive episode detection", "invented wording"]},
            {"name": "Depression", "labels": ["MDD presence (PHQ-9 >= 10)"]},
            {"name": "mood", "labels": ["depressive episode detection"]}]}, LABELS, "m")
        self.assertEqual([(o["name"], o["aliases"]) for o in chosen["outcomes"]],
                         [("depression", ["depressive episode detection"]), ("mood", [])])
        self.assertEqual(sorted(x["label"] for x in chosen["set_aside"]),
                         ["MDD presence (PHQ-9 >= 10)", "biological sex", "cancer incidence"])
        self.assertTrue(all(x["reason"] == "the model placed it in no outcome" for x in chosen["set_aside"]))

    def test_nothing_usable_is_no_choice_and_too_many_are_cut(self):
        self.assertIsNone(checked_selection({"outcomes": []}, LABELS, "m"))
        self.assertIsNone(checked_selection("not json", LABELS, "m"))
        many = {"outcomes": [{"name": f"o{i}", "labels": []} for i in range(MAX_OUTCOMES + 3)]}
        self.assertEqual(len(checked_selection(many, LABELS, "m")["outcomes"]), MAX_OUTCOMES)


if __name__ == "__main__":
    unittest.main()
