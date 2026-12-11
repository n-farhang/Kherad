"""Every screener judges the whole protocol, read with the review's own glossary.

Measured on the reviews under data/: about one agent answer in fourteen judged
the inclusion criteria, found one unmet, and stopped, never reading the
exclusions. Most of those still excluded correctly; the rest came out
uncertain for want of judgements they were never asked to finish. An answer
that leaves criteria out is now asked for them, once, and the glossary the
protocol gives is shown to every screener and full-text assessor.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext.evaluator import LLMEligibilityEvaluator, protocol_block
from kherad.agents.screening.evaluator import LLMScreeningEvaluator, screening_block
from kherad.domain.config import normalise_glossary
from kherad.domain.eligibility import unjudged, with_judgements
from kherad.infrastructure.llm import LLMSettings

PROTOCOL = {"review_config": {"research_question": "Does actigraphy predict disease?",
                              "inclusion_criteria": ["Adults", "Wearable actigraphy"],
                              "exclusion_criteria": ["Animal studies", "Conference abstracts"],
                              "glossary": ["Actigraphy: wrist-worn accelerometry, 24 hours or more"]}}
RECORD = {"record_key": "r1", "title": "Actigraphy in adults",
          "abstract": "We studied adults wearing wrist actigraphy for seven days in a cohort of patients."}


class Scripted:
    """A model client that answers from a script and keeps what it was asked."""
    last_usage = None

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def complete_json(self, system, user):
        self.asked.append(user)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def judged(*pairs):
    return {"criteria": [{"id": key, "judgement": value, "quote": "adults wearing wrist actigraphy" if value in ("met", "not_met") else None,
                          "analysis": "x"} for key, value in pairs], "rationale": "r", "uncertainty": "low"}


class Rules(unittest.TestCase):
    def test_unjudged_names_what_an_answer_left_out_in_protocol_order(self):
        self.assertEqual(unjudged(judged(("I1", "met"), ("E2", "not_met")), ["I1", "I2", "E1", "E2"]), ["I2", "E1"])
        self.assertEqual(unjudged({"decision": "include"}, ["I1"]), ["I1"], "no list at all leaves everything out")
        self.assertEqual(unjudged(judged(("i1", "met")), ["I1"]), [], "ids are read as the screener wrote them")

    def test_with_judgements_adds_only_what_was_missing_and_replaces_nothing(self):
        first = judged(("I1", "met"))
        merged = with_judgements(first, judged(("I1", "not_met"), ("E1", "not_met"), ("E9", "met")), ["E1"])
        self.assertEqual([(c["id"], c["judgement"]) for c in merged["criteria"]], [("I1", "met"), ("E1", "not_met")])
        self.assertIs(with_judgements(first, {"criteria": []}, ["E1"]), first)

    def test_the_glossary_is_lines_bounded_and_never_cut(self):
        self.assertEqual(normalise_glossary("  PA:  physical   activity \n\n HR: heart rate"),
                         ["PA: physical activity", "HR: heart rate"])
        self.assertEqual(normalise_glossary(None), [])
        for bad in (["x" * 401], ["t"] * 41, {"PA": "physical activity"}):
            with self.assertRaises(ValueError):
                normalise_glossary(bad)


class ScreenersFinishTheProtocol(unittest.TestCase):
    settings = LLMSettings(model="m")

    def test_a_screener_that_stopped_early_is_asked_for_the_rest(self):
        client = Scripted(judged(("I1", "met"), ("I2", "unclear")),
                          judged(("E1", "not_met"), ("E2", "not_met")))
        decision = LLMScreeningEvaluator(self.settings, client)(RECORD, PROTOCOL)
        self.assertEqual(len(client.asked), 2)
        self.assertIn("left these out: E1, E2", client.asked[1])
        self.assertEqual([j["id"] for j in decision.criterion_judgements], ["I1", "I2", "E1", "E2"])

    def test_the_finished_answer_decides_where_the_partial_one_could_not(self):
        partial = judged(("I1", "met"), ("I2", "met"))      # says nothing about the exclusions
        client = Scripted(partial, judged(("E1", "met"), ("E2", "not_met")))
        decision = LLMScreeningEvaluator(self.settings, client)(RECORD, PROTOCOL)
        self.assertEqual(decision.decision, "exclude", "an exclusion the screener never read would have been missed")

    def test_a_complete_answer_costs_no_second_call_and_a_failed_follow_up_changes_nothing(self):
        client = Scripted(judged(("I1", "met"), ("I2", "met"), ("E1", "not_met"), ("E2", "not_met")))
        LLMScreeningEvaluator(self.settings, client)(RECORD, PROTOCOL)
        self.assertEqual(len(client.asked), 1)
        client = Scripted(judged(("I1", "not_met")), RuntimeError("the endpoint went away"))
        decision = LLMScreeningEvaluator(self.settings, client)(RECORD, PROTOCOL)
        self.assertEqual(decision.decision, "exclude")
        self.assertEqual([j["id"] for j in decision.criterion_judgements], ["I1"])

    def test_the_full_text_assessor_is_asked_for_the_rest_too(self):
        client = Scripted(judged(("I1", "met"), ("I2", "met")), judged(("E1", "not_met"), ("E2", "not_met")))
        protocol = {"research_question": "q", "inclusion": ["Adults", "Wearable actigraphy"],
                    "exclusion": ["Animal studies", "Conference abstracts"], "notes": [], "glossary": []}
        LLMEligibilityEvaluator(self.settings, client)(
            "Full text. We studied adults wearing wrist actigraphy for seven days.", protocol, "r1", "hash")
        self.assertEqual(len(client.asked), 2)
        self.assertIn("left these out: E1, E2", client.asked[1])
        self.assertIn("document above", client.asked[1])


class TheGlossaryReachesEveryAssessor(unittest.TestCase):
    def test_both_prompts_carry_it_before_the_criteria(self):
        from kherad.agents.fulltext.tool import eligibility_protocol
        from kherad.agents.screening.protocol import screening_protocol
        for block in (screening_block(screening_protocol(PROTOCOL)), protocol_block(eligibility_protocol(PROTOCOL))):
            self.assertIn("Actigraphy: wrist-worn accelerometry, 24 hours or more", block)
            self.assertLess(block.index("Glossary"), block.index("Inclusion criteria"))
        empty = {"review_config": {**PROTOCOL["review_config"], "glossary": []}}
        self.assertNotIn("Glossary", screening_block(screening_protocol(empty)))

    def test_the_glossary_freezes_with_the_criteria(self):
        from tests.support.demo_review import demo_service
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        _, service = demo_service(Path(tmp.name), ["screening", "eligibility", "final"])
        service.update_configuration({"glossary": "PA: physical activity\nHR: heart rate"})
        self.assertEqual(service.configuration()["glossary"], ["PA: physical activity", "HR: heart rate"])
        service.run_phase("criteria")                  # approves the criteria
        with self.assertRaises(RuntimeError) as frozen:
            service.update_configuration({"glossary": ["PA: anything"]})
        self.assertIn("glossary", str(frozen.exception))

    def test_a_saved_protocol_carries_its_glossary(self):
        from kherad.domain.protocol_template import TEMPLATE_FIELDS
        self.assertIn("glossary", TEMPLATE_FIELDS)
        json.dumps({"glossary": normalise_glossary(["PA: physical activity"])})


if __name__ == "__main__":
    unittest.main()
